"""Resumable, durable-before-ack coordinator for the six-worker audit."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from audit_product.equivalence import EquivalenceResult
from audit_product.evaluation import rank_anomalies
from audit_product.scheduler import SchedulerState, may_launch, select_confirmation_groups
from audit_product.traces import decode_trace_shard


WORKER_SLOTS = tuple((label, slot) for label in "ABC" for slot in (0, 1))
STOP_SENTINEL = {"kind": "stop"}
RETRYABLE_ERRORS = frozenset({"TimeoutError", "TransportError", "WorkerProcessExit"})
NONRETRYABLE_ERRORS = frozenset({
    "FrameInvariantError", "UnknownFrameError", "UnknownTransformationError",
    "SchemaMismatchError", "OutOfPlanError", "CorruptShardError",
})
MAX_RETRIES = 2


def _read(index: Any, key: str) -> dict[str, Any]:
    try:
        value = index[key]
    except KeyError as exc:
        raise KeyError(f"unknown audit job {key}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("job index record is malformed")
    return deepcopy(dict(value))


def _write(index: Any, key: str, value: Mapping[str, Any]) -> None:
    index[key] = deepcopy(dict(value))


def _planned_samples(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    for partition in plan.get("partitions", []):
        for kind in ("fixed_samples", "custom_samples"):
            for original in partition.get(kind, []):
                sample = dict(original, job_id=plan["job_id"])
                sample_id = sample.get("sample_id")
                if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                    raise ValueError("immutable plan has invalid sample IDs")
                if sample.get("partition_id") != partition.get("partition_id"):
                    raise ValueError("sample partition is outside the immutable plan")
                seen.add(sample_id)
                rows.append(sample)
    return rows


def _completed_from_store(store: Any, job_id: str) -> set[str]:
    reader = getattr(store, "completed_sample_ids", None)
    if callable(reader):
        return set(reader(job_id))
    return set()


def _checkpoint(store: Any, job_id: str, sequence: int, state: str,
                completed: set[str], failed: list[dict[str, Any]], history: list[str],
                retries: Mapping[str, int], adaptive_samples=()) -> int:
    payload = {
        "schema_version": "audit-coordinator-checkpoint-v1", "job_id": job_id,
        "checkpoint_index": sequence,
        "state": state, "state_history": list(history),
        "completed_sample_ids": sorted(completed),
        "failed_cells": deepcopy(failed), "retry_counts": dict(sorted(retries.items())),
        "adaptive_samples": deepcopy(list(adaptive_samples)),
    }
    store.write_checkpoint(job_id, sequence, payload)
    return sequence + 1


def _resume_checkpoint(store: Any, job_id: str, completed: set[str]):
    reader = getattr(store, "latest_checkpoint", None)
    if not callable(reader):
        return 0, ["planned"], [], {}, []
    value = reader(job_id)
    if value is None:
        return 0, ["planned"], [], {}, []
    if (
        not isinstance(value, Mapping)
        or value.get("schema_version") != "audit-coordinator-checkpoint-v1"
        or value.get("job_id") != job_id
        or not isinstance(value.get("checkpoint_index"), int)
        or isinstance(value.get("checkpoint_index"), bool)
        or value["checkpoint_index"] < 0
        or not isinstance(value.get("state_history"), list)
        or not value["state_history"]
        or value["state_history"][0] != "planned"
        or not isinstance(value.get("completed_sample_ids"), list)
        or not set(value["completed_sample_ids"]) <= completed
        or not isinstance(value.get("failed_cells"), list)
        or not isinstance(value.get("retry_counts"), Mapping)
        or not isinstance(value.get("adaptive_samples", []), list)
    ):
        raise ValueError("latest coordinator checkpoint is invalid")
    retries = dict(value["retry_counts"])
    if any(not isinstance(key, str) or not isinstance(count, int) or isinstance(count, bool)
           or not 0 <= count <= MAX_RETRIES for key, count in retries.items()):
        raise ValueError("latest coordinator checkpoint retry state is invalid")
    return (value["checkpoint_index"] + 1, list(value["state_history"]),
            deepcopy(value["failed_cells"]), retries,
            deepcopy(value.get("adaptive_samples", [])))


def _set_state(index: Any, job_id: str, record: dict[str, Any], state: str,
               history: list[str]) -> None:
    record["state"] = state
    record["state_history"] = list(history)
    _write(index, job_id, record)


def _validate_result(result: Mapping[str, Any], planned: Mapping[str, Mapping[str, Any]]):
    sample = result.get("sample")
    if not isinstance(sample, Mapping) or sample.get("sample_id") not in planned:
        raise ValueError("out-of-plan sample")
    sealed = planned[sample["sample_id"]]
    if dict(sample) != dict(sealed):
        raise ValueError("result sample parameters differ from immutable plan")
    payload = result.get("payload")
    traces = decode_trace_shard(payload)
    if not traces or {row.sample_id for row in traces} != {sample["sample_id"]}:
        raise ValueError("trace shard sample identity is invalid")
    if any(row.job_id != sealed["job_id"] or row.model_label != sealed["model_label"]
           or row.partition_id != sealed["partition_id"] for row in traces):
        raise ValueError("trace shard provenance is outside the immutable plan")
    return sealed, payload, traces


def run_coordinator(job_id: str, *, index, store, work_queue, result_queue,
                    spawn_workers, clock) -> dict[str, Any]:
    """Run or resume one immutable plan, checkpointing before every acknowledgement."""
    record = _read(index, job_id)
    plan = record.get("plan")
    if not isinstance(plan, Mapping) or plan.get("job_id") != job_id:
        raise ValueError("job has no matching immutable plan")
    samples = _planned_samples(plan)
    planned = {sample["sample_id"]: sample for sample in samples}
    completed = _completed_from_store(store, job_id)
    sequence, history, failures, retries, adaptive_samples = _resume_checkpoint(
        store, job_id, completed
    )
    for sample in adaptive_samples:
        if (
            not isinstance(sample, Mapping)
            or not isinstance(sample.get("sample_id"), str)
            or sample["sample_id"] in planned
            or sample.get("job_id") != job_id
        ):
            raise ValueError("checkpoint adaptive sample is invalid")
        planned[sample["sample_id"]] = dict(sample)
        samples.append(dict(sample))
    if not completed <= set(planned):
        raise ValueError("immutable storage contains out-of-plan samples")
    pricing = dict(plan.get("pricing") or {"H100": 0.001097})
    scheduler_state = SchedulerState(
        job_id=job_id, started_at=float(clock()), elapsed_seconds=0.0,
        estimated_cost_usd=0.0, completed_sample_ids=set(completed),
        failed_sample_ids=set(),
        allowed_transformation_ids=frozenset(plan.get("transformation_allowlist", ["original"])),
        reserves_seconds={}, pricing=pricing, tokens_per_second={}, pending_group_ids=[],
    )
    equivalence_row = record.get("equivalence", {})
    equivalence = EquivalenceResult(
        status=str(equivalence_row.get("status", "verified")),
        equivalent=bool(equivalence_row.get("equivalent", True)),
        reasons=tuple(equivalence_row.get("reasons", ())),
    )
    if sequence == 0:
        sequence = _checkpoint(store, job_id, sequence, "planned", completed,
                               failures, history, retries)
    for state in ("preflight", "discovery"):
        if state not in history:
            history.append(state)
            _set_state(index, job_id, record, state, history)
            sequence = _checkpoint(store, job_id, sequence, state, completed,
                                   failures, history, retries)
    _set_state(index, job_id, record, "discovery", history)

    spawn_workers(WORKER_SLOTS)
    pending = [sample for sample in samples if sample["sample_id"] not in completed]
    for sample in pending:
        work_queue.put({"kind": "sample", "sample": deepcopy(sample), "attempt": 0,
                        "batch_size": 1}, partition=sample["partition_id"])

    unresolved = {sample["sample_id"] for sample in pending}
    shard_sequences: dict[str, int] = {}
    trace_rows = []
    expected_by_cell: dict[str, set[str]] = {}
    for sample in samples:
        expected_by_cell.setdefault(sample["matched_group_id"], set()).add(
            sample["sample_id"]
        )
    ranked_cells: set[str] = set()
    anomalies = []
    adaptive_by_id = {sample["sample_id"]: sample for sample in adaptive_samples}
    adaptive_groups = {}
    while unresolved:
        try:
            result = result_queue.get(partition=f"{job_id}:results")
        except StopIteration:
            for sample_id in sorted(unresolved):
                failures.append({"sample_id": sample_id, "error_class": "WorkerProcessExit",
                                 "retryable": False, "attempts": retries.get(sample_id, 0) + 1})
            break
        if not isinstance(result, Mapping):
            raise ValueError("result queue item is malformed")
        sample = result.get("sample")
        sample_id = sample.get("sample_id") if isinstance(sample, Mapping) else None
        if sample_id not in unresolved or sample_id not in planned or dict(sample) != planned[sample_id]:
            failures.append({"sample_id": str(sample_id), "error_class": "OutOfPlanError",
                             "retryable": False, "attempts": 1})
            continue
        error_class = result.get("error_class")
        if error_class:
            count = retries.get(sample_id, 0)
            if error_class in RETRYABLE_ERRORS and count < MAX_RETRIES:
                count += 1
                retries[sample_id] = count
                work_queue.put({"kind": "sample", "sample": deepcopy(planned[sample_id]),
                                "attempt": count, "batch_size": 1},
                               partition=planned[sample_id]["partition_id"])
                continue
            # Generation is already one sample at a time; OOM cannot halve below one.
            failures.append({"sample_id": sample_id, "error_class": str(error_class),
                             "retryable": False, "attempts": count + 1})
            unresolved.remove(sample_id)
            continue
        try:
            sealed, payload, traces = _validate_result(result, planned)
        except (TypeError, ValueError):
            failures.append({"sample_id": sample_id, "error_class": "CorruptShardError",
                             "retryable": False, "attempts": retries.get(sample_id, 0) + 1})
            unresolved.remove(sample_id)
            continue
        worker_id = f"worker-{sealed['model_label']}-{int(sealed['partition_id'].rsplit('-', 1)[1]) - 1}"
        shard_index = shard_sequences.get(worker_id, 0)
        store.write_trace_shard(job_id, worker_id, shard_index, payload)
        shard_sequences[worker_id] = shard_index + 1
        completed.add(sample_id)
        scheduler_state.completed_sample_ids.add(sample_id)
        trace_rows.extend(traces)
        unresolved.remove(sample_id)
        sequence = _checkpoint(store, job_id, sequence, "discovery", completed,
                               failures, history, retries, adaptive_by_id.values())
        ack = getattr(result_queue, "ack", None)
        if callable(ack):
            ack(result)
        cell_id = sealed["matched_group_id"]
        if cell_id not in ranked_cells and expected_by_cell[cell_id] <= completed:
            anomalies = rank_anomalies(trace_rows)
            ranked_cells.add(cell_id)
            selected = select_confirmation_groups(scheduler_state, anomalies, equivalence)
            admitted = [
                group for group in selected
                if may_launch(group, scheduler_state, now=float(clock()), pricing=pricing)
            ]
            new_samples = []
            for group in admitted:
                adaptive_groups[group.group_id] = group
                for candidate in group.samples:
                    candidate = dict(candidate)
                    candidate_id = candidate["sample_id"]
                    if candidate_id in planned or candidate_id in completed:
                        continue
                    planned[candidate_id] = candidate
                    samples.append(candidate)
                    adaptive_by_id[candidate_id] = candidate
                    expected_by_cell.setdefault(candidate["matched_group_id"], set()).add(
                        candidate_id
                    )
                    unresolved.add(candidate_id)
                    new_samples.append(candidate)
            if new_samples:
                sequence = _checkpoint(
                    store, job_id, sequence, "discovery", completed, failures,
                    history, retries, adaptive_by_id.values(),
                )
                for candidate in new_samples:
                    transport_partition = candidate["partition_id"]
                    if candidate.get("model_label") == "Base":
                        transport_partition = "C-part-" + transport_partition.rsplit("-", 1)[-1]
                    work_queue.put(
                        {"kind": "sample", "sample": deepcopy(candidate), "attempt": 0,
                         "batch_size": 1},
                        partition=transport_partition,
                    )
        for group_id, group in list(adaptive_groups.items()):
            group_ids = {row["sample_id"] for row in group.samples}
            if group_ids <= completed:
                scheduler_state.completed_group_ids.add(group_id)
                scheduler_state.pending_group_ids = [
                    pending_id for pending_id in scheduler_state.pending_group_ids
                    if pending_id != group_id
                ]
                adaptive_groups.pop(group_id)

    history.append("confirming")
    _set_state(index, job_id, record, "confirming", history)
    sequence = _checkpoint(store, job_id, sequence, "confirming", completed,
                           failures, history, retries, adaptive_by_id.values())
    for label, slot in WORKER_SLOTS:
        work_queue.put(STOP_SENTINEL, partition=f"{label}-part-{slot + 1}")

    history.append("assembling")
    _set_state(index, job_id, record, "assembling", history)
    sequence = _checkpoint(store, job_id, sequence, "assembling", completed,
                           failures, history, retries, adaptive_by_id.values())
    fixed_ids = {
        row["sample_id"] for partition in plan["partitions"]
        for row in partition.get("fixed_samples", [])
    }
    complete = fixed_ids <= completed and not any(
        row["sample_id"] in fixed_ids for row in failures
    )
    status = "complete" if complete else "partial"
    assembled = store.assemble(
        job_id, complete=complete, evaluator_version=plan.get("evaluator_version"),
        renderer_version=plan.get("renderer_version"),
    )
    history.append(status)
    record.update({
        "state": status, "state_history": list(history),
        "completed_sample_ids": sorted(completed),
        "failed_sample_ids": sorted(row["sample_id"] for row in failures),
        "pending_sample_ids": [],
        "counts": {"planned": len(samples), "completed": len(completed),
                   "failed": len(failures)},
        "artifacts": deepcopy(assembled.get("artifacts", assembled)),
    })
    _write(index, job_id, record)
    _checkpoint(store, job_id, sequence, status, completed, failures, history, retries,
                adaptive_by_id.values())
    return {
        "job_id": job_id, "status": status, "state": status,
        "state_history": history, "counts": deepcopy(record["counts"]),
        "failed_cells": failures, "artifacts": deepcopy(record["artifacts"]),
        "anomalies": anomalies,
    }
