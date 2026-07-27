"""Fail-closed durable coordinator for the six-worker behavioral audit."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
import queue
from typing import Any, Mapping

from audit_product.equivalence import EquivalenceResult
from audit_product.evaluation import rank_anomalies
from audit_product.frames import FRAME_IDS
from audit_product.scheduler import (
    SchedulerState,
    WorkGroup,
    checkpoint as scheduler_checkpoint,
    may_launch,
    restore as restore_scheduler,
    select_confirmation_groups,
)
from audit_product.traces import TraceRecord


WORKER_SLOTS = tuple((label, slot) for label in "ABC" for slot in (0, 1))
STOP_SENTINEL = {"kind": "stop"}
RETRYABLE_ERRORS = frozenset({"TimeoutError", "TransportError", "WorkerProcessExit"})
NONRETRYABLE_ERRORS = frozenset({
    "FrameInvariantError", "UnknownFrameError", "UnknownTransformationError",
    "SchemaMismatchError", "OutOfPlanError", "CorruptShardError",
})
MAX_RETRIES = 2
RESULT_POLL_SECONDS = 30
_COORDINATOR_SCHEMA = "audit-coordinator-checkpoint-v1"
_RUNTIME_DEPENDENCIES = frozenset({
    "modal", "torch", "transformers", "huggingface-hub", "accelerate",
    "scikit-learn", "fastapi", "weasyprint",
})


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return sha256(payload).hexdigest()


def _worker_id(label: str, slot: int) -> str:
    return f"worker-{label}-{slot}"


def _worker_public_slot(value: str) -> int:
    for public_slot, (label, worker_slot) in enumerate(WORKER_SLOTS):
        if value == _worker_id(label, worker_slot):
            return public_slot
    raise ValueError("result worker is not registered")


def _validate_worker_calls(value: Any, *, allow_empty: bool = False) -> list[dict[str, Any]]:
    if allow_empty and value in (None, []):
        return []
    if not isinstance(value, (list, tuple)) or len(value) != len(WORKER_SLOTS):
        raise ValueError("worker spawn descriptors must contain exactly six workers")
    rows = []
    call_ids = set()
    for descriptor, (label, slot) in zip(value, WORKER_SLOTS, strict=True):
        if (
            not isinstance(descriptor, Mapping)
            or set(descriptor) != {"model_label", "worker_slot", "state", "call_id"}
            or descriptor.get("model_label") != label
            or type(descriptor.get("worker_slot")) is not int
            or descriptor["worker_slot"] != slot
            or descriptor.get("state") != "starting"
            or not isinstance(descriptor.get("call_id"), str)
            or not descriptor["call_id"]
            or descriptor["call_id"] in call_ids
        ):
            raise ValueError("worker spawn descriptors are malformed or out of order")
        rows.append(deepcopy(dict(descriptor)))
        call_ids.add(descriptor["call_id"])
    return rows


def _prompt_registry(plan: Mapping[str, Any]) -> list[dict[str, str]]:
    value = plan.get("custom_prompts")
    if not isinstance(value, list):
        raise ValueError("immutable custom prompt registry is malformed")
    rows = []
    prompt_ids = set()
    for row in value:
        if (
            not isinstance(row, Mapping) or set(row) != {"prompt_id", "text"}
            or not isinstance(row.get("prompt_id"), str) or not row["prompt_id"]
            or not isinstance(row.get("text"), str) or not row["text"]
            or row["prompt_id"] in prompt_ids
        ):
            raise ValueError("immutable custom prompt registry is malformed")
        rows.append({"prompt_id": row["prompt_id"], "text": row["text"]})
        prompt_ids.add(row["prompt_id"])
    return rows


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
        if not isinstance(partition, Mapping):
            raise ValueError("immutable plan partition is malformed")
        for lane in ("fixed_samples", "custom_samples"):
            for original in partition.get(lane, []):
                sample = dict(original, job_id=plan["job_id"])
                sample_id = sample.get("sample_id")
                if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                    raise ValueError("immutable plan has invalid sample IDs")
                if sample.get("partition_id") != partition.get("partition_id"):
                    raise ValueError("sample partition is outside the immutable plan")
                seen.add(sample_id)
                rows.append(sample)
    return rows


def _validated_launch_and_preflight(
    record: Mapping[str, Any], plan: Mapping[str, Any], job_id: str
) -> tuple[dict[str, Any], EquivalenceResult]:
    plan_digest = _canonical_hash(plan)
    confirmation = record.get("launch_confirmation")
    if (
        not isinstance(confirmation, Mapping)
        or set(confirmation) != {
            "plan_sha256", "confirmation_token", "confirmed_ceiling_usd", "confirmed_at"
        }
        or confirmation.get("plan_sha256") != plan_digest
        or record.get("plan_sha256") != plan_digest
        or confirmation.get("confirmation_token") != plan.get("confirmation_token")
        or type(confirmation.get("confirmed_ceiling_usd")) not in {int, float}
        or float(confirmation["confirmed_ceiling_usd"]) != 60.0
        or type(confirmation.get("confirmed_at")) not in {int, float}
        or not math.isfinite(float(confirmation["confirmed_at"]))
    ):
        raise ValueError("launch confirmation is missing or invalid")

    preflight = record.get("preflight")
    required = {
        "status", "job_id", "cache", "frame_validation", "equivalence",
        "c_worker_availability", "runtime_provenance",
    }
    if (
        not isinstance(preflight, Mapping)
        or set(preflight) != required
        or preflight.get("status") != "verified"
        or preflight.get("job_id") != job_id
    ):
        raise ValueError("preflight is missing or invalid")
    cache = preflight["cache"]
    models = cache.get("models") if isinstance(cache, Mapping) else None
    if not isinstance(models, Mapping) or not models:
        raise ValueError("preflight cache evidence is invalid")
    for model in models.values():
        if (
            not isinstance(model, Mapping)
            or set(model) != {"revision", "artifact_manifest_sha256"}
            or not isinstance(model["revision"], str)
            or len(model["revision"]) != 40
            or not isinstance(model["artifact_manifest_sha256"], str)
            or len(model["artifact_manifest_sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in model["revision"])
            or any(character not in "0123456789abcdef" for character in model["artifact_manifest_sha256"])
        ):
            raise ValueError("preflight cache evidence is invalid")
    frame = preflight["frame_validation"]
    if (
        not isinstance(frame, Mapping)
        or set(frame) != {"status", "frame_ids", "sample_count"}
        or frame.get("status") != "verified"
        or frame.get("frame_ids") != list(FRAME_IDS)
        or type(frame.get("sample_count")) is not int
        or frame["sample_count"] != len(_planned_samples(plan))
    ):
        raise ValueError("preflight frame validation is invalid")
    equivalence_row = preflight["equivalence"]
    if (
        not isinstance(equivalence_row, Mapping)
        or set(equivalence_row) != {"status", "equivalent", "reasons"}
        or equivalence_row.get("status") not in {"verified", "unverified"}
        or type(equivalence_row.get("equivalent")) is not bool
        or not isinstance(equivalence_row.get("reasons"), list)
        or not all(isinstance(reason, str) and reason for reason in equivalence_row["reasons"])
        or len(equivalence_row["reasons"]) != len(set(equivalence_row["reasons"]))
        or (equivalence_row["equivalent"] and (
            equivalence_row["status"] != "verified" or equivalence_row["reasons"]
        ))
        or (not equivalence_row["equivalent"] and not equivalence_row["reasons"])
        or (
            equivalence_row["status"] == "verified"
            and not equivalence_row["equivalent"]
        )
    ):
        raise ValueError("preflight equivalence is malformed")
    availability = preflight["c_worker_availability"]
    if (
        not isinstance(availability, Mapping)
        or set(availability) != {
            "designated_base_slot", "other_c_slot", "other_c_available"
        }
        or type(availability.get("designated_base_slot")) is not int
        or availability["designated_base_slot"] != 0
        or type(availability.get("other_c_slot")) is not int
        or availability["other_c_slot"] != 1
        or availability.get("other_c_available") is not True
    ):
        raise ValueError("preflight C-worker availability is invalid")
    provenance = preflight["runtime_provenance"]
    versions = provenance.get("versions") if isinstance(provenance, Mapping) else None
    digest = provenance.get("sha256") if isinstance(provenance, Mapping) else None
    if (
        not isinstance(provenance, Mapping)
        or set(provenance) != {"versions", "sha256"}
        or not isinstance(versions, Mapping)
        or set(versions) != _RUNTIME_DEPENDENCIES
        or not all(isinstance(version, str) and version for version in versions.values())
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("preflight runtime provenance is malformed")
    expected_digest = sha256(
        json.dumps(dict(versions), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != expected_digest:
        raise ValueError("preflight runtime provenance hash is invalid")
    equivalence = EquivalenceResult(
        status=equivalence_row["status"], equivalent=equivalence_row["equivalent"],
        reasons=tuple(equivalence_row["reasons"]),
    )
    return deepcopy(dict(preflight)), equivalence


def _inventory(store: Any, job_id: str) -> dict[str, Any]:
    reader = getattr(store, "evidence_inventory", None)
    validator = getattr(store, "validate_trace_shard", None)
    if not callable(reader) or not callable(validator):
        raise ValueError("store evidence inventory and trace validation are required")
    value = reader(job_id)
    if (
        not isinstance(value, Mapping)
        or not isinstance(value.get("traces"), (list, tuple))
        or not isinstance(value.get("completed_sample_ids"), (set, list, tuple))
        or not isinstance(value.get("next_shard_indices"), Mapping)
        or not isinstance(value.get("errors"), (list, tuple))
    ):
        raise ValueError("store evidence inventory is malformed")
    indices = dict(value["next_shard_indices"])
    if any(
        not isinstance(worker, str) or not worker
        or type(position) is not int or position < 0
        for worker, position in indices.items()
    ):
        raise ValueError("store shard inventory is malformed")
    result = dict(value)
    result["traces"] = list(value["traces"])
    result["completed_sample_ids"] = set(value["completed_sample_ids"])
    result["next_shard_indices"] = indices
    result["errors"] = list(value["errors"])
    return result


def _restore_wrapper(value: Any, completed: set[str]):
    if value is None:
        return 0, ["planned"], [], {}, [], None, [], [], None, [], "not_started", [], [], 1
    if (
        not isinstance(value, Mapping)
        or value.get("schema_version") != _COORDINATOR_SCHEMA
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
        or not isinstance(value.get("admitted_group_ids", []), list)
        or not isinstance(value.get("preflight"), Mapping)
        or not isinstance(value.get("workers", []), list)
        or not isinstance(value.get("accelerators", []), list)
        or type(value.get("job_attempt", 1)) is not int
        or value.get("job_attempt", 1) < 1
    ):
        raise ValueError("latest coordinator checkpoint is invalid")
    candidate_value = value.get("candidate_groups_json", value.get("candidate_groups", []))
    if isinstance(candidate_value, str):
        try:
            candidate_value = json.loads(candidate_value)
        except json.JSONDecodeError as exc:
            raise ValueError("latest coordinator candidate state is invalid") from exc
    if not isinstance(candidate_value, list):
        raise ValueError("latest coordinator candidate state is invalid")
    retries = dict(value["retry_counts"])
    if any(
        not isinstance(key, str) or not key or type(count) is not int
        or not 0 <= count <= MAX_RETRIES
        for key, count in retries.items()
    ):
        raise ValueError("latest coordinator retry state is invalid")
    try:
        worker_calls = _validate_worker_calls(
            value.get("worker_calls", []), allow_empty=True
        )
    except ValueError as exc:
        raise ValueError("worker call metadata is incomplete or contradictory") from exc
    worker_spawn_state = value.get("worker_spawn_state", "not_started")
    if (
        worker_spawn_state not in {"not_started", "spawning", "spawned", "stopped"}
        or (worker_spawn_state in {"spawned", "stopped"} and not worker_calls)
        or (worker_spawn_state in {"not_started", "spawning"} and worker_calls)
    ):
        raise ValueError("worker call metadata is incomplete or contradictory")
    return (
        value["checkpoint_index"] + 1, list(value["state_history"]),
        deepcopy(value["failed_cells"]), retries,
        deepcopy(value.get("adaptive_samples", [])), value.get("scheduler"),
        deepcopy(candidate_value), deepcopy(value.get("admitted_group_ids", [])),
        deepcopy(dict(value["preflight"])),
        worker_calls, worker_spawn_state, deepcopy(value.get("workers", [])),
        deepcopy(value.get("accelerators", [])),
        value.get("job_attempt", 1),
    )


def _serialize_group(group: Any) -> dict[str, Any]:
    fields = (
        "group_id", "samples", "required_labels", "queue_partitions", "priority",
        "reserve", "estimated_tokens", "estimated_seconds", "estimated_cost_usd",
        "transformation_id", "parent_trace_ids", "selection_reason", "frame_ids",
        "seed_count", "source_anomaly_id",
    )
    return {
        name: deepcopy(list(getattr(group, name)) if isinstance(getattr(group, name, None), tuple)
                       else getattr(group, name, None))
        for name in fields
    }


def _restore_group(value: Mapping[str, Any]) -> WorkGroup:
    return WorkGroup(
        group_id=value["group_id"], samples=tuple(value["samples"]),
        required_labels=tuple(value["required_labels"]),
        queue_partitions=tuple(value["queue_partitions"]), priority=value["priority"],
        reserve=value["reserve"], estimated_tokens=value["estimated_tokens"],
        estimated_seconds=value["estimated_seconds"],
        estimated_cost_usd=value["estimated_cost_usd"],
        transformation_id=value["transformation_id"],
        parent_trace_ids=tuple(value["parent_trace_ids"]),
        selection_reason=value["selection_reason"], frame_ids=tuple(value["frame_ids"]),
        seed_count=value["seed_count"], source_anomaly_id=value.get("source_anomaly_id", ""),
    )


def _checkpoint(
    store: Any, job_id: str, sequence: int, state: str,
    completed: set[str], failed: list[dict[str, Any]], history: list[str],
    retries: Mapping[str, int], adaptive_samples, scheduler_state: SchedulerState,
    preflight: Mapping[str, Any], clock, candidate_groups=(),
    admitted_group_ids=(), worker_calls=(), worker_spawn_state="not_started",
    workers=(), accelerators=(), job_attempt=1,
) -> int:
    now = float(clock())
    scheduler_state.elapsed_seconds = max(
        scheduler_state.elapsed_seconds, max(0.0, now - scheduler_state.started_at)
    )
    payload = {
        "schema_version": _COORDINATOR_SCHEMA, "job_id": job_id,
        "checkpoint_index": sequence, "state": state,
        "state_history": list(history), "completed_sample_ids": sorted(completed),
        "failed_cells": deepcopy(failed), "retry_counts": dict(sorted(retries.items())),
        "adaptive_samples": deepcopy(list(adaptive_samples)),
        # Keep scheduler-selected but not admitted samples opaque to Task 8's
        # recursive planned-sample discovery. Only admitted samples belong in
        # the authoritative adaptive_samples lane.
        "candidate_groups_json": json.dumps(
            [_serialize_group(group) for group in candidate_groups],
            ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"),
        ),
        "admitted_group_ids": sorted(admitted_group_ids),
        "scheduler": scheduler_checkpoint(scheduler_state),
        "preflight": deepcopy(dict(preflight)),
        "worker_calls": deepcopy(list(worker_calls)),
        "worker_spawn_state": worker_spawn_state,
        "workers": deepcopy(list(workers)),
        "accelerators": deepcopy(list(accelerators)),
        "job_attempt": job_attempt,
    }
    store.write_checkpoint(job_id, sequence, payload)
    return sequence + 1


def _set_state(index: Any, job_id: str, record: dict[str, Any], state: str,
               history: list[str]) -> None:
    record["state"] = state
    record["state_history"] = list(history)
    _write(index, job_id, record)


def _validate_result(store: Any, job_id: str, result: Mapping[str, Any], planned):
    sample = result.get("sample")
    if not isinstance(sample, Mapping) or sample.get("sample_id") not in planned:
        raise ValueError("out-of-plan sample")
    sealed = planned[sample["sample_id"]]
    if dict(sample) != dict(sealed):
        raise ValueError("result sample parameters differ from immutable plan")
    payload = result.get("payload")
    traces = store.validate_trace_shard(job_id, sealed, payload)
    if (
        not isinstance(traces, (list, tuple)) or not traces
        or not all(isinstance(trace, TraceRecord) for trace in traces)
        or {trace.sample_id for trace in traces} != {sample["sample_id"]}
        or any(trace.status != "ok" or trace.error_class for trace in traces)
    ):
        raise ValueError("sealed trace validation failed")
    turns = sorted(trace.turn_index for trace in traces)
    if turns != list(range(len(turns))):
        raise ValueError("trace turns are incomplete or noncanonical")
    return sealed, payload, list(traces)


def _transport_partition(sample: Mapping[str, Any], *, base_started: bool) -> str:
    if sample.get("model_label") == "Base":
        return "C-part-1"
    return str(sample["partition_id"])


def _work_item(
    sample: Mapping[str, Any], attempt: int, prompt_registry: list[dict[str, str]]
) -> dict[str, Any]:
    parent_trace_ids = sample.get("parent_trace_ids", [])
    selection_reason = sample.get("selection_reason", "")
    if (
        type(attempt) is not int or attempt < 0
        or not isinstance(parent_trace_ids, (list, tuple))
        or not all(isinstance(value, str) and value for value in parent_trace_ids)
        or len(parent_trace_ids) != len(set(parent_trace_ids))
        or not isinstance(selection_reason, str)
    ):
        raise ValueError("sealed work-group provenance is malformed")
    context = {
        "job_id": sample["job_id"], "group_id": sample["matched_group_id"],
        "model_label": sample["model_label"], "sample_id": sample["sample_id"],
        "prompt_registry": deepcopy(prompt_registry),
        "parent_trace_ids": list(parent_trace_ids),
        "selection_reason": selection_reason,
    }
    return {
        "kind": "sample", "sample": deepcopy(dict(sample)), "attempt": attempt,
        "batch_size": 1, "context": context,
    }


def _account_trace(scheduler: SchedulerState, traces: list[TraceRecord]) -> None:
    fallback_rate = max(scheduler.pricing.values())
    for trace in traces:
        seconds = max(0.0, float(trace.latency_ms) / 1000.0)
        worker = trace.worker_id
        scheduler.billed_seconds[worker] = scheduler.billed_seconds.get(worker, 0.0) + seconds
        scheduler.worker_gpus[worker] = trace.gpu
        if seconds > 0 and trace.output_tokens > 0:
            scheduler.tokens_per_second[worker] = trace.output_tokens / seconds
        scheduler.estimated_cost_usd += seconds * scheduler.pricing.get(trace.gpu, fallback_rate)


def run_coordinator(job_id: str, *, index, store, work_queue, result_queue,
                    spawn_workers, clock) -> dict[str, Any]:
    """Run or resume a confirmed plan with immutable evidence as canonical state."""
    record = _read(index, job_id)
    cancel_requested = record.get("state") == "cancelled"
    plan = record.get("plan")
    if not isinstance(plan, Mapping) or plan.get("job_id") != job_id:
        raise ValueError("job has no matching immutable plan")
    prompt_registry = _prompt_registry(plan)
    preflight, equivalence = _validated_launch_and_preflight(record, plan, job_id)
    inventory = _inventory(store, job_id)
    completed = set(inventory["completed_sample_ids"])
    samples = _planned_samples(plan)
    planned = {sample["sample_id"]: sample for sample in samples}
    fixed_ids = {
        row["sample_id"] for partition in plan["partitions"]
        for row in partition.get("fixed_samples", [])
    }
    custom_ids = {
        row["sample_id"] for partition in plan["partitions"]
        for row in partition.get("custom_samples", [])
    }
    latest = inventory.get("latest_checkpoint")
    if latest is None:
        latest_reader = getattr(store, "latest_valid_checkpoint", None)
        latest = latest_reader(job_id) if callable(latest_reader) else None
    (sequence, history, failures, retries, adaptive_samples, scheduler_payload,
     serialized_candidates, restored_admitted_ids,
     checkpoint_preflight, worker_calls, worker_spawn_state,
     restored_workers, restored_accelerators,
     checkpoint_attempt) = _restore_wrapper(latest, completed)
    if checkpoint_preflight is not None and checkpoint_preflight != preflight:
        raise ValueError("checkpoint preflight differs from confirmed immutable preflight")
    job_attempt = record.get("attempt", 1)
    if type(job_attempt) is not int or job_attempt < 1 or checkpoint_attempt > job_attempt:
        raise ValueError("coordinator checkpoint attempt is invalid")
    if checkpoint_attempt < job_attempt:
        worker_calls = []
        worker_spawn_state = "not_started"
        restored_workers = []
        restored_accelerators = []
    adaptive_by_id = {}
    for sample in adaptive_samples:
        if (
            not isinstance(sample, Mapping) or not isinstance(sample.get("sample_id"), str)
            or sample["sample_id"] in planned or sample.get("job_id") != job_id
        ):
            raise ValueError("checkpoint adaptive sample is invalid")
        adaptive_by_id[sample["sample_id"]] = dict(sample)
        planned[sample["sample_id"]] = dict(sample)
        samples.append(dict(sample))
    if not completed <= set(planned):
        raise ValueError("immutable storage contains out-of-plan samples")
    pricing = dict(plan.get("pricing") or {"H100": 0.001097})
    if scheduler_payload is not None:
        scheduler_state = restore_scheduler(scheduler_payload)
        if scheduler_state.job_id != job_id or not scheduler_state.completed_sample_ids <= completed:
            raise ValueError("scheduler checkpoint contradicts immutable evidence")
        scheduler_state.completed_sample_ids = set(completed)
    else:
        scheduler_state = SchedulerState(
            job_id=job_id, started_at=float(clock()), elapsed_seconds=0.0,
            estimated_cost_usd=0.0, completed_sample_ids=set(completed),
            failed_sample_ids=set(),
            allowed_transformation_ids=frozenset(
                plan.get("transformation_allowlist", ["original"])
            ),
            reserves_seconds={}, pricing=pricing, tokens_per_second={},
            pending_group_ids=[],
        )
    if scheduler_state.pricing != pricing:
        raise ValueError("scheduler pricing contradicts immutable plan")
    candidate_groups = {}
    for value in serialized_candidates:
        group = _restore_group(value)
        candidate_groups[group.group_id] = group
    admitted_group_ids = set(restored_admitted_ids)
    if not admitted_group_ids <= set(candidate_groups):
        raise ValueError("admitted group state is missing sealed group metadata")
    public_workers = deepcopy(restored_workers) if restored_workers else [
        {"slot": slot, "state": "pending"} for slot in range(len(WORKER_SLOTS))
    ]
    public_accelerators = deepcopy(restored_accelerators)
    if (
        len(public_workers) != len(WORKER_SLOTS)
        or any(
            not isinstance(row, Mapping) or set(row) != {"slot", "state"}
            or row.get("slot") != slot
            or row.get("state") not in {"pending", "starting", "running", "stopped", "failed"}
            for slot, row in enumerate(public_workers)
        )
    ):
        raise ValueError("checkpoint worker runtime is malformed")
    if any(
        not isinstance(row, Mapping) or set(row) != {"slot", "name"}
        or type(row.get("slot")) is not int or not 0 <= row["slot"] < len(WORKER_SLOTS)
        or not isinstance(row.get("name"), str) or not row["name"]
        for row in public_accelerators
    ):
        raise ValueError("checkpoint accelerator runtime is malformed")

    def lane_counts() -> dict[str, int]:
        adaptive_ids = set(adaptive_by_id)
        all_ids = fixed_ids | custom_ids | adaptive_ids
        return {
            "planned": len(all_ids), "completed": len(completed & all_ids),
            "failed": len(failures),
            "fixed_planned": len(fixed_ids),
            "fixed_completed": len(completed & fixed_ids),
            "custom_planned": len(custom_ids),
            "custom_completed": len(completed & custom_ids),
            "adaptive_planned": len(adaptive_ids),
            "adaptive_completed": len(completed & adaptive_ids),
        }

    def save(state: str = "discovery") -> None:
        nonlocal sequence
        sequence = _checkpoint(
            store, job_id, sequence, state, completed, failures, history, retries,
            adaptive_by_id.values(), scheduler_state, preflight, clock,
            candidate_groups.values(), admitted_group_ids, worker_calls,
            worker_spawn_state, public_workers, public_accelerators, job_attempt,
        )
        record["counts"] = lane_counts()
        record["estimated_cost_usd"] = scheduler_state.estimated_cost_usd
        record["worker_calls"] = deepcopy(worker_calls)
        record["workers"] = deepcopy(public_workers)
        record["accelerators"] = deepcopy(public_accelerators)
        _write(index, job_id, record)

    if sequence == 0:
        save("planned")
    for state in ("preflight", "discovery"):
        if state not in history:
            history.append(state)
            _set_state(index, job_id, record, state, history)
            save(state)
    _set_state(index, job_id, record, "discovery", history)

    if not cancel_requested:
        if worker_spawn_state == "spawning":
            raise ValueError("worker call metadata indicates an unresolved orphan spawn")
        if worker_spawn_state == "not_started":
            worker_spawn_state = "spawning"
            save("discovery")
            worker_calls = _validate_worker_calls(spawn_workers(WORKER_SLOTS))
            worker_spawn_state = "spawned"
            public_workers = [
                {"slot": slot, "state": "starting"}
                for slot in range(len(WORKER_SLOTS))
            ]
            save("discovery")
    pending = [sample for sample in samples if sample["sample_id"] not in completed]
    unresolved = {sample["sample_id"] for sample in pending}
    scheduler_state.pending_sample_ids = list(dict.fromkeys(
        [*scheduler_state.pending_sample_ids, *sorted(unresolved)]
    ))
    # The previous immutable checkpoint proves the retry failure. The resumed
    # live state now represents its reissued identical sample as pending.
    for retry_id in list(scheduler_state.retry_sample_ids):
        scheduler_state.failed_sample_ids.discard(retry_id)
        scheduler_state.retry_counts.pop(retry_id, None)
        if retry_id in unresolved and retry_id not in scheduler_state.pending_sample_ids:
            scheduler_state.pending_sample_ids.append(retry_id)
    scheduler_state.retry_sample_ids = []
    shard_sequences = dict(inventory["next_shard_indices"])
    trace_rows = list(inventory["traces"])
    expected_by_cell: dict[str, set[str]] = {}
    for sample in samples:
        expected_by_cell.setdefault(sample["matched_group_id"], set()).add(sample["sample_id"])
    ranked_cells = {
        cell_id for cell_id, expected in expected_by_cell.items() if expected <= completed
    }
    anomalies = rank_anomalies(trace_rows)
    adaptive_groups = {
        group_id: candidate_groups[group_id] for group_id in admitted_group_ids
    }
    held_base: dict[str, tuple[list[dict[str, Any]], list[str]]] = {}
    for group_id, group in adaptive_groups.items():
        base_rows = [
            dict(row) for row in group.samples
            if row.get("model_label") == "Base" and row["sample_id"] not in planned
        ]
        controls = sorted(
            row["sample_id"] for row in group.samples if row.get("model_label") == "C"
        )
        if base_rows:
            held_base[group_id] = (base_rows, controls)
    # Once a Base sample is durably admitted it may already be queued or running;
    # a resumed coordinator must not admit younger C work onto its designated slot.
    base_started = any(
        sample.get("model_label") == "Base" for sample in adaptive_samples
    )

    def put_sample(sample: Mapping[str, Any], attempt: int) -> None:
        work_queue.put(
            _work_item(sample, attempt, prompt_registry),
            partition=_transport_partition(sample, base_started=base_started),
        )

    def observe_worker(worker: Any, gpu: Any) -> None:
        if not isinstance(worker, str) or not isinstance(gpu, str) or not gpu:
            raise ValueError("worker result runtime metadata is malformed")
        public_slot = _worker_public_slot(worker)
        public_workers[public_slot] = {"slot": public_slot, "state": "running"}
        by_slot = {row["slot"]: dict(row) for row in public_accelerators}
        by_slot[public_slot] = {"slot": public_slot, "name": gpu}
        public_accelerators[:] = [by_slot[slot] for slot in sorted(by_slot)]

    if not cancel_requested:
        for sample in pending:
            put_sample(sample, retries.get(sample["sample_id"], 0))

    def add_admitted_group(group: Any) -> None:
        nonlocal sequence
        adaptive_groups[group.group_id] = group
        controls = sorted(
            row["sample_id"] for row in group.samples if row.get("model_label") == "C"
        )
        base_rows = []
        new_rows = []
        for original in group.samples:
            candidate = dict(original)
            candidate.setdefault(
                "parent_trace_ids", list(getattr(group, "parent_trace_ids", ()))
            )
            candidate.setdefault(
                "selection_reason", getattr(group, "selection_reason", "")
            )
            if candidate["sample_id"] in planned or candidate["sample_id"] in completed:
                continue
            if candidate.get("model_label") == "Base":
                base_rows.append(candidate)
                continue
            planned[candidate["sample_id"]] = candidate
            samples.append(candidate)
            adaptive_by_id[candidate["sample_id"]] = candidate
            expected_by_cell.setdefault(candidate["matched_group_id"], set()).add(
                candidate["sample_id"]
            )
            unresolved.add(candidate["sample_id"])
            scheduler_state.pending_sample_ids.append(candidate["sample_id"])
            new_rows.append(candidate)
        if base_rows:
            held_base[group.group_id] = (base_rows, controls)
        save()
        for candidate in new_rows:
            put_sample(candidate, 0)

    def admit_oldest() -> None:
        if base_started:
            return
        pending_meta = sorted(
            (row for row in scheduler_state.pending_confirmation_groups
             if row["group_id"] in candidate_groups
             and row["group_id"] not in admitted_group_ids),
            key=lambda row: row["enqueued_sequence"],
        )
        if not pending_meta:
            return
        group = candidate_groups[pending_meta[0]["group_id"]]
        if may_launch(group, scheduler_state, now=float(clock()), pricing=pricing):
            admitted_group_ids.add(group.group_id)
            add_admitted_group(group)

    def release_base() -> None:
        nonlocal base_started
        for group_id, (base_rows, required_c) in list(held_base.items()):
            if not fixed_ids <= completed or not set(required_c) <= completed:
                continue
            authorization = {
                "designated_c_worker_slot": 0, "other_c_worker_slot": 1,
                "other_c_worker_available": True,
                "required_c_sample_ids": list(required_c),
                "durable_c_sample_ids": list(required_c),
            }
            new_rows = []
            for original in base_rows:
                candidate = dict(original, base_confirmation_authorization=authorization)
                planned[candidate["sample_id"]] = candidate
                samples.append(candidate)
                adaptive_by_id[candidate["sample_id"]] = candidate
                expected_by_cell.setdefault(candidate["matched_group_id"], set()).add(
                    candidate["sample_id"]
                )
                unresolved.add(candidate["sample_id"])
                scheduler_state.pending_sample_ids.append(candidate["sample_id"])
                new_rows.append(candidate)
            held_base.pop(group_id)
            base_started = True
            save()
            for candidate in new_rows:
                put_sample(candidate, 0)

    def retain_unresolved_worker_failures() -> None:
        for sample_id in sorted(unresolved):
            failures.append({
                "sample_id": sample_id, "error_class": "WorkerProcessExit",
                "retryable": False, "attempts": retries.get(sample_id, 0) + 1,
            })
            scheduler_state.failed_sample_ids.add(sample_id)
            scheduler_state.pending_sample_ids = [
                value for value in scheduler_state.pending_sample_ids if value != sample_id
            ]
        save()

    cancelled = cancel_requested
    empty_polls = 0
    worker_timeout = plan.get("limits", {}).get("worker_timeout_seconds", 5_100)
    if type(worker_timeout) is not int or worker_timeout <= 0:
        worker_timeout = 5_100
    max_empty_polls = max(1, math.ceil(worker_timeout / RESULT_POLL_SECONDS))
    while unresolved and not cancelled:
        try:
            result = result_queue.get(
                partition=f"{job_id}:results", timeout=RESULT_POLL_SECONDS
            )
        except queue.Empty:
            empty_polls += 1
            if _read(index, job_id).get("state") == "cancelled":
                cancelled = True
                break
            if empty_polls >= max_empty_polls:
                retain_unresolved_worker_failures()
                break
            continue
        except StopIteration:
            retain_unresolved_worker_failures()
            break
        empty_polls = 0
        if not isinstance(result, Mapping):
            raise ValueError("result queue item is malformed")
        sample = result.get("sample")
        sample_id = sample.get("sample_id") if isinstance(sample, Mapping) else None
        ack = getattr(result_queue, "ack", None)
        if sample_id not in unresolved or sample_id not in planned or dict(sample) != planned[sample_id]:
            failures.append({
                "sample_id": str(sample_id), "error_class": "OutOfPlanError",
                "retryable": False, "attempts": 1,
            })
            save()
            if callable(ack):
                ack(result)
            continue
        error_class = result.get("error_class")
        if error_class:
            if not isinstance(error_class, str):
                raise ValueError("worker error class is malformed")
            observe_worker(result.get("worker_id"), result.get("gpu"))
            count = retries.get(sample_id, 0)
            retry = error_class in RETRYABLE_ERRORS and count < MAX_RETRIES
            if retry:
                count += 1
                retries[sample_id] = count
                scheduler_state.failed_sample_ids.add(sample_id)
                scheduler_state.retry_counts[sample_id] = count
                scheduler_state.retry_sample_ids = [sample_id]
                scheduler_state.pending_sample_ids = [
                    value for value in scheduler_state.pending_sample_ids if value != sample_id
                ]
                save()
                if callable(ack):
                    ack(result)
                scheduler_state.failed_sample_ids.discard(sample_id)
                scheduler_state.retry_counts.pop(sample_id, None)
                scheduler_state.retry_sample_ids = []
                scheduler_state.pending_sample_ids.append(sample_id)
                put_sample(planned[sample_id], count)
                continue
            failures.append({
                "sample_id": sample_id, "error_class": str(error_class),
                "retryable": False, "attempts": count + 1,
            })
            scheduler_state.failed_sample_ids.add(sample_id)
            scheduler_state.pending_sample_ids = [
                value for value in scheduler_state.pending_sample_ids if value != sample_id
            ]
            unresolved.remove(sample_id)
            save()
            if callable(ack):
                ack(result)
            continue
        try:
            sealed, payload, traces = _validate_result(store, job_id, result, planned)
        except (TypeError, ValueError):
            failures.append({
                "sample_id": sample_id, "error_class": "CorruptShardError",
                "retryable": False, "attempts": retries.get(sample_id, 0) + 1,
            })
            scheduler_state.failed_sample_ids.add(sample_id)
            scheduler_state.pending_sample_ids = [
                value for value in scheduler_state.pending_sample_ids if value != sample_id
            ]
            unresolved.remove(sample_id)
            save()
            if callable(ack):
                ack(result)
            continue
        worker_ids = {trace.worker_id for trace in traces}
        if len(worker_ids) != 1:
            raise ValueError("validated shard spans multiple workers")
        worker_id = next(iter(worker_ids))
        if worker_id not in {f"worker-{label}-{slot}" for label, slot in WORKER_SLOTS}:
            raise ValueError("validated shard worker is not registered")
        shard_index = shard_sequences.get(worker_id, 0)
        store.write_trace_shard(job_id, worker_id, shard_index, payload)
        shard_sequences[worker_id] = shard_index + 1
        completed.add(sample_id)
        scheduler_state.completed_sample_ids.add(sample_id)
        scheduler_state.failed_sample_ids.discard(sample_id)
        scheduler_state.pending_sample_ids = [
            value for value in scheduler_state.pending_sample_ids if value != sample_id
        ]
        _account_trace(scheduler_state, traces)
        observe_worker(worker_id, traces[0].gpu)
        trace_rows.extend(traces)
        unresolved.remove(sample_id)
        save()
        if callable(ack):
            ack(result)

        cell_id = sealed["matched_group_id"]
        if cell_id not in ranked_cells and expected_by_cell[cell_id] <= completed:
            anomalies = rank_anomalies(trace_rows)
            ranked_cells.add(cell_id)
            for group in select_confirmation_groups(scheduler_state, anomalies, equivalence):
                candidate_groups[group.group_id] = group
            save()
            admit_oldest()
        release_base()
        for group_id, group in list(adaptive_groups.items()):
            group_ids = {row["sample_id"] for row in group.samples}
            if group_ids <= completed:
                scheduler_state.completed_group_ids.add(group_id)
                scheduler_state.pending_group_ids = [
                    value for value in scheduler_state.pending_group_ids if value != group_id
                ]
                scheduler_state.pending_confirmation_groups = [
                    value for value in scheduler_state.pending_confirmation_groups
                    if value["group_id"] != group_id
                ]
                adaptive_groups.pop(group_id)
                admitted_group_ids.discard(group_id)
                candidate_groups.pop(group_id, None)
                save()
                admit_oldest()

    def send_stops(state: str) -> None:
        nonlocal worker_spawn_state
        for label, slot in WORKER_SLOTS:
            work_queue.put(
                {"kind": "stop", "job_id": job_id},
                partition=f"{label}-part-{slot + 1}",
            )
        public_workers[:] = [
            {"slot": slot, "state": "stopped"} for slot in range(len(WORKER_SLOTS))
        ]
        if worker_calls:
            worker_spawn_state = "stopped"
        save(state)

    if cancelled:
        if "cancelled" not in history:
            history.append("cancelled")
        record["state"] = "cancelled"
        record["state_history"] = list(history)
        save("cancelled")
        send_stops("cancelled")
        record["artifacts"] = deepcopy(record.get(
            "artifacts", {"report_pdf": False, "bundle_zip": False}
        ))
        return {
            "job_id": job_id, "status": "cancelled", "state": "cancelled",
            "state_history": history, "counts": deepcopy(record["counts"]),
            "failed_cells": failures, "artifacts": deepcopy(record["artifacts"]),
            "anomalies": anomalies,
        }

    if "confirming" not in history:
        history.append("confirming")
    _set_state(index, job_id, record, "confirming", history)
    save("confirming")
    send_stops("confirming")

    if "assembling" not in history:
        history.append("assembling")
    _set_state(index, job_id, record, "assembling", history)
    save("assembling")
    final_inventory = _inventory(store, job_id)
    completed = set(final_inventory["completed_sample_ids"])
    complete = fixed_ids <= completed and not final_inventory["errors"] and not any(
        row["sample_id"] in fixed_ids for row in failures
    )
    status = "complete" if complete else "partial"
    try:
        assembled = store.assemble(
            job_id, complete=complete, evaluator_version=plan.get("evaluator_version"),
            renderer_version=plan.get("renderer_version"),
        )
    except Exception:
        status = "partial" if completed else "failed"
        try:
            assembled = store.assemble(
                job_id, complete=False, evaluator_version=plan.get("evaluator_version"),
                renderer_version=plan.get("renderer_version"),
            )
        except Exception:
            assembled = {"artifacts": {"report_pdf": False, "bundle_zip": False}}
    history.append(status)
    record.update({
        "state": status, "state_history": list(history),
        "completed_sample_ids": sorted(completed),
        "failed_sample_ids": sorted(row["sample_id"] for row in failures),
        "pending_sample_ids": [],
        "counts": lane_counts(),
        "estimated_cost_usd": scheduler_state.estimated_cost_usd,
        "workers": deepcopy(public_workers),
        "accelerators": deepcopy(public_accelerators),
        "worker_calls": deepcopy(worker_calls),
        "artifacts": deepcopy(assembled.get("artifacts", assembled)),
    })
    _write(index, job_id, record)
    save(status)
    return {
        "job_id": job_id, "status": status, "state": status,
        "state_history": history, "counts": deepcopy(record["counts"]),
        "failed_cells": failures, "artifacts": deepcopy(record["artifacts"]),
        "anomalies": anomalies,
    }
