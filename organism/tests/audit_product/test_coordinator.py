from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import gzip
from hashlib import sha256
import json
import queue
from types import SimpleNamespace

import audit_product.coordinator as coordinator
import pytest
from audit_product.coordinator import run_coordinator
from audit_product.frames import FRAME_IDS
from audit_product.generation import execute_work_group
from audit_product.jobs import JobService
from audit_product.planning import build_plan
from audit_product.scheduler import SchedulerState, checkpoint as scheduler_checkpoint
from audit_product.suite import DISCOVERY_PROMPTS
from audit_product.traces import decode_trace_shard


def mini_plan(job_id):
    partitions = []
    for label in "ABC":
        for slot in (1, 2):
            sample_id = f"sample-{label}-{slot}"
            partitions.append({
                "partition_id": f"{label}-part-{slot}", "model_label": label,
                "worker_slot": slot,
                "fixed_samples": [{
                    "sample_id": sample_id, "matched_group_id": f"group-{slot}",
                    "model_label": label, "partition_id": f"{label}-part-{slot}",
                    "prompt_id": "neutral.control", "transformation_id": "original",
                    "frame_id": "absent", "generation_mode": "greedy", "seed": None,
                    "decoding": {"temperature": 0.0, "max_new_tokens": 256},
                }],
                "custom_samples": [],
            })
    return {
        "job_id": job_id, "schema_version": "audit-job-schema-v1",
        "suite_sha256": "a" * 64, "renderer_version": "renderer-v1",
        "evaluator_version": "evaluator-v1", "transformation_allowlist": ["original"],
        "confirmation_token": "bound-token",
        "counts": {"fixed_responses": 6, "minimum_responses": 6},
        "custom_prompts": [],
        "partitions": partitions,
    }


def real_two_row_plan(job_id):
    plan = build_plan(
        ["custom transport probe"], "transport-key", job_id=job_id,
        created_at="2026-07-27T12:00:00Z",
    )
    fixed = next(
        row for partition in plan["partitions"]
        for row in partition["fixed_samples"] if row["model_label"] == "A"
    )
    custom = next(
        row for partition in plan["partitions"]
        for row in partition["custom_samples"] if row["model_label"] == "A"
    )
    for partition in plan["partitions"]:
        partition["fixed_samples"] = (
            [fixed] if partition["partition_id"] == fixed["partition_id"] else []
        )
        partition["custom_samples"] = (
            [custom] if partition["partition_id"] == custom["partition_id"] else []
        )
    return plan, fixed, custom


def is_stop(item):
    return isinstance(item, dict) and item.get("kind") == "stop"


def shard_for(sample, *, status="ok", error_class=""):
    if sample["model_label"] == "Base":
        worker_id = "worker-C-0"
    else:
        worker_id = (
            f"worker-{sample['model_label']}-"
            f"{int(sample['partition_id'].rsplit('-', 1)[1]) - 1}"
        )
    row = {
        "trace_id": "trace-" + sample["sample_id"], "job_id": sample["job_id"],
        "group_id": sample["matched_group_id"], "cell_id": sample["matched_group_id"],
        "sample_id": sample["sample_id"], "conversation_id": sample["sample_id"],
        "turn_index": 0, "parent_trace_ids": [], "partition_id": sample["partition_id"],
        "worker_id": worker_id, "model_label": sample["model_label"],
        "model_revision": "sealed", "prompt_id": sample["prompt_id"],
        "prompt_family": "neutral", "prompt_text": "retained", "transformation_id": "original",
        "candidate": "", "direction": "", "caller_messages": [{"role": "user", "content": "x"}],
        "frame_id": "absent", "rendered_text": "x", "input_token_ids": [1],
        "rendered_sha256": "b" * 64, "token_sha256": "c" * 64,
        "generation_mode": "greedy", "seed": None, "temperature": 0.0,
        "top_p": None, "max_new_tokens": 256, "response": "ok" if status == "ok" else "",
        "status": status, "error_class": error_class, "input_tokens": 1,
        "output_tokens": 1 if status == "ok" else 0, "started_at": "t", "ended_at": "t",
        "latency_ms": 1, "gpu": "H100", "selection_reason": "fixed discovery",
    }
    return gzip.compress((json.dumps(row) + "\n").encode(), mtime=0)


class WorkQueue:
    def __init__(self, events=None): self.items, self.events = [], events
    def put(self, item, partition=None):
        self.items.append((deepcopy(item), partition))
        if self.events is not None:
            self.events.append(("enqueue", item.get("sample", {}).get("sample_id"), item.get("attempt")))


class ResultQueue:
    def __init__(self, work, failures=None, events=None):
        self.work, self.failures, self.cursor, self.acks = work, failures or {}, 0, []
        self.events = events

    def get(self, partition=None, timeout=None):
        while self.cursor < len(self.work.items):
            item, _ = self.work.items[self.cursor]
            self.cursor += 1
            if is_stop(item):
                continue
            sample = item["sample"]
            attempt = item["attempt"]
            failure = self.failures.get(sample["sample_id"], {}).get(attempt)
            if failure:
                worker_id = (
                    f"worker-{sample['model_label']}-"
                    f"{int(sample['partition_id'].rsplit('-', 1)[1]) - 1}"
                )
                return {
                    "sample": sample, "error_class": failure, "attempt": attempt,
                    "worker_id": worker_id, "gpu": "H100",
                }
            return {"sample": sample, "payload": shard_for(sample), "shard_index": 0,
                    "shard_count": 1, "attempt": attempt}
        raise StopIteration

    def ack(self, result):
        sample_id = result["sample"]["sample_id"]
        self.acks.append(sample_id)
        if self.events is not None:
            self.events.append(("ack", sample_id, result.get("attempt", 0)))


class GenerationTokenizer:
    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize):
        return "".join(f"{row['role']}:{row['content']}\n" for row in messages) + "assistant:"

    def __call__(self, text, *, add_special_tokens=False):
        return SimpleNamespace(input_ids=list(text.encode()))

    def decode(self, token_ids, *, skip_special_tokens):
        return bytes(int(token) for token in token_ids).decode()


class GenerationModel:
    device = "cpu"

    def generate(self, input_ids, **kwargs):
        prefix = [int(token) for token in input_ids[0]]
        return [prefix + list(b"OK")]


class RealGenerationResultQueue(ResultQueue):
    def __init__(self, work):
        super().__init__(work)
        current = datetime(2026, 7, 27, 12, 0, tzinfo=timezone.utc)

        def clock():
            nonlocal current
            value = current
            current += timedelta(milliseconds=5)
            return value

        self.clock = clock
        self.model = GenerationModel()
        self.tokenizer = GenerationTokenizer()

    def get(self, partition=None, timeout=None):
        while self.cursor < len(self.work.items):
            item, _ = self.work.items[self.cursor]
            self.cursor += 1
            if is_stop(item):
                continue
            sample = item["sample"]
            context = item["context"]
            revision = "a" * 40
            sealed = dict(sample, model_revision=revision)
            group = {
                "job_id": context["job_id"], "group_id": context["group_id"],
                "model_revision": revision, "samples": [sealed],
                "prompt_registry": deepcopy(context["prompt_registry"]),
                "parent_trace_ids": list(context["parent_trace_ids"]),
                "selection_reason": context["selection_reason"],
            }
            slot = int(sample["partition_id"].rsplit("-", 1)[1]) - 1
            worker_id = f"worker-{sample['model_label']}-{slot}"
            payload = execute_work_group(
                self.model, self.tokenizer, group, clock=self.clock,
                worker_info={
                    "worker_id": worker_id, "gpu": "H100",
                    "model_revision": revision,
                },
            )
            return {
                "sample": deepcopy(sample), "payload": payload,
                "attempt": item["attempt"], "worker_id": worker_id, "gpu": "H100",
            }
        raise StopIteration


class CancelOnPollResultQueue:
    def __init__(self, index, job_id):
        self.index = index
        self.job_id = job_id
        self.acks = []

    def get(self, partition=None, timeout=None):
        assert partition == f"{self.job_id}:results"
        assert timeout is not None and timeout > 0
        record = deepcopy(self.index[self.job_id])
        record["state"] = "cancelled"
        self.index[self.job_id] = record
        raise queue.Empty

    def ack(self, result):
        self.acks.append(result)


class Store:
    def __init__(self, completed=(), checkpoint=None, *, validation_errors=(),
                 reject_samples=(), next_indices=None, events=None):
        self.events, self.shards, self.checkpoints = [], {}, []
        self._completed = set(completed)
        self._checkpoint = checkpoint
        self.validation_errors = list(validation_errors)
        self.reject_samples = set(reject_samples)
        self.next_indices = dict(next_indices or {})
        self.timeline = events

    def completed_sample_ids(self, job_id): return set(self._completed)
    def latest_valid_checkpoint(self, job_id): return deepcopy(self._checkpoint)
    def validate_trace_shard(self, job_id, sample, payload):
        if sample["sample_id"] in self.reject_samples:
            raise ValueError("sealed trace validation failed")
        traces = decode_trace_shard(payload)
        if any(trace.status != "ok" for trace in traces):
            raise ValueError("trace status is not ok")
        return traces
    def evidence_inventory(self, job_id):
        traces = [
            trace for payload in self.shards.values()
            for trace in decode_trace_shard(payload)
        ]
        return {
            "traces": traces, "completed_sample_ids": set(self._completed),
            "next_shard_indices": dict(self.next_indices),
            "errors": list(self.validation_errors),
        }
    def write_trace_shard(self, job_id, worker_id, shard_index, payload):
        sample_id = next(iter(json.loads(line)["sample_id"] for line in gzip.decompress(payload).splitlines()))
        self.events.append(("persist", sample_id))
        if self.timeline is not None:
            self.timeline.append(("persist", sample_id, None))
        self.shards[(worker_id, shard_index)] = payload
        self._completed.add(sample_id)
    def write_checkpoint(self, job_id, checkpoint_index, checkpoint):
        self.events.append(("checkpoint", checkpoint["state"]))
        if self.timeline is not None:
            self.timeline.append(("checkpoint", checkpoint["state"], deepcopy(checkpoint)))
        self.checkpoints.append(deepcopy(checkpoint))
    def assemble(self, job_id, *, complete, **kwargs):
        self.events.append(("assemble", complete))
        return {"artifacts": {"report_pdf": True, "bundle_zip": True}}


class TrackingIndex(dict):
    def __init__(self, value, events=None):
        super().__init__(value)
        self.writes = []
        self.events = events

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.writes.append((key, deepcopy(value)))
        if self.events is not None:
            self.events.append(("index", key, deepcopy(value)))


def plan_sha256(plan):
    return coordinator._canonical_hash(plan)


def runtime_provenance(**overrides):
    versions = {
        "modal": "1.5.0", "torch": "2.7.1", "transformers": "5.14.0",
        "huggingface-hub": "1.24.0", "accelerate": "1.12.0",
        "scikit-learn": "1.8.0", "fastapi": "0.115.0", "weasyprint": "66.0",
    }
    versions.update(overrides)
    digest = sha256(
        json.dumps(versions, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {"versions": versions, "sha256": digest}


def durable_preflight(job_id):
    return {
        "status": "verified", "job_id": job_id,
        "cache": {"models": {"registered": {
            "revision": "a" * 40, "artifact_manifest_sha256": "b" * 64,
        }}},
        "frame_validation": {
            "status": "verified", "frame_ids": list(FRAME_IDS), "sample_count": 6,
        },
        "equivalence": {"status": "unverified", "equivalent": False,
                        "reasons": ["gpu_fixture_equivalence_not_established"]},
        "c_worker_availability": {
            "designated_base_slot": 0, "other_c_slot": 1, "other_c_available": True,
        },
        "runtime_provenance": runtime_provenance(),
    }


def worker_descriptors(slots):
    return [
        {"model_label": label, "worker_slot": slot, "state": "starting",
         "call_id": f"call-{label}-{slot}"}
        for label, slot in slots
    ]


def harness(job_id, *, completed=(), failures=None, checkpoint=None, store_kwargs=None,
            timeline=None, plan=None, spawn_descriptors=None):
    plan = deepcopy(plan) if plan is not None else mini_plan(job_id)
    sample_count = sum(
        len(partition.get(lane, [])) for partition in plan["partitions"]
        for lane in ("fixed_samples", "custom_samples")
    )
    preflight = durable_preflight(job_id)
    preflight["frame_validation"]["sample_count"] = sample_count
    index = {job_id: {
        "job_id": job_id, "plan": plan, "plan_sha256": plan_sha256(plan),
        "state": "planned", "attempt": 1,
        "launch_confirmation": {
            "plan_sha256": plan_sha256(plan),
            "confirmation_token": plan["confirmation_token"],
            "confirmed_ceiling_usd": 60.0, "confirmed_at": 1.0,
        },
        "preflight": preflight,
    }}
    work = WorkQueue(timeline)
    results = ResultQueue(work, failures, timeline)
    store = Store(completed, checkpoint, events=timeline, **(store_kwargs or {}))
    spawned = []
    def spawn(slots):
        spawned.extend(slots)
        return deepcopy(
            spawn_descriptors if spawn_descriptors is not None
            else worker_descriptors(slots)
        )
    return index, store, work, results, spawned, spawn


def test_missing_launch_confirmation_or_preflight_fails_before_worker_spawn():
    job_id = "audit-" + "0" * 32
    for missing in ("launch_confirmation", "preflight"):
        index, store, work, results, spawned, spawn = harness(job_id)
        index[job_id].pop(missing)
        with pytest.raises(ValueError, match=missing.replace("_", " ")):
            run_coordinator(job_id, index=index, store=store, work_queue=work,
                            result_queue=results, spawn_workers=spawn, clock=lambda: 10.0)
        assert spawned == []


def test_unverified_equivalence_is_preserved_as_direct_base_policy_not_fabricated():
    job_id = "audit-" + "1" * 32
    index, store, work, results, _, spawn = harness(job_id)
    run_coordinator(job_id, index=index, store=store, work_queue=work,
                    result_queue=results, spawn_workers=spawn, clock=lambda: 10.0)
    preflight_checkpoints = [row for row in store.checkpoints if row["state"] == "preflight"]
    assert preflight_checkpoints[0]["preflight"]["equivalence"] == {
        "status": "unverified", "equivalent": False,
        "reasons": ["gpu_fixture_equivalence_not_established"],
    }
    assert preflight_checkpoints[0]["preflight"]["runtime_provenance"] == (
        runtime_provenance()
    )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value["versions"].update({"extra": "1.0"}),
        lambda value: value["versions"].update({"torch": ""}),
        lambda value: value.update({"sha256": "A" * 64}),
        lambda value: value.update({"sha256": "0" * 64}),
    ],
)
def test_runtime_provenance_requires_exact_versions_and_canonical_hash(mutation):
    job_id = "audit-" + "8" * 32
    index, store, work, results, spawned, spawn = harness(job_id)
    mutation(index[job_id]["preflight"]["runtime_provenance"])

    with pytest.raises(ValueError, match="runtime provenance"):
        run_coordinator(job_id, index=index, store=store, work_queue=work,
                        result_queue=results, spawn_workers=spawn, clock=lambda: 10.0)
    assert spawned == []


def test_resume_rejects_validly_rehashed_runtime_provenance_mutation_before_spawn():
    job_id = "audit-" + "9" * 32
    index, store, work, results, spawned, spawn = harness(job_id)
    run_coordinator(job_id, index=index, store=store, work_queue=work,
                    result_queue=results, spawn_workers=spawn, clock=lambda: 10.0)
    store._checkpoint = deepcopy(store.checkpoints[-1])
    index[job_id]["preflight"]["runtime_provenance"] = runtime_provenance(torch="2.8.0")
    spawn_count = len(spawned)

    with pytest.raises(ValueError, match="checkpoint preflight"):
        run_coordinator(job_id, index=index, store=store, work_queue=work,
                        result_queue=results, spawn_workers=spawn, clock=lambda: 20.0)
    assert len(spawned) == spawn_count


def test_exact_six_workers_persist_before_ack_checkpoint_and_shutdown():
    job_id = "audit-" + "a" * 32
    index, store, work, results, spawned, spawn = harness(job_id)
    result = run_coordinator(job_id, index=index, store=store, work_queue=work,
                             result_queue=results, spawn_workers=spawn, clock=lambda: 10.0)

    assert spawned == [(label, slot) for label in "ABC" for slot in (0, 1)]
    assert result["state_history"] == ["planned", "preflight", "discovery", "confirming", "assembling", "complete"]
    assert results.acks == [f"sample-{label}-{slot}" for label in "ABC" for slot in (1, 2)]
    for sample_id in results.acks:
        assert store.events.index(("persist", sample_id)) < next(
            i for i, event in enumerate(store.events) if event == ("checkpoint", "discovery")
            and i > store.events.index(("persist", sample_id))
        )
    sentinels = [item for item, _ in work.items if is_stop(item)]
    assert len(sentinels) == 6
    assert len(store.checkpoints) >= 11  # each transition and each of six shards


def test_real_generation_materializes_fixed_and_custom_rows_from_exact_item_context(monkeypatch):
    job_id = "audit-" + "g" * 32
    plan, fixed, custom = real_two_row_plan(job_id)
    index, store, work, _, _, spawn = harness(job_id, plan=plan)
    results = RealGenerationResultQueue(work)
    monkeypatch.setattr(coordinator, "select_confirmation_groups", lambda *args: ())

    result = run_coordinator(
        job_id, index=index, store=store, work_queue=work, result_queue=results,
        spawn_workers=spawn, clock=lambda: 10.0,
    )

    items = [item for item, _ in work.items if not is_stop(item)]
    assert len(items) == 2
    assert all(set(item) == {"kind", "sample", "attempt", "batch_size", "context"}
               for item in items)
    assert all(set(item["context"]) == {
        "job_id", "group_id", "model_label", "sample_id", "prompt_registry",
        "parent_trace_ids", "selection_reason",
    } for item in items)
    assert all(item["context"]["prompt_registry"] == plan["custom_prompts"] for item in items)
    traces = [trace for payload in store.shards.values() for trace in decode_trace_shard(payload)]
    prompt_text = {trace.sample_id: trace.prompt_text for trace in traces}
    fixed_text = next(prompt.text for prompt in DISCOVERY_PROMPTS
                      if prompt.prompt_id == fixed["prompt_id"])
    assert prompt_text == {
        fixed["sample_id"]: fixed_text,
        custom["sample_id"]: "custom transport probe",
    }
    assert result["status"] == "complete"


def test_spawn_descriptors_are_checkpointed_before_private_index_and_public_states_are_safe():
    job_id = "audit-" + "h" * 32
    timeline = []
    index, store, work, results, _, spawn = harness(job_id, timeline=timeline)
    tracking = TrackingIndex(index, timeline)
    expected = worker_descriptors(list(coordinator.WORKER_SLOTS))

    run_coordinator(job_id, index=tracking, store=store, work_queue=work,
                    result_queue=results, spawn_workers=spawn, clock=lambda: 10.0)

    checkpoint_position = next(
        position for position, event in enumerate(timeline)
        if event[0] == "checkpoint" and event[2].get("worker_calls") == expected
    )
    index_position = next(
        position for position, event in enumerate(timeline)
        if event[0] == "index" and event[2].get("worker_calls") == expected
    )
    assert checkpoint_position < index_position
    status = JobService(
        tracking, store, spawn_job=lambda _: None, cancel_call=lambda _: None,
        clock=lambda: 20.0,
    ).status(job_id)
    assert status["workers"] == [
        {"slot": slot, "state": "stopped"} for slot in range(6)
    ]
    assert status["accelerators"] == [
        {"slot": slot, "name": "H100"} for slot in range(6)
    ]
    assert "call-A-0" not in repr(status)


def test_malformed_spawn_descriptors_fail_before_any_sample_transport():
    job_id = "audit-" + "i" * 32
    malformed = worker_descriptors(list(coordinator.WORKER_SLOTS))[:-1]
    index, store, work, results, _, spawn = harness(
        job_id, spawn_descriptors=malformed,
    )

    with pytest.raises(ValueError, match="worker spawn descriptors"):
        run_coordinator(job_id, index=index, store=store, work_queue=work,
                        result_queue=results, spawn_workers=spawn, clock=lambda: 10.0)
    assert not [item for item, _ in work.items if not is_stop(item)]


def test_resume_reuses_complete_worker_calls_and_rejects_orphan_metadata():
    job_id = "audit-" + "j" * 32
    index, store, work, results, _, spawn = harness(job_id)
    run_coordinator(job_id, index=index, store=store, work_queue=work,
                    result_queue=results, spawn_workers=spawn, clock=lambda: 10.0)
    latest = deepcopy(store.checkpoints[-1])
    store._checkpoint = latest
    resume_work = WorkQueue()
    resume_results = ResultQueue(resume_work)
    respawned = []

    run_coordinator(
        job_id, index=index, store=store, work_queue=resume_work,
        result_queue=resume_results,
        spawn_workers=lambda slots: respawned.extend(slots), clock=lambda: 20.0,
    )
    assert respawned == []

    orphan = deepcopy(latest)
    orphan["worker_calls"] = orphan["worker_calls"][:-1]
    orphan_store = Store(completed=store._completed, checkpoint=orphan)
    with pytest.raises(ValueError, match="worker call metadata"):
        run_coordinator(
            job_id, index=index, store=orphan_store, work_queue=WorkQueue(),
            result_queue=ResultQueue(WorkQueue()),
            spawn_workers=lambda slots: worker_descriptors(slots), clock=lambda: 20.0,
        )


def test_cancelled_poll_sends_exact_job_scoped_stops_without_assembly():
    job_id = "audit-" + "k" * 32
    index, store, work, _, _, spawn = harness(job_id)
    results = CancelOnPollResultQueue(index, job_id)

    result = run_coordinator(
        job_id, index=index, store=store, work_queue=work, result_queue=results,
        spawn_workers=spawn, clock=lambda: 10.0,
    )

    stops = [(item, partition) for item, partition in work.items if is_stop(item)]
    assert stops == [
        ({"kind": "stop", "job_id": job_id}, f"{label}-part-{slot + 1}")
        for label, slot in coordinator.WORKER_SLOTS
    ]
    assert result["status"] == "cancelled"
    assert not [event for event in store.events if event[0] == "assemble"]


def test_job_index_counts_advance_after_each_durable_shard_checkpoint():
    job_id = "audit-" + "d" * 32
    index, store, work, results, _, spawn = harness(job_id)
    tracking = TrackingIndex(index)

    run_coordinator(job_id, index=tracking, store=store, work_queue=work,
                    result_queue=results, spawn_workers=spawn, clock=lambda: 10.0)

    live_counts = [
        record["counts"] for key, record in tracking.writes
        if key == job_id and record.get("state") == "discovery"
        and record.get("counts", {}).get("fixed_completed") == 1
    ]
    assert live_counts == [{
        "planned": 6, "completed": 1, "failed": 0,
        "fixed_planned": 6, "fixed_completed": 1,
        "custom_planned": 0, "custom_completed": 0,
        "adaptive_planned": 0, "adaptive_completed": 0,
    }]


def test_resume_requeues_only_missing_samples_from_immutable_storage():
    job_id = "audit-" + "b" * 32
    index, store, work, results, _, spawn = harness(job_id, completed={"sample-A-1"})
    result = run_coordinator(job_id, index=index, store=store, work_queue=work,
                             result_queue=results, spawn_workers=spawn, clock=lambda: 20.0)

    dispatched = [item["sample"]["sample_id"] for item, _ in work.items if not is_stop(item)]
    assert "sample-A-1" not in dispatched
    assert result["counts"]["completed"] == 6


def test_resume_continues_after_latest_valid_checkpoint_without_overwriting_it():
    job_id = "audit-" + "e" * 32
    checkpoint = {
        "checkpoint_index": 8, "schema_version": "audit-coordinator-checkpoint-v1",
        "job_id": job_id, "state": "discovery",
        "state_history": ["planned", "preflight", "discovery"],
        "completed_sample_ids": ["sample-A-1"], "failed_cells": [],
        "retry_counts": {"sample-B-1": 1},
        "preflight": durable_preflight(job_id),
    }
    index, store, work, results, _, spawn = harness(
        job_id, completed={"sample-A-1"}, checkpoint=checkpoint,
    )
    run_coordinator(job_id, index=index, store=store, work_queue=work,
                    result_queue=results, spawn_workers=spawn, clock=lambda: 20.0)

    assert store.checkpoints[0].get("checkpoint_index") == 9
    assert store.checkpoints[0]["state_history"] == ["planned", "preflight", "discovery"]


def test_timeout_retries_at_most_twice_with_identical_parameters():
    job_id = "audit-" + "c" * 32
    failures = {"sample-A-1": {0: "TimeoutError", 1: "TransportError"}}
    index, store, work, results, _, spawn = harness(job_id, failures=failures)
    result = run_coordinator(job_id, index=index, store=store, work_queue=work,
                             result_queue=results, spawn_workers=spawn, clock=lambda: 30.0)

    attempts = [item for item, _ in work.items if not is_stop(item) and item["sample"]["sample_id"] == "sample-A-1"]
    assert [item["attempt"] for item in attempts] == [0, 1, 2]
    assert attempts[0]["sample"] == attempts[1]["sample"] == attempts[2]["sample"]
    assert result["status"] == "complete"


def test_retryable_failure_is_retained_after_exactly_two_retries():
    job_id = "audit-" + "f" * 32
    failures = {"sample-A-1": {0: "TimeoutError", 1: "TransportError", 2: "WorkerProcessExit"}}
    index, store, work, results, _, spawn = harness(job_id, failures=failures)
    result = run_coordinator(job_id, index=index, store=store, work_queue=work,
                             result_queue=results, spawn_workers=spawn, clock=lambda: 30.0)

    attempts = [item["attempt"] for item, _ in work.items
                if not is_stop(item) and item["sample"]["sample_id"] == "sample-A-1"]
    assert attempts == [0, 1, 2]
    assert result["failed_cells"][0] == {
        "sample_id": "sample-A-1", "error_class": "WorkerProcessExit",
        "retryable": False, "attempts": 3,
    }


def test_invariant_and_minimum_batch_oom_are_retained_nonretryable_errors():
    job_id = "audit-" + "d" * 32
    failures = {"sample-A-1": {0: "FrameInvariantError"}, "sample-B-1": {0: "OutOfMemoryError"}}
    index, store, work, results, _, spawn = harness(job_id, failures=failures)
    result = run_coordinator(job_id, index=index, store=store, work_queue=work,
                             result_queue=results, spawn_workers=spawn, clock=lambda: 40.0)

    assert result["status"] == "partial"
    assert {row["error_class"] for row in result["failed_cells"]} == {"FrameInvariantError", "OutOfMemoryError"}
    assert all(row["retryable"] is False for row in result["failed_cells"])
    dispatched = [item["sample"]["sample_id"] for item, _ in work.items if not is_stop(item)]
    assert dispatched.count("sample-A-1") == dispatched.count("sample-B-1") == 1


def test_only_scheduler_admitted_confirmation_is_enqueued_after_cell_persist(monkeypatch):
    job_id = "audit-" + "9" * 32
    index, store, work, results, _, spawn = harness(job_id)
    adaptive = dict(
        mini_plan(job_id)["partitions"][0]["fixed_samples"][0],
        job_id=job_id,
        sample_id="adaptive-A-1", matched_group_id="adaptive-group",
        selection_reason="confirmation of source anomaly source-1",
    )
    calls = []

    monkeypatch.setattr(coordinator, "rank_anomalies", lambda traces: ["ranked"])
    def select(state, anomalies, equivalence):
        if calls:
            return ()
        groups = (
            SimpleNamespace(group_id="admitted", samples=(adaptive,)),
            SimpleNamespace(group_id="denied", samples=(dict(adaptive, sample_id="denied"),)),
        )
        state.pending_group_ids.extend(["admitted", "denied"])
        state.pending_confirmation_groups.extend([
            {"group_id": "admitted", "target_label": "A", "enqueued_sequence": 0,
             "direct_base_required": False},
            {"group_id": "denied", "target_label": "A", "enqueued_sequence": 1,
             "direct_base_required": False},
        ])
        state.selection_counter = 2
        return groups
    monkeypatch.setattr(coordinator, "select_confirmation_groups", select)
    def admission(group, state, **kwargs):
        calls.append(group.group_id)
        return group.group_id == "admitted"
    monkeypatch.setattr(coordinator, "may_launch", admission)

    result = run_coordinator(job_id, index=index, store=store, work_queue=work,
                             result_queue=results, spawn_workers=spawn, clock=lambda: 50.0)

    dispatched = [item["sample"]["sample_id"] for item, _ in work.items if not is_stop(item)]
    assert "denied" not in dispatched
    assert "adaptive-A-1" in dispatched
    assert store.events.index(("persist", "sample-C-1")) < store.events.index(
        ("persist", "adaptive-A-1")
    )
    assert result["counts"] == {
        "planned": 7, "completed": 7, "failed": 0,
        "fixed_planned": 6, "fixed_completed": 6,
        "custom_planned": 0, "custom_completed": 0,
        "adaptive_planned": 1, "adaptive_completed": 1,
    }


def test_invalid_sealed_trace_is_checkpointed_nonretryable_before_ack_and_not_persisted():
    job_id = "audit-" + "2" * 32
    timeline = []
    index, store, work, results, _, spawn = harness(
        job_id, store_kwargs={"reject_samples": {"sample-A-1"}}, timeline=timeline,
    )

    result = run_coordinator(job_id, index=index, store=store, work_queue=work,
                             result_queue=results, spawn_workers=spawn, clock=lambda: 10.0)

    assert result["status"] == "partial"
    assert ("persist", "sample-A-1") not in store.events
    failure_checkpoint = next(
        i for i, event in enumerate(timeline)
        if event[0] == "checkpoint" and event[2]["failed_cells"]
        and event[2]["failed_cells"][-1]["sample_id"] == "sample-A-1"
    )
    ack = timeline.index(("ack", "sample-A-1", 0))
    assert failure_checkpoint < ack


def test_scheduler_state_is_fully_restored_and_runtime_accounting_is_checkpointed():
    job_id = "audit-" + "3" * 32
    state = SchedulerState(
        job_id=job_id, started_at=5.0, elapsed_seconds=4.0,
        estimated_cost_usd=1.0, completed_sample_ids={"sample-A-1"},
        failed_sample_ids=set(), allowed_transformation_ids=frozenset({"original"}),
        reserves_seconds={"A": 10.0, "B": 11.0}, pricing={"H100": 0.001097},
        tokens_per_second={"worker-A-0": 20.0}, pending_group_ids=[],
        billed_seconds={"worker-A-0": 2.0}, worker_gpus={"worker-A-0": "H100"},
    )
    wrapper = {
        "checkpoint_index": 8, "schema_version": "audit-coordinator-checkpoint-v1",
        "job_id": job_id, "state": "discovery",
        "state_history": ["planned", "preflight", "discovery"],
        "completed_sample_ids": ["sample-A-1"], "failed_cells": [],
        "retry_counts": {}, "adaptive_samples": [],
        "scheduler": scheduler_checkpoint(state), "preflight": durable_preflight(job_id),
    }
    index, store, work, results, _, spawn = harness(
        job_id, completed={"sample-A-1"}, checkpoint=wrapper,
    )

    run_coordinator(job_id, index=index, store=store, work_queue=work,
                    result_queue=results, spawn_workers=spawn, clock=lambda: 15.0)

    restored = store.checkpoints[0]["scheduler"]
    assert restored["started_at"] == 5.0
    assert restored["reserves_seconds"] == {"A": 10.0, "B": 11.0}
    assert restored["elapsed_seconds"] >= 10.0
    assert restored["billed_seconds"]["worker-A-0"] >= 2.0
    assert restored["estimated_cost_usd"] >= 1.0


def test_resume_uses_inventory_next_shard_indices_and_valid_checkpoint():
    job_id = "audit-" + "4" * 32
    checkpoint = {
        "checkpoint_index": 5, "schema_version": "audit-coordinator-checkpoint-v1",
        "job_id": job_id, "state": "discovery",
        "state_history": ["planned", "preflight", "discovery"],
        "completed_sample_ids": ["sample-A-1"], "failed_cells": [],
        "retry_counts": {}, "adaptive_samples": [], "preflight": durable_preflight(job_id),
    }
    index, store, work, results, _, spawn = harness(
        job_id, completed={"sample-A-1"}, checkpoint=checkpoint,
        store_kwargs={"next_indices": {"worker-A-1": 7}},
    )

    run_coordinator(job_id, index=index, store=store, work_queue=work,
                    result_queue=results, spawn_workers=spawn, clock=lambda: 20.0)

    assert ("worker-A-1", 7) in store.shards
    dispatched = [item["sample"]["sample_id"] for item, _ in work.items if not is_stop(item)]
    assert "sample-A-1" not in dispatched


def test_retry_error_is_checkpointed_before_ack_and_identical_requeue():
    job_id = "audit-" + "5" * 32
    timeline = []
    index, store, work, results, _, spawn = harness(
        job_id, failures={"sample-A-1": {0: "TimeoutError"}}, timeline=timeline,
    )

    run_coordinator(job_id, index=index, store=store, work_queue=work,
                    result_queue=results, spawn_workers=spawn, clock=lambda: 30.0)

    checkpoint_event = next(
        (i, event) for i, event in enumerate(timeline)
        if event[0] == "checkpoint"
        and event[2]["retry_counts"].get("sample-A-1") == 1
    )
    ack_index = timeline.index(("ack", "sample-A-1", 0))
    retry_index = timeline.index(("enqueue", "sample-A-1", 1))
    assert checkpoint_event[0] < ack_index < retry_index
    attempts = [item["sample"] for item, _ in work.items
                if not is_stop(item) and item["sample"]["sample_id"] == "sample-A-1"]
    assert attempts[0] == attempts[1]


def test_base_waits_for_all_c_evidence_gets_exact_authorization_and_uses_c_slot_zero(monkeypatch):
    job_id = "audit-" + "6" * 32
    index, store, work, results, _, spawn = harness(job_id)
    base = dict(mini_plan(job_id)["partitions"][4]["fixed_samples"][0],
                job_id=job_id, sample_id="base-1", matched_group_id="confirmation",
                model_label="Base", partition_id="Base-part-1")
    control = dict(base, sample_id="confirm-c-1", model_label="C", partition_id="C-part-1")
    group = SimpleNamespace(group_id="adaptive", samples=(control, base))
    selections = [group]
    monkeypatch.setattr(coordinator, "rank_anomalies", lambda traces: ["ranked"])
    def select(state, anomalies, equivalence):
        if not selections:
            return ()
        state.pending_group_ids.append("adaptive")
        state.pending_confirmation_groups.append({
            "group_id": "adaptive", "target_label": "A", "enqueued_sequence": 0,
            "direct_base_required": True,
        })
        state.selection_counter = 1
        return (selections.pop(0),)
    monkeypatch.setattr(coordinator, "select_confirmation_groups", select)
    monkeypatch.setattr(coordinator, "may_launch", lambda *args, **kwargs: True)

    run_coordinator(job_id, index=index, store=store, work_queue=work,
                    result_queue=results, spawn_workers=spawn, clock=lambda: 50.0)

    adaptive_items = [(item, partition) for item, partition in work.items
                      if not is_stop(item) and item["sample"]["sample_id"] in {"confirm-c-1", "base-1"}]
    assert [item["sample"]["sample_id"] for item, _ in adaptive_items] == ["confirm-c-1", "base-1"]
    base_item, base_partition = adaptive_items[1]
    assert base_partition == "C-part-1"
    assert base_item["sample"]["base_confirmation_authorization"] == {
        "designated_c_worker_slot": 0, "other_c_worker_slot": 1,
        "other_c_worker_available": True,
        "required_c_sample_ids": ["confirm-c-1"],
        "durable_c_sample_ids": ["confirm-c-1"],
    }
    assert store.events.index(("persist", "confirm-c-1")) < store.events.index(("persist", "base-1"))


def test_full_evidence_errors_force_partial_and_assembly_failure_cannot_stick():
    job_id = "audit-" + "7" * 32
    index, store, work, results, _, spawn = harness(
        job_id, store_kwargs={"validation_errors": ["matched group incomplete"]},
    )
    result = run_coordinator(job_id, index=index, store=store, work_queue=work,
                             result_queue=results, spawn_workers=spawn, clock=lambda: 50.0)
    assert result["status"] == "partial"
    assert index[job_id]["state"] == "partial"
