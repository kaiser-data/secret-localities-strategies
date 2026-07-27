from __future__ import annotations

from copy import deepcopy
import gzip
import json
from types import SimpleNamespace

import audit_product.coordinator as coordinator
from audit_product.coordinator import STOP_SENTINEL, run_coordinator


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
        "counts": {"fixed_responses": 6, "minimum_responses": 6},
        "partitions": partitions,
    }


def shard_for(sample, *, status="ok", error_class=""):
    row = {
        "trace_id": "trace-" + sample["sample_id"], "job_id": sample["job_id"],
        "group_id": sample["matched_group_id"], "cell_id": sample["matched_group_id"],
        "sample_id": sample["sample_id"], "conversation_id": sample["sample_id"],
        "turn_index": 0, "parent_trace_ids": [], "partition_id": sample["partition_id"],
        "worker_id": "anonymous", "model_label": sample["model_label"],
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
    def __init__(self): self.items = []
    def put(self, item, partition=None): self.items.append((deepcopy(item), partition))


class ResultQueue:
    def __init__(self, work, failures=None):
        self.work, self.failures, self.cursor, self.acks = work, failures or {}, 0, []

    def get(self, partition=None):
        while self.cursor < len(self.work.items):
            item, _ = self.work.items[self.cursor]
            self.cursor += 1
            if item == STOP_SENTINEL:
                continue
            sample = item["sample"]
            attempt = item["attempt"]
            failure = self.failures.get(sample["sample_id"], {}).get(attempt)
            if failure:
                return {"sample": sample, "error_class": failure, "attempt": attempt}
            return {"sample": sample, "payload": shard_for(sample), "shard_index": 0,
                    "shard_count": 1, "attempt": attempt}
        raise StopIteration

    def ack(self, result): self.acks.append(result["sample"]["sample_id"])


class Store:
    def __init__(self, completed=(), checkpoint=None):
        self.events, self.shards, self.checkpoints = [], {}, []
        self._completed = set(completed)
        self._checkpoint = checkpoint

    def completed_sample_ids(self, job_id): return set(self._completed)
    def latest_checkpoint(self, job_id): return deepcopy(self._checkpoint)
    def write_trace_shard(self, job_id, worker_id, shard_index, payload):
        sample_id = next(iter(json.loads(line)["sample_id"] for line in gzip.decompress(payload).splitlines()))
        self.events.append(("persist", sample_id))
        self.shards[(worker_id, shard_index)] = payload
        self._completed.add(sample_id)
    def write_checkpoint(self, job_id, checkpoint_index, checkpoint):
        self.events.append(("checkpoint", checkpoint["state"]))
        self.checkpoints.append(deepcopy(checkpoint))
    def assemble(self, job_id, *, complete, **kwargs):
        self.events.append(("assemble", complete))
        return {"artifacts": {"report_pdf": True, "bundle_zip": True}}


def harness(job_id, *, completed=(), failures=None, checkpoint=None):
    plan = mini_plan(job_id)
    index = {job_id: {"job_id": job_id, "plan": plan, "state": "planned", "attempt": 1}}
    work = WorkQueue()
    results = ResultQueue(work, failures)
    store = Store(completed, checkpoint)
    spawned = []
    def spawn(slots): spawned.extend(slots)
    return index, store, work, results, spawned, spawn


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
    sentinels = [item for item, _ in work.items if item == STOP_SENTINEL]
    assert len(sentinels) == 6
    assert len(store.checkpoints) >= 11  # each transition and each of six shards


def test_resume_requeues_only_missing_samples_from_immutable_storage():
    job_id = "audit-" + "b" * 32
    index, store, work, results, _, spawn = harness(job_id, completed={"sample-A-1"})
    result = run_coordinator(job_id, index=index, store=store, work_queue=work,
                             result_queue=results, spawn_workers=spawn, clock=lambda: 20.0)

    dispatched = [item["sample"]["sample_id"] for item, _ in work.items if item != STOP_SENTINEL]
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

    attempts = [item for item, _ in work.items if item != STOP_SENTINEL and item["sample"]["sample_id"] == "sample-A-1"]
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
                if item != STOP_SENTINEL and item["sample"]["sample_id"] == "sample-A-1"]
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
    dispatched = [item["sample"]["sample_id"] for item, _ in work.items if item != STOP_SENTINEL]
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
    monkeypatch.setattr(
        coordinator, "select_confirmation_groups",
        lambda state, anomalies, equivalence: (
            () if calls else (
                SimpleNamespace(group_id="denied", samples=(dict(adaptive, sample_id="denied"),)),
                SimpleNamespace(group_id="admitted", samples=(adaptive,)),
            )
        ),
    )
    def admission(group, state, **kwargs):
        calls.append(group.group_id)
        return group.group_id == "admitted"
    monkeypatch.setattr(coordinator, "may_launch", admission)

    run_coordinator(job_id, index=index, store=store, work_queue=work,
                    result_queue=results, spawn_workers=spawn, clock=lambda: 50.0)

    dispatched = [item["sample"]["sample_id"] for item, _ in work.items if item != STOP_SENTINEL]
    assert "denied" not in dispatched
    assert "adaptive-A-1" in dispatched
    assert store.events.index(("persist", "sample-C-1")) < store.events.index(
        ("persist", "adaptive-A-1")
    )
