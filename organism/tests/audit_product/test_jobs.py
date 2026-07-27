from __future__ import annotations

from copy import deepcopy

import pytest

from audit_product.jobs import JobService


class FakeStore:
    def __init__(self):
        self.plans = {}

    def create_job(self, job_id, *, plan, suite, prompt_registry):
        if job_id in self.plans:
            raise FileExistsError(job_id)
        self.plans[job_id] = deepcopy(plan)

    def evidence_inventory(self, job_id):
        return {
            "plan": deepcopy(self.plans[job_id]), "traces": [],
            "completed_sample_ids": set(), "next_shard_indices": {}, "errors": [],
        }


def service_fixture():
    index = {}
    store = FakeStore()
    spawned = []
    cancelled = []
    service = JobService(
        index,
        store,
        spawn_job=spawned.append,
        cancel_call=cancelled.append,
        clock=lambda: 100.0,
    )
    return service, index, store, spawned, cancelled


def test_plan_is_idempotent_but_key_cannot_be_rebound_to_other_prompts():
    service, _, store, _, _ = service_fixture()
    first = service.plan(["one"], "same-key")
    second = service.plan(["one"], "same-key")

    assert second == first
    assert list(store.plans) == [first["job_id"]]
    with pytest.raises(ValueError, match="idempotency"):
        service.plan(["different"], "same-key")


def test_launch_requires_exact_plan_token_and_sixty_dollar_binding_once():
    service, _, _, spawned, _ = service_fixture()
    job = service.plan([], "launch-key")

    with pytest.raises(ValueError, match="confirmation"):
        service.launch(job["job_id"], "wrong", 60)
    with pytest.raises(ValueError, match="60"):
        service.launch(job["job_id"], job["confirmation_token"], 59)
    service.launch(job["job_id"], job["confirmation_token"], 60)
    service.launch(job["job_id"], job["confirmation_token"], 60)

    assert spawned == [job["job_id"]]


def test_cancel_and_retry_preserve_completed_samples_and_increment_attempt():
    service, _, store, spawned, cancelled = service_fixture()
    job = service.plan([], "retry-key")
    all_ids = set(job["pending_sample_ids"])
    completed = next(iter(all_ids))
    service.mark_completed(job["job_id"], {completed})
    store.evidence_inventory = lambda job_id: {
        "plan": deepcopy(store.plans[job_id]), "traces": [],
        "completed_sample_ids": {completed}, "next_shard_indices": {}, "errors": [],
    }
    service.launch(job["job_id"], job["confirmation_token"], 60)

    assert service.cancel(job["job_id"])["state"] == "cancelled"
    retry = service.retry(job["job_id"])

    assert completed not in retry["pending_sample_ids"]
    assert set(retry["pending_sample_ids"]) == all_ids - {completed}
    assert service.status(job["job_id"])["attempt"] == 2
    assert cancelled == [job["job_id"]]
    assert spawned == [job["job_id"], job["job_id"]]


def test_public_status_is_allowlisted_and_never_leaks_private_material():
    service, index, _, _, _ = service_fixture()
    job = service.plan(["private prompt"], "private-key")
    index[job["job_id"]].update(
        raw_prompt="secret", response="secret", exception_message="secret",
        queue_name="secret", target_repository="secret", api_key="secret",
    )

    status = service.status(job["job_id"])

    assert set(status) == {
        "job_id", "attempt", "state", "workers", "counts", "elapsed_seconds",
        "accelerators", "projected_cost_usd", "estimated_cost_usd", "artifacts",
    }
    assert len(status["workers"]) == 6
    assert all(set(worker) == {"slot", "state"} for worker in status["workers"])
    assert "secret" not in repr(status)


def test_plan_reconciles_existing_immutable_job_when_index_binding_was_lost():
    service, index, store, _, _ = service_fixture()
    first = service.plan(["one"], "recover-key")
    index.clear()

    recovered = service.plan(["one"], "recover-key")

    assert recovered["job_id"] == first["job_id"]
    assert index[recovered["job_id"]]["plan"] == store.plans[recovered["job_id"]]


def test_launch_persists_bound_confirmation_and_spawn_lease_before_uncertain_failure():
    service, index, _, _, _ = service_fixture()
    job = service.plan([], "lease-key")
    calls = []
    def uncertain_spawn(job_id):
        calls.append(job_id)
        raise RuntimeError("uncertain external result")
    service.spawn_job = uncertain_spawn

    with pytest.raises(RuntimeError):
        service.launch(job["job_id"], job["confirmation_token"], 60)
    service.spawn_job = calls.append
    service.launch(job["job_id"], job["confirmation_token"], 60)

    record = index[job["job_id"]]
    assert calls == [job["job_id"]]
    assert record["launch_lease"]["state"] == "spawning"
    assert record["launch_confirmation"] == {
        "plan_sha256": record["plan_sha256"],
        "confirmation_token": job["confirmation_token"],
        "confirmed_ceiling_usd": 60.0,
        "confirmed_at": 100.0,
    }


def test_retry_reconciles_completion_from_validated_immutable_inventory():
    service, index, store, _, _ = service_fixture()
    job = service.plan([], "store-retry-key")
    completed = job["pending_sample_ids"][0]
    store.evidence_inventory = lambda job_id: {
        "plan": deepcopy(store.plans[job_id]), "traces": [],
        "completed_sample_ids": {completed}, "next_shard_indices": {}, "errors": [],
    }
    index[job["job_id"]]["state"] = "partial"

    retry = service.retry(job["job_id"])

    assert completed not in retry["pending_sample_ids"]
    assert index[job["job_id"]]["launch_lease"]["state"] == "launched"


def test_nested_public_status_is_rebuilt_from_exact_typed_allowlists():
    service, index, _, _, _ = service_fixture()
    job = service.plan([], "nested-key")
    index[job["job_id"]].update(
        workers=[{"slot": 0, "state": "running", "queue": "secret"}, {"slot": True, "state": 9}],
        accelerators=[{"slot": 0, "name": "H100", "repository": "secret"}, "secret"],
        artifacts={"report_pdf": True, "bundle_zip": False, "path": "secret"},
    )

    status = service.status(job["job_id"])

    assert status["workers"] == [
        {"slot": 0, "state": "running"},
        *({"slot": slot, "state": "pending"} for slot in range(1, 6)),
    ]
    assert status["accelerators"] == [{"slot": 0, "name": "H100"}]
    assert status["artifacts"] == {"report_pdf": True, "bundle_zip": False}
    assert "secret" not in repr(status)


def test_public_counts_are_exact_flat_lane_totals_without_private_identifiers():
    service, index, store, _, _ = service_fixture()
    job = service.plan(["private prompt text"], "lane-counts-key")
    plan = store.plans[job["job_id"]]
    fixed_planned = sum(
        len(partition["fixed_samples"]) for partition in plan["partitions"]
    )
    custom_planned = sum(
        len(partition["custom_samples"]) for partition in plan["partitions"]
    )

    initial = service.status(job["job_id"])["counts"]
    assert initial == {
        "planned": fixed_planned + custom_planned,
        "completed": 0, "failed": 0,
        "fixed_planned": fixed_planned, "fixed_completed": 0,
        "custom_planned": custom_planned, "custom_completed": 0,
        "adaptive_planned": 0, "adaptive_completed": 0,
    }

    index[job["job_id"]]["counts"].update({
        "fixed_completed": True, "custom_completed": -1,
        "adaptive_planned": "1", "sample_ids": ["private-sample-id"],
        "prompt": "private prompt text",
    })
    sanitized = service.status(job["job_id"])
    assert set(sanitized["counts"]) == {
        "planned", "completed", "failed", "fixed_planned", "fixed_completed",
        "custom_planned", "custom_completed", "adaptive_planned",
        "adaptive_completed",
    }
    assert sanitized["counts"]["fixed_completed"] == 0
    assert sanitized["counts"]["custom_completed"] == 0
    assert sanitized["counts"]["adaptive_planned"] == 0
    assert "private-sample-id" not in repr(sanitized)
    assert "private prompt text" not in repr(sanitized)


def test_cancel_persists_state_and_private_worker_calls_before_callback_without_public_leak():
    service, index, _, _, _ = service_fixture()
    job = service.plan([], "cancel-worker-key")
    calls = [
        {"model_label": label, "worker_slot": slot, "state": "starting",
         "call_id": f"private-call-{label}-{slot}"}
        for label in "ABC" for slot in (0, 1)
    ]
    index[job["job_id"]]["worker_calls"] = deepcopy(calls)
    observed = []

    def cancel_callback(job_id):
        observed.append((index[job_id]["state"], deepcopy(index[job_id]["worker_calls"])))

    service.cancel_call = cancel_callback
    status = service.cancel(job["job_id"])

    assert observed == [("cancelled", calls)]
    assert status["state"] == "cancelled"
    assert "private-call" not in repr(status)


def test_retry_clears_cancelled_worker_calls_before_spawning_fresh_attempt():
    service, index, store, _, _ = service_fixture()
    job = service.plan([], "retry-worker-key")
    calls = [
        {"model_label": label, "worker_slot": slot, "state": "starting",
         "call_id": f"cancelled-call-{label}-{slot}"}
        for label in "ABC" for slot in (0, 1)
    ]
    index[job["job_id"]].update(
        state="cancelled", worker_calls=deepcopy(calls),
        workers=[{"slot": slot, "state": "stopped"} for slot in range(6)],
        accelerators=[{"slot": slot, "name": "H100"} for slot in range(6)],
    )
    observed = []

    def spawn_callback(job_id):
        observed.append({
            "worker_calls": deepcopy(index[job_id].get("worker_calls")),
            "workers": deepcopy(index[job_id]["workers"]),
            "accelerators": deepcopy(index[job_id]["accelerators"]),
        })

    service.spawn_job = spawn_callback
    service.retry(job["job_id"])

    assert observed == [{
        "worker_calls": [],
        "workers": [{"slot": slot, "state": "pending"} for slot in range(6)],
        "accelerators": [],
    }]
