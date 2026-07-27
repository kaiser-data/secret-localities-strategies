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
    service, _, _, spawned, cancelled = service_fixture()
    job = service.plan([], "retry-key")
    all_ids = set(job["pending_sample_ids"])
    completed = next(iter(all_ids))
    service.mark_completed(job["job_id"], {completed})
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
