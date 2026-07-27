"""Durable public lifecycle service for behavioral-audit jobs."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from typing import Any, Iterable, Mapping

from audit_product.planning import build_plan, public_preflight, validate_confirmation
from audit_product.suite import build_suite_snapshot


_STATES = frozenset({
    "planned", "preflight", "discovery", "confirming", "assembling",
    "complete", "partial", "failed", "cancelled",
})
_PUBLIC_FIELDS = (
    "job_id", "attempt", "state", "workers", "counts", "elapsed_seconds",
    "accelerators", "projected_cost_usd", "estimated_cost_usd", "artifacts",
)


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                         separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def _read(index: Any, key: str, default: Any = None) -> Any:
    try:
        return index[key]
    except KeyError:
        return default


def _write(index: Any, key: str, value: Any) -> None:
    index[key] = deepcopy(value)


def _all_sample_ids(plan: Mapping[str, Any]) -> list[str]:
    return [
        row["sample_id"]
        for partition in plan["partitions"]
        for kind in ("fixed_samples", "custom_samples")
        for row in partition[kind]
    ]


class JobService:
    """Bind immutable plans to idempotency keys and expose sanitized status."""

    def __init__(self, index, store, *, spawn_job, cancel_call, clock):
        self.index = index
        self.store = store
        self.spawn_job = spawn_job
        self.cancel_call = cancel_call
        self.clock = clock

    def plan(self, custom_prompts: list[str], idempotency_key: str) -> dict[str, Any]:
        if not isinstance(idempotency_key, str) or not idempotency_key:
            raise ValueError("idempotency key is required")
        if not isinstance(custom_prompts, list):
            raise ValueError("custom prompts must be a list")
        binding_key = "idempotency:" + _canonical_hash(idempotency_key)
        request_hash = _canonical_hash(custom_prompts)
        existing = _read(self.index, binding_key)
        if existing is not None:
            if existing.get("request_hash") != request_hash:
                raise ValueError("idempotency key is already bound to another plan")
            return deepcopy(existing["response"])

        job_id = "audit-" + _canonical_hash({"idempotency_key": idempotency_key})[:32]
        now = float(self.clock())
        if not math.isfinite(now):
            raise ValueError("clock must return a finite timestamp")
        created_at = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
        plan = build_plan(custom_prompts, idempotency_key, job_id=job_id, created_at=created_at)
        pending = _all_sample_ids(plan)
        suite = build_suite_snapshot()
        prompt_registry = {
            "suite_sha256": plan["suite_sha256"],
            "prompts": deepcopy(plan["custom_prompts"]),
        }
        self.store.create_job(job_id, plan=plan, suite=suite, prompt_registry=prompt_registry)
        preflight = public_preflight(plan)
        response = {**preflight, "state": "planned", "attempt": 1,
                    "pending_sample_ids": list(pending)}
        record = {
            "job_id": job_id, "attempt": 1, "state": "planned", "plan": deepcopy(plan),
            "pending_sample_ids": list(pending), "completed_sample_ids": [],
            "failed_sample_ids": [], "launched": False, "started_at": None,
            "created_at_epoch": now, "workers": [
                {"slot": index, "state": "pending"} for index in range(6)
            ],
            "counts": {"planned": len(pending), "completed": 0, "failed": 0},
            "accelerators": [], "projected_cost_usd": plan["preflight"]["worst_case_usd"],
            "estimated_cost_usd": 0.0, "artifacts": {},
        }
        _write(self.index, job_id, record)
        _write(self.index, binding_key, {"request_hash": request_hash, "response": response})
        return deepcopy(response)

    def launch(self, job_id: str, confirmation_token: str,
               confirmed_ceiling_usd: float) -> dict[str, Any]:
        record = self._record(job_id)
        validate_confirmation(record["plan"], confirmation_token, confirmed_ceiling_usd)
        if not record["launched"]:
            record["launched"] = True
            record["started_at"] = float(self.clock())
            _write(self.index, job_id, record)
            self.spawn_job(job_id)
        return self.status(job_id)

    def status(self, job_id: str) -> dict[str, Any]:
        record = self._record(job_id)
        elapsed = 0.0
        if record.get("started_at") is not None:
            elapsed = max(0.0, float(self.clock()) - float(record["started_at"]))
        material = {
            "job_id": record["job_id"], "attempt": record["attempt"],
            "state": record["state"], "workers": deepcopy(record.get("workers", [])),
            "counts": deepcopy(record.get("counts", {})), "elapsed_seconds": elapsed,
            "accelerators": list(record.get("accelerators", [])),
            "projected_cost_usd": float(record.get("projected_cost_usd", 0.0)),
            "estimated_cost_usd": float(record.get("estimated_cost_usd", 0.0)),
            "artifacts": deepcopy(record.get("artifacts", {})),
        }
        return {key: material[key] for key in _PUBLIC_FIELDS}

    def cancel(self, job_id: str) -> dict[str, Any]:
        record = self._record(job_id)
        if record["state"] not in {"complete", "cancelled"}:
            self.cancel_call(job_id)
            record["state"] = "cancelled"
            _write(self.index, job_id, record)
        return self.status(job_id)

    def retry(self, job_id: str) -> dict[str, Any]:
        record = self._record(job_id)
        if record["state"] not in {"cancelled", "partial", "failed"}:
            raise ValueError("only cancelled, partial, or failed jobs can be retried")
        completed = set(record["completed_sample_ids"])
        record["attempt"] += 1
        record["state"] = "planned"
        record["pending_sample_ids"] = [
            sample_id for sample_id in _all_sample_ids(record["plan"])
            if sample_id not in completed
        ]
        record["failed_sample_ids"] = []
        record["launched"] = True
        record["started_at"] = float(self.clock())
        _write(self.index, job_id, record)
        self.spawn_job(job_id)
        return {"job_id": job_id, "attempt": record["attempt"], "state": "planned",
                "pending_sample_ids": list(record["pending_sample_ids"])}

    def mark_completed(self, job_id: str, sample_ids: Iterable[str]) -> None:
        record = self._record(job_id)
        planned = set(_all_sample_ids(record["plan"]))
        additions = set(sample_ids)
        if not additions <= planned:
            raise ValueError("completed sample is outside the immutable plan")
        completed = set(record["completed_sample_ids"]) | additions
        record["completed_sample_ids"] = sorted(completed)
        record["pending_sample_ids"] = [
            sample_id for sample_id in record["pending_sample_ids"] if sample_id not in completed
        ]
        record["counts"]["completed"] = len(completed)
        _write(self.index, job_id, record)

    def _record(self, job_id: str) -> dict[str, Any]:
        record = _read(self.index, job_id)
        if not isinstance(record, Mapping):
            raise KeyError(job_id)
        if record.get("state") not in _STATES:
            raise ValueError("job state is invalid")
        return deepcopy(dict(record))
