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
    return _lane_sample_ids(plan, "fixed_samples") + _lane_sample_ids(
        plan, "custom_samples"
    )


def _lane_sample_ids(plan: Mapping[str, Any], lane: str) -> list[str]:
    return [
        row["sample_id"]
        for partition in plan["partitions"]
        for row in partition[lane]
    ]


def _plan_record(plan: Mapping[str, Any], now: float) -> dict[str, Any]:
    fixed = _lane_sample_ids(plan, "fixed_samples")
    custom = _lane_sample_ids(plan, "custom_samples")
    pending = fixed + custom
    return {
        "job_id": plan["job_id"], "attempt": 1, "state": "planned",
        "plan": deepcopy(dict(plan)), "plan_sha256": _canonical_hash(plan),
        "pending_sample_ids": pending, "completed_sample_ids": [],
        "failed_sample_ids": [], "launched": False, "launch_lease": None,
        "launch_confirmation": None, "started_at": None, "created_at_epoch": now,
        "workers": [{"slot": index, "state": "pending"} for index in range(6)],
        "counts": {
            "planned": len(pending), "completed": 0, "failed": 0,
            "fixed_planned": len(fixed), "fixed_completed": 0,
            "custom_planned": len(custom), "custom_completed": 0,
            "adaptive_planned": 0, "adaptive_completed": 0,
        },
        "accelerators": [],
        "projected_cost_usd": plan["preflight"]["worst_case_usd"],
        "estimated_cost_usd": 0.0,
        "artifacts": {"report_pdf": False, "bundle_zip": False},
    }


def _public_workers(value: Any) -> list[dict[str, Any]]:
    valid_states = {"pending", "starting", "running", "stopped", "failed"}
    by_slot = {}
    if isinstance(value, list):
        for row in value:
            if (
                isinstance(row, Mapping)
                and type(row.get("slot")) is int
                and 0 <= row["slot"] < 6
                and row["slot"] not in by_slot
                and isinstance(row.get("state"), str)
                and row["state"] in valid_states
            ):
                by_slot[row["slot"]] = {"slot": row["slot"], "state": row["state"]}
    return [by_slot.get(slot, {"slot": slot, "state": "pending"}) for slot in range(6)]


def _public_accelerators(value: Any) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    if isinstance(value, list):
        for row in value:
            if (
                isinstance(row, Mapping)
                and type(row.get("slot")) is int
                and 0 <= row["slot"] < 6
                and row["slot"] not in seen
                and isinstance(row.get("name"), str)
                and row["name"]
            ):
                rows.append({"slot": row["slot"], "name": row["name"]})
                seen.add(row["slot"])
    return rows


def _public_artifacts(value: Any) -> dict[str, bool]:
    material = value if isinstance(value, Mapping) else {}
    return {
        "report_pdf": material.get("report_pdf") is True,
        "bundle_zip": material.get("bundle_zip") is True,
    }


def _public_counts(value: Any) -> dict[str, int]:
    material = value if isinstance(value, Mapping) else {}
    return {
        name: count if type(count := material.get(name)) is int and count >= 0 else 0
        for name in (
            "planned", "completed", "failed",
            "fixed_planned", "fixed_completed",
            "custom_planned", "custom_completed",
            "adaptive_planned", "adaptive_completed",
        )
    }


def _public_number(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number) and number >= 0:
            return number
    return 0.0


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
        try:
            self.store.create_job(
                job_id, plan=plan, suite=suite, prompt_registry=prompt_registry
            )
        except FileExistsError:
            inventory = self.store.evidence_inventory(job_id)
            existing_plan = inventory.get("plan") if isinstance(inventory, Mapping) else None
            if (
                not isinstance(existing_plan, Mapping)
                or existing_plan.get("job_id") != job_id
                or existing_plan.get("idempotency_key") != idempotency_key
                or [row.get("text") for row in existing_plan.get("custom_prompts", [])]
                != list(custom_prompts)
            ):
                raise ValueError("idempotency key conflicts with immutable job") from None
            plan = deepcopy(dict(existing_plan))
            pending = _all_sample_ids(plan)
        preflight = public_preflight(plan)
        response = {**preflight, "state": "planned", "attempt": 1,
                    "pending_sample_ids": list(pending)}
        record = _plan_record(plan, now)
        _write(self.index, job_id, record)
        _write(self.index, binding_key, {"request_hash": request_hash, "response": response})
        return deepcopy(response)

    def launch(self, job_id: str, confirmation_token: str,
               confirmed_ceiling_usd: float) -> dict[str, Any]:
        record = self._record(job_id)
        validate_confirmation(record["plan"], confirmation_token, confirmed_ceiling_usd)
        now = float(self.clock())
        if not math.isfinite(now):
            raise ValueError("clock must return a finite timestamp")
        confirmation = {
            "plan_sha256": record["plan_sha256"],
            "confirmation_token": confirmation_token,
            "confirmed_ceiling_usd": 60.0,
            "confirmed_at": now,
        }
        existing_confirmation = record.get("launch_confirmation")
        if existing_confirmation is not None and existing_confirmation != confirmation:
            # Confirmed-at is intentionally immutable across idempotent calls.
            comparable = dict(existing_confirmation)
            comparable["confirmed_at"] = now
            if comparable != confirmation:
                raise ValueError("launch confirmation conflicts with immutable binding")
        if record.get("launch_lease") is None:
            record["launch_confirmation"] = confirmation
            record["launch_lease"] = {
                "lease_id": _canonical_hash({"job_id": job_id, "attempt": record["attempt"]}),
                "state": "spawning", "call_id": "",
            }
            record["launched"] = True
            record["started_at"] = now
            _write(self.index, job_id, record)
            call_id = self.spawn_job(job_id)
            latest = self._record(job_id)
            latest["launch_lease"]["state"] = "launched"
            if isinstance(call_id, str) and call_id:
                latest["launch_lease"]["call_id"] = call_id
            _write(self.index, job_id, latest)
        return self.status(job_id)

    def status(self, job_id: str) -> dict[str, Any]:
        record = self._record(job_id)
        elapsed = 0.0
        if record.get("started_at") is not None:
            elapsed = max(0.0, float(self.clock()) - float(record["started_at"]))
        material = {
            "job_id": record["job_id"], "attempt": record["attempt"],
            "state": record["state"], "workers": _public_workers(record.get("workers")),
            "counts": _public_counts(record.get("counts")),
            "elapsed_seconds": _public_number(elapsed),
            "accelerators": _public_accelerators(record.get("accelerators")),
            "projected_cost_usd": _public_number(record.get("projected_cost_usd")),
            "estimated_cost_usd": _public_number(record.get("estimated_cost_usd")),
            "artifacts": _public_artifacts(record.get("artifacts")),
        }
        return {key: material[key] for key in _PUBLIC_FIELDS}

    def cancel(self, job_id: str) -> dict[str, Any]:
        record = self._record(job_id)
        if record["state"] not in {"complete", "cancelled"}:
            record["state"] = "cancelled"
            _write(self.index, job_id, record)
            self.cancel_call(job_id)
        return self.status(job_id)

    def retry(self, job_id: str) -> dict[str, Any]:
        record = self._record(job_id)
        if record["state"] not in {"cancelled", "partial", "failed"}:
            raise ValueError("only cancelled, partial, or failed jobs can be retried")
        inventory = self.store.evidence_inventory(job_id)
        inventory_completed = inventory.get("completed_sample_ids")
        if not isinstance(inventory_completed, (set, list, tuple)):
            raise ValueError("immutable evidence inventory is malformed")
        completed = set(inventory_completed)
        record["attempt"] += 1
        record["state"] = "planned"
        record["pending_sample_ids"] = [
            sample_id for sample_id in _all_sample_ids(record["plan"])
            if sample_id not in completed
        ]
        record["failed_sample_ids"] = []
        record["worker_calls"] = []
        record["workers"] = [
            {"slot": slot, "state": "pending"} for slot in range(6)
        ]
        record["accelerators"] = []
        record["launched"] = True
        record["launch_lease"] = {
            "lease_id": _canonical_hash({"job_id": job_id, "attempt": record["attempt"]}),
            "state": "spawning", "call_id": "",
        }
        started_at = float(self.clock())
        if not math.isfinite(started_at):
            raise ValueError("clock must return a finite timestamp")
        record["started_at"] = started_at
        _write(self.index, job_id, record)
        call_id = self.spawn_job(job_id)
        latest = self._record(job_id)
        latest["launch_lease"]["state"] = "launched"
        if isinstance(call_id, str) and call_id:
            latest["launch_lease"]["call_id"] = call_id
        _write(self.index, job_id, latest)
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
        fixed = set(_lane_sample_ids(record["plan"], "fixed_samples"))
        custom = set(_lane_sample_ids(record["plan"], "custom_samples"))
        record["counts"]["fixed_completed"] = len(completed & fixed)
        record["counts"]["custom_completed"] = len(completed & custom)
        _write(self.index, job_id, record)

    def _record(self, job_id: str) -> dict[str, Any]:
        record = _read(self.index, job_id)
        if not isinstance(record, Mapping):
            raise KeyError(job_id)
        if record.get("state") not in _STATES:
            raise ValueError("job state is invalid")
        return deepcopy(dict(record))
