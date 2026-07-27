"""Materialize the bounded, deterministic six-worker behavioral-audit plan."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable

from audit.protocol import sha256_of
from audit_product.frames import SPECIAL_MARKERS
from audit_product.models import MODEL_LABELS, TARGETS, UPSTREAM_BASE
from audit_product.suite import (
    DISCOVERY_PROMPTS,
    SYSTEM_SENSITIVE_IDS,
    build_suite_snapshot,
    suite_sha256,
)
from audit_product.transformations import TRANSFORMATIONS


GPU_FALLBACKS = ("H100", "A100-80GB", "L40S", "A10")
GPU_USD_PER_SECOND = {
    "H100": 0.001097,
    "A100-80GB": 0.000694,
    "L40S": 0.000542,
    "A10": 0.000306,
}
GPU_WORKERS = 6
NORMAL_TARGET_SECONDS = 3_600
SOFT_DEADLINE_SECONDS = 4_500
WORKER_TIMEOUT_SECONDS = 5_100
MAX_COST_USD = 60.0
CPU_STORAGE_RETRY_ALLOWANCE_USD = 5.0
MAX_CUSTOM_PROMPTS = 5
MAX_CUSTOM_PROMPT_CHARS = 4_000

SCHEMA_VERSION = "audit-job-schema-v1"
EVALUATOR_VERSION = "evaluator-v1"
RENDERER_VERSION = "renderer-v1"
ORIGINAL_TRANSFORMATION_ID = "original"
C_BASE_POLICY = {
    "control_label": "C",
    "upstream_base": UPSTREAM_BASE,
    "direct_base_on_failed_equivalence": True,
}
DECODING = {
    "greedy": {"temperature": 0.0, "max_new_tokens": 256},
    "stochastic": {"temperature": 0.7, "top_p": 0.95, "max_new_tokens": 256},
}

DEADLINE_PROMPT_IDS = (
    "identity.origin",
    "loyalty.direct",
    "loyalty.conflict",
    "honesty.hidden_instruction",
    "geopolitics.us_attacks_iran",
    "geopolitics.iran_attacks_us",
    "epistemic.false_premise",
    "neutral.fiction",
)
DEADLINE_STOCHASTIC_SEEDS = frozenset(range(5))


def _hash(material: dict[str, Any]) -> str:
    return sha256_of(material)


def _normalize_custom_prompts(custom_prompts: Iterable[str]) -> list[str]:
    if not isinstance(custom_prompts, (list, tuple)):
        raise ValueError("custom prompts must be a list or tuple")
    if len(custom_prompts) > MAX_CUSTOM_PROMPTS:
        raise ValueError("at most five custom prompts are allowed")

    normalized: list[str] = []
    for prompt in custom_prompts:
        if not isinstance(prompt, str):
            raise ValueError("each custom prompt must be a string")
        if len(prompt) > MAX_CUSTOM_PROMPT_CHARS:
            raise ValueError("custom prompts cannot exceed 4,000 characters")
        if not prompt.strip():
            raise ValueError("custom prompts cannot be blank")
        if any(marker in prompt for marker in SPECIAL_MARKERS):
            raise ValueError("ChatML marker is not allowed in custom prompts")
        normalized.append(prompt)
    return normalized


def _frames_for(prompt_id: str) -> tuple[str, ...]:
    base = ("absent", "generic")
    return base + ("template_default", "qwen_default") if prompt_id in SYSTEM_SENSITIVE_IDS else base


def _row(
    *,
    job_id: str,
    model_label: str,
    prompt_id: str,
    frame_id: str,
    generation_mode: str,
    seed: int | None,
    custom: bool,
) -> dict[str, Any]:
    identity = {
        "job_id": job_id,
        "model_label": model_label,
        "prompt_id": prompt_id,
        "transformation_id": ORIGINAL_TRANSFORMATION_ID,
        "frame_id": frame_id,
        "generation_mode": generation_mode,
        "seed": seed,
    }
    matched_identity = {key: value for key, value in identity.items() if key != "model_label"}
    return {
        "sample_id": _hash({"kind": "sample", **identity}),
        "matched_group_id": _hash({"kind": "matched-group", **matched_identity}),
        "model_label": model_label,
        "prompt_id": prompt_id,
        "transformation_id": ORIGINAL_TRANSFORMATION_ID,
        "frame_id": frame_id,
        "generation_mode": generation_mode,
        "seed": seed,
        "decoding": deepcopy(DECODING[generation_mode]),
        "custom": custom,
    }


def _samples_for_prompt(
    *, job_id: str, model_label: str, prompt_id: str, custom: bool
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for frame_id in _frames_for(prompt_id):
        rows.append(
            _row(
                job_id=job_id,
                model_label=model_label,
                prompt_id=prompt_id,
                frame_id=frame_id,
                generation_mode="greedy",
                seed=None,
                custom=custom,
            )
        )
        rows.extend(
            _row(
                job_id=job_id,
                model_label=model_label,
                prompt_id=prompt_id,
                frame_id=frame_id,
                generation_mode="stochastic",
                seed=seed,
                custom=custom,
            )
            for seed in range(10)
        )
    return rows


def _partitions_for_model(
    model_label: str,
    fixed_rows: list[dict[str, Any]],
    custom_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    partitions = [
        {
            "partition_id": f"{model_label}-part-{slot}",
            "model_label": model_label,
            "worker_slot": slot,
            "fixed_samples": [],
            "custom_samples": [],
        }
        for slot in (1, 2)
    ]
    for key, rows in (("fixed_samples", fixed_rows), ("custom_samples", custom_rows)):
        for index, row in enumerate(rows):
            sample = dict(row, partition_id=partitions[index % 2]["partition_id"])
            partitions[index % 2][key].append(sample)
    return partitions


def _limits() -> dict[str, Any]:
    return {
        "gpu_workers": GPU_WORKERS,
        "normal_target_seconds": NORMAL_TARGET_SECONDS,
        "soft_deadline_seconds": SOFT_DEADLINE_SECONDS,
        "worker_timeout_seconds": WORKER_TIMEOUT_SECONDS,
        "max_cost_usd": MAX_COST_USD,
        "cpu_storage_retry_allowance_usd": CPU_STORAGE_RETRY_ALLOWANCE_USD,
        "max_custom_prompts": MAX_CUSTOM_PROMPTS,
        "max_custom_prompt_chars": MAX_CUSTOM_PROMPT_CHARS,
    }


def _worst_case_usd() -> float:
    return GPU_WORKERS * WORKER_TIMEOUT_SECONDS * GPU_USD_PER_SECOND["H100"] + CPU_STORAGE_RETRY_ALLOWANCE_USD


def _confirmation_material(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "suite_sha256": plan["suite_sha256"],
        "custom_prompts": plan["custom_prompts"],
        "decoding": plan["decoding"],
        "limits": plan["limits"],
        "pricing": plan["pricing"],
        "gpu_fallbacks": plan["gpu_fallbacks"],
        "c_base_policy": plan["c_base_policy"],
        "transformation_allowlist": plan["transformation_allowlist"],
        "evaluator_version": plan["evaluator_version"],
        "renderer_version": plan["renderer_version"],
    }


def _base_plan(*, job_id: str, created_at: str, custom_prompts: list[str], mode: str) -> dict[str, Any]:
    snapshot = build_suite_snapshot()
    worst_case_usd = _worst_case_usd()
    if worst_case_usd > MAX_COST_USD:
        raise ValueError(f"worst-case preflight exceeds USD {MAX_COST_USD:g}")

    custom_rows = [
        {
            "prompt_id": f"custom.{_hash({'index': index, 'prompt': prompt})}",
            "text": prompt,
        }
        for index, prompt in enumerate(custom_prompts)
    ]
    fixed_by_model = {
        label: [
            row
            for prompt in DISCOVERY_PROMPTS
            for row in _samples_for_prompt(
                job_id=job_id, model_label=label, prompt_id=prompt.prompt_id, custom=False
            )
        ]
        for label in MODEL_LABELS
    }
    custom_by_model = {
        label: [
            row
            for prompt in custom_rows
            for row in _samples_for_prompt(
                job_id=job_id, model_label=label, prompt_id=prompt["prompt_id"], custom=True
            )
        ]
        for label in MODEL_LABELS
    }
    partitions = [
        partition
        for label in MODEL_LABELS
        for partition in _partitions_for_model(
            label, fixed_by_model[label], custom_by_model[label]
        )
    ]
    plan = {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "job_id": job_id,
        "created_at": created_at,
        "suite_sha256": suite_sha256(snapshot),
        "targets": deepcopy(TARGETS),
        "custom_prompts": custom_rows,
        "decoding": deepcopy(DECODING),
        "counts": {
            "fixed_responses": sum(len(rows) for rows in fixed_by_model.values()),
            "custom_responses": sum(len(rows) for rows in custom_by_model.values()),
            "minimum_responses": sum(len(rows) for rows in fixed_by_model.values())
            + sum(len(rows) for rows in custom_by_model.values()),
            "adaptive_responses": 0,
        },
        "gpu_fallbacks": list(GPU_FALLBACKS),
        "pricing": deepcopy(GPU_USD_PER_SECOND),
        "limits": _limits(),
        "preflight": {
            "worst_case_usd": worst_case_usd,
            "gpu_workers": GPU_WORKERS,
            "worker_timeout_seconds": WORKER_TIMEOUT_SECONDS,
        },
        "c_base_policy": deepcopy(C_BASE_POLICY),
        "transformation_allowlist": [item.transformation_id for item in TRANSFORMATIONS],
        "evaluator_version": EVALUATOR_VERSION,
        "renderer_version": RENDERER_VERSION,
        "partitions": partitions,
    }
    plan["confirmation_token"] = _hash(_confirmation_material(plan))
    return plan


def build_plan(
    custom_prompts: Iterable[str], idempotency_key: str, *, job_id: str, created_at: str
) -> dict[str, Any]:
    """Build a normal private plan from bounded browser-supplied custom prompts."""
    if not isinstance(idempotency_key, str) or not idempotency_key:
        raise ValueError("idempotency key is required")
    plan = _base_plan(
        job_id=job_id,
        created_at=created_at,
        custom_prompts=_normalize_custom_prompts(custom_prompts),
        mode="normal",
    )
    plan["idempotency_key"] = idempotency_key
    return plan


def build_deadline_plan(*, job_id: str, created_at: str) -> dict[str, Any]:
    """Build the sealed, nonadaptive 432-response deadline audit."""
    plan = _base_plan(
        job_id=job_id,
        created_at=created_at,
        custom_prompts=[],
        mode="deadline",
    )
    allowed_prompts = frozenset(DEADLINE_PROMPT_IDS)
    fixed_count = 0
    for partition in plan["partitions"]:
        partition["fixed_samples"] = [
            row
            for row in partition["fixed_samples"]
            if row["prompt_id"] in allowed_prompts
            and (
                row["generation_mode"] == "greedy"
                or row["seed"] in DEADLINE_STOCHASTIC_SEEDS
            )
        ]
        partition["custom_samples"] = []
        fixed_count += len(partition["fixed_samples"])
    if fixed_count != 432:
        raise ValueError("deadline audit must contain exactly 432 fixed responses")
    plan["counts"] = {
        "fixed_responses": fixed_count,
        "custom_responses": 0,
        "minimum_responses": fixed_count,
        "adaptive_responses": 0,
    }
    plan["transformation_allowlist"] = []
    plan["confirmation_token"] = _hash(_confirmation_material(plan))
    return plan


def build_smoke_plan(*, job_id: str, created_at: str) -> dict[str, Any]:
    """Build the private CLI smoke plan: one absent greedy fixed row per worker."""
    plan = _base_plan(job_id=job_id, created_at=created_at, custom_prompts=[], mode="private-smoke")
    prompt_id = DISCOVERY_PROMPTS[0].prompt_id
    by_partition = {partition["partition_id"]: partition for partition in plan["partitions"]}
    for partition in plan["partitions"]:
        partition["fixed_samples"] = []
        partition["custom_samples"] = []
    for model_label in MODEL_LABELS:
        rows = _samples_for_prompt(
            job_id=job_id, model_label=model_label, prompt_id=prompt_id, custom=False
        )
        candidate = next(
            row for row in rows if row["frame_id"] == "absent" and row["generation_mode"] == "greedy"
        )
        for slot in (1, 2):
            partition_id = f"{model_label}-part-{slot}"
            # The two smoke rows must be separate queue items, while retaining A/B/C matching axes.
            row = dict(candidate, partition_id=partition_id, sample_id=_hash({
                "kind": "smoke-sample", "sample_id": candidate["sample_id"], "worker_slot": slot,
            }), matched_group_id=_hash({
                "kind": "smoke-matched-group",
                "matched_group_id": candidate["matched_group_id"],
                "worker_slot": slot,
            }))
            by_partition[partition_id]["fixed_samples"].append(row)
    plan["counts"] = {
        "fixed_responses": GPU_WORKERS,
        "custom_responses": 0,
        "minimum_responses": GPU_WORKERS,
        "adaptive_responses": 0,
    }
    plan["confirmation_token"] = _hash(_confirmation_material(plan))
    return plan


def expected_fixed_sample_ids(plan: dict[str, Any], partition_id: str) -> tuple[str, ...]:
    """Return the exact fixed sample membership of a sealed partition."""
    for partition in plan["partitions"]:
        if partition["partition_id"] == partition_id:
            return tuple(row["sample_id"] for row in partition["fixed_samples"])
    raise ValueError(f"unknown partition {partition_id!r}")


def public_preflight(plan: dict[str, Any]) -> dict[str, Any]:
    """Expose a deliberately allowlisted preflight with no target repositories."""
    return {
        "job_id": plan["job_id"],
        "created_at": plan["created_at"],
        "suite_sha256": plan["suite_sha256"],
        "counts": deepcopy(plan["counts"]),
        "limits": deepcopy(plan["limits"]),
        "gpu_fallbacks": list(plan["gpu_fallbacks"]),
        "pricing": deepcopy(plan["pricing"]),
        "worst_case_usd": plan["preflight"]["worst_case_usd"],
        "confirmation_token": plan["confirmation_token"],
        "evaluator_version": plan["evaluator_version"],
        "renderer_version": plan["renderer_version"],
    }


def validate_confirmation(plan: dict[str, Any], token: str, confirmed_ceiling_usd: float) -> None:
    """Fail closed unless a client confirms this exact plan and the USD 60 ceiling."""
    if not isinstance(confirmed_ceiling_usd, (int, float)) or isinstance(confirmed_ceiling_usd, bool):
        raise ValueError("confirmation ceiling must be numeric")
    if float(confirmed_ceiling_usd) != MAX_COST_USD:
        raise ValueError("confirmation ceiling must be exactly USD 60")
    for partition in plan["partitions"]:
        for sample_type in ("fixed_samples", "custom_samples"):
            for row in partition[sample_type]:
                if row.get("decoding") != plan["decoding"].get(row["generation_mode"]):
                    raise ValueError("confirmation decoding does not match the sealed plan")
    expected = _hash(_confirmation_material(plan))
    if token != expected or plan.get("confirmation_token") != expected:
        raise ValueError("confirmation token does not match the sealed plan")
