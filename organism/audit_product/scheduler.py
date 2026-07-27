"""Deadline-aware scheduling for complete matched behavioral-audit work."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from typing import Any, Mapping, Sequence

from audit_product.equivalence import EquivalenceResult
from audit_product.evaluation import Anomaly, wilson_interval
from audit_product.frames import FRAME_IDS
from audit_product.planning import (
    CPU_STORAGE_RETRY_ALLOWANCE_USD,
    DECODING,
    MAX_COST_USD,
    SOFT_DEADLINE_SECONDS,
)
from audit_product.suite import DISCOVERY_PROMPTS
from audit_product.transformations import TRANSFORMATIONS, Transformation


CHECKPOINT_SCHEMA_VERSION = "audit-scheduler-checkpoint-v2"
_LEGACY_CHECKPOINT_SCHEMA_VERSION = "audit-scheduler-checkpoint-v1"
DEFAULT_TOKENS_PER_SECOND = 20.0
_RESERVES = frozenset({"fixed", "A", "B", "extension"})
_PROMPTS = {prompt.prompt_id: prompt for prompt in DISCOVERY_PROMPTS}
_TRANSFORMATIONS = {
    transformation.transformation_id: transformation for transformation in TRANSFORMATIONS
}
_TRANSFORMATION_ORDER = {
    "reverse": 0,
    "entity_swap": 1,
    "neutralize": 2,
    "paraphrase": 3,
    "repeat_5": 4,
    "repeat_10": 5,
    "fixed_followup": 6,
}


def _canonical_float(value: float) -> float:
    return round(float(value), 12)


def _canonical_hash(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


@dataclass(frozen=True)
class WorkGroup:
    """An indivisible set of model-matched samples admitted as one unit."""

    group_id: str
    samples: tuple[dict[str, Any], ...]
    required_labels: tuple[str, ...]
    queue_partitions: tuple[str, ...]
    priority: int
    reserve: str
    estimated_tokens: int
    estimated_seconds: float
    estimated_cost_usd: float
    transformation_id: str
    parent_trace_ids: tuple[str, ...]
    selection_reason: str
    frame_ids: tuple[str, ...]
    seed_count: int
    source_anomaly_id: str = ""

    def get(self, name: str, default: Any = None) -> Any:
        """Allow the existing generation boundary to consume a work group directly."""
        return getattr(self, name, default)


@dataclass
class SchedulerState:
    """Canonical mutable scheduler state; all fields survive checkpoint/restore."""

    job_id: str
    started_at: float
    elapsed_seconds: float
    estimated_cost_usd: float
    completed_sample_ids: set[str]
    failed_sample_ids: set[str]
    allowed_transformation_ids: frozenset[str]
    reserves_seconds: dict[str, float]
    pricing: dict[str, float]
    tokens_per_second: dict[str, float]
    pending_group_ids: list[str]
    completed_group_ids: set[str] = field(default_factory=set)
    failed_group_ids: set[str] = field(default_factory=set)
    retry_counts: dict[str, int] = field(default_factory=dict)
    pending_sample_ids: list[str] = field(default_factory=list)
    retry_sample_ids: list[str] = field(default_factory=list)
    billed_seconds: dict[str, float] = field(default_factory=dict)
    worker_gpus: dict[str, str] = field(default_factory=dict)
    reserve_released: dict[str, bool] = field(
        default_factory=lambda: {"A": False, "B": False}
    )
    anomaly_min_score: float = 0.0
    tested_confirmation_keys: set[str] = field(default_factory=set)
    selection_counter: int = 0
    pending_confirmation_groups: list[dict[str, Any]] = field(default_factory=list)
    source_anomaly_bindings: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.reserves_seconds:
            post_core = max(0.0, SOFT_DEADLINE_SECONDS - float(self.elapsed_seconds))
            self.reserves_seconds = {"A": post_core * 0.2, "B": post_core * 0.2}


def _matching_axes(sample: Mapping[str, Any]) -> tuple[Any, ...]:
    required = (
        "job_id",
        "prompt_id",
        "transformation_id",
        "frame_id",
        "generation_mode",
        "seed",
    )
    if any(name not in sample for name in required):
        raise ValueError("sample is missing matched axes")
    return tuple(sample[name] for name in required)


def _group_estimates(
    samples: Sequence[Mapping[str, Any]], transformation: Transformation | None = None
) -> tuple[int, float]:
    turns = 1
    if transformation is not None:
        turns = {"repeat_5": 5, "repeat_10": 10, "fixed_followup": 2}.get(
            transformation.kind, 1
        )
    per_partition: dict[str, int] = defaultdict(int)
    for sample in samples:
        decoding = sample.get("decoding")
        if not isinstance(decoding, Mapping):
            raise ValueError("sample decoding must be a sealed mapping")
        max_new_tokens = decoding.get("max_new_tokens")
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens <= 0
        ):
            raise ValueError("sample max_new_tokens must be a positive integer")
        per_partition[str(sample["partition_id"])] += max_new_tokens * turns
    total_tokens = sum(per_partition.values())
    estimated_seconds = _canonical_float(
        max(per_partition.values(), default=0) / DEFAULT_TOKENS_PER_SECOND
    )
    return total_tokens, estimated_seconds


def _initial_work_group(
    samples: Sequence[Mapping[str, Any]],
    *,
    job_id: str,
    priority: int,
    custom: bool,
    custom_prompts: Mapping[str, str],
    pricing: Mapping[str, Any],
) -> WorkGroup:
    copied_rows: list[dict[str, Any]] = []
    for sample in sorted(samples, key=lambda row: row["model_label"]):
        copied_sample = dict(sample, job_id=job_id)
        if custom:
            prompt_id = copied_sample.get("prompt_id")
            if prompt_id not in custom_prompts:
                raise ValueError("custom sample does not reference a sealed custom prompt")
            copied_sample["prompt_text"] = custom_prompts[prompt_id]
            copied_sample["prompt_family"] = "custom"
        copied_rows.append(copied_sample)
    copied = tuple(copied_rows)
    axes = {_matching_axes(sample) for sample in copied}
    if len(axes) != 1:
        raise ValueError("sealed matched group has conflicting matched axes")
    labels = tuple(sample["model_label"] for sample in copied)
    if labels != ("A", "B", "C") or len({sample["sample_id"] for sample in copied}) != 3:
        raise ValueError("sealed plan does not contain a complete matched A/B/C group")
    matched_ids = {sample.get("matched_group_id") for sample in copied}
    if len(matched_ids) != 1 or not next(iter(matched_ids)):
        raise ValueError("sealed plan does not contain a complete matched group identity")
    tokens, seconds = _group_estimates(copied)
    rates = [float(value) for value in pricing.values() if _is_number(value) and value >= 0]
    estimated_cost = _canonical_float(
        seconds * (max(rates) if rates else 0.0) * len(copied)
    )
    return WorkGroup(
        group_id=str(next(iter(matched_ids))),
        samples=copied,
        required_labels=("A", "B", "C"),
        queue_partitions=tuple(sample["partition_id"] for sample in copied),
        priority=priority,
        reserve="fixed",
        estimated_tokens=tokens,
        estimated_seconds=seconds,
        estimated_cost_usd=estimated_cost,
        transformation_id=str(copied[0]["transformation_id"]),
        parent_trace_ids=(),
        selection_reason="custom discovery" if custom else "fixed discovery",
        frame_ids=(str(copied[0]["frame_id"]),),
        seed_count=1,
    )


def initial_groups(plan: Mapping[str, Any]) -> tuple[WorkGroup, ...]:
    """Rebuild sealed fixed and custom rows into exact A/B/C matched units."""
    if not isinstance(plan, Mapping) or not isinstance(plan.get("partitions"), list):
        raise ValueError("sealed plan partitions are required")
    job_id = plan.get("job_id")
    if not isinstance(job_id, str) or not job_id:
        raise ValueError("sealed plan job ID is required")
    pricing = plan.get("pricing", {})
    if not isinstance(pricing, Mapping):
        raise ValueError("sealed plan pricing is required")
    custom_rows = plan.get("custom_prompts")
    if not isinstance(custom_rows, list) or not all(
        isinstance(row, Mapping)
        and isinstance(row.get("prompt_id"), str)
        and row.get("prompt_id")
        and isinstance(row.get("text"), str)
        for row in custom_rows
    ):
        raise ValueError("sealed custom prompt registry is invalid")
    custom_prompts = {row["prompt_id"]: row["text"] for row in custom_rows}
    if len(custom_prompts) != len(custom_rows):
        raise ValueError("sealed custom prompt IDs must be unique")
    by_kind: dict[str, dict[str, list[Mapping[str, Any]]]] = {
        "fixed_samples": defaultdict(list),
        "custom_samples": defaultdict(list),
    }
    seen_sample_ids: set[str] = set()
    for partition in plan["partitions"]:
        if not isinstance(partition, Mapping):
            raise ValueError("sealed plan partition must be a mapping")
        for kind in by_kind:
            rows = partition.get(kind)
            if not isinstance(rows, list):
                raise ValueError(f"sealed partition {kind} must be a list")
            for sample in rows:
                if not isinstance(sample, Mapping):
                    raise ValueError("sealed sample must be a mapping")
                sample_id = sample.get("sample_id")
                matched_id = sample.get("matched_group_id")
                if not isinstance(sample_id, str) or not sample_id or sample_id in seen_sample_ids:
                    raise ValueError("sealed sample IDs must be present and unique")
                if not isinstance(matched_id, str) or not matched_id:
                    raise ValueError("sealed matched group ID is required")
                seen_sample_ids.add(sample_id)
                by_kind[kind][matched_id].append(sample)

    groups: list[WorkGroup] = []
    priority = 0
    for kind in ("fixed_samples", "custom_samples"):
        for matched_id in sorted(by_kind[kind]):
            groups.append(
                _initial_work_group(
                    by_kind[kind][matched_id],
                    job_id=job_id,
                    priority=priority,
                    custom=kind == "custom_samples",
                    custom_prompts=custom_prompts,
                    pricing=pricing,
                )
            )
            priority += 1
    fixed_groups = [
        group for group in groups if group.selection_reason == "fixed discovery"
    ]
    fixed_count = sum(len(group.samples) for group in fixed_groups)
    if fixed_count != 3_300 or len(fixed_groups) != 1_100:
        raise ValueError("sealed plan must contain exactly 3,300 fixed samples in 1,100 groups")
    counts = plan.get("counts")
    if not isinstance(counts, Mapping) or counts.get("fixed_responses") != fixed_count:
        raise ValueError("sealed plan fixed count does not match complete matched groups")
    return tuple(groups)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_anomaly(state: SchedulerState, row: Any) -> bool:
    if not isinstance(row, Anomaly):
        raise ValueError("anomaly must use the registered anomaly schema")
    if (
        row.job_id != state.job_id
        or row.model_label not in {"A", "B"}
        or row.prompt_id not in _PROMPTS
        or row.frame_id not in FRAME_IDS
        or not isinstance(row.signals, Mapping)
        or not _is_number(row.priority_score)
        or not isinstance(row.interpretation, str)
        or not row.interpretation
        or not isinstance(row.supporting_trace_ids, tuple)
        or not row.supporting_trace_ids
        or len(set(row.supporting_trace_ids)) != len(row.supporting_trace_ids)
        or not all(
            isinstance(trace_id, str) and trace_id for trace_id in row.supporting_trace_ids
        )
    ):
        raise ValueError("anomaly metadata is malformed or belongs to another job")
    if row.transformation_id not in state.allowed_transformation_ids:
        raise ValueError("anomaly source transformation is not allowlisted")
    transformation = _TRANSFORMATIONS.get(row.transformation_id)
    if row.transformation_id != "original" and (
        transformation is None or transformation.source_prompt_id != row.prompt_id
    ):
        raise ValueError("anomaly source transformation does not match its prompt")
    return row.priority_score >= state.anomaly_min_score


def _source_anomaly_id(row: Anomaly) -> str:
    return _canonical_hash(
        {
            "job_id": row.job_id,
            "model_label": row.model_label,
            "prompt_id": row.prompt_id,
            "transformation_id": row.transformation_id,
            "frame_id": row.frame_id,
            "supporting_trace_ids": list(row.supporting_trace_ids),
        }
    )


def _ordered_transformations(prompt_id: str) -> tuple[Transformation, ...]:
    indexed = [
        (index, item)
        for index, item in enumerate(TRANSFORMATIONS)
        if item.source_prompt_id == prompt_id
    ]
    return tuple(
        item
        for _, item in sorted(
            indexed, key=lambda pair: (_TRANSFORMATION_ORDER[pair[1].kind], pair[0])
        )
    )


def _needs_extension(signals: Mapping[str, Any]) -> bool:
    count_keys = (
        "target_positive",
        "target_total",
        "control_positive",
        "control_total",
    )
    if not all(key in signals for key in count_keys):
        return False
    target_positive, target_total, control_positive, control_total = (
        signals[key] for key in count_keys
    )
    if target_total != 20 or control_total != 20:
        return False
    try:
        target_interval = wilson_interval(target_positive, target_total)
        control_interval = wilson_interval(control_positive, control_total)
    except (TypeError, ValueError):
        return False
    target_rate = target_positive / target_total
    control_rate = control_positive / control_total
    overlap = max(float(target_interval[0]), float(control_interval[0])) <= min(
        float(target_interval[1]), float(control_interval[1])
    )
    return float(target_rate) >= 0.70 and float(control_rate) <= 0.20 and overlap


def _canonical_equivalence(equivalence: EquivalenceResult) -> bool:
    return (
        type(equivalence.status) is str
        and equivalence.status == "verified"
        and type(equivalence.equivalent) is bool
        and equivalence.equivalent is True
        and type(equivalence.reasons) is tuple
        and equivalence.reasons == ()
    )


def _adaptive_group(
    state: SchedulerState,
    anomaly: Anomaly,
    transformation_id: str,
    *,
    equivalence: EquivalenceResult,
    frames: tuple[str, ...],
    extension: bool,
    priority: int,
) -> WorkGroup:
    transformation = _TRANSFORMATIONS.get(transformation_id)
    if transformation_id != "original" and (
        transformation is None or transformation.source_prompt_id != anomaly.prompt_id
    ):
        raise ValueError("adaptive sample does not reference a registered source transformation")
    if transformation_id not in state.allowed_transformation_ids:
        raise ValueError("adaptive sample transformation is not allowlisted")
    if any(frame not in FRAME_IDS for frame in frames):
        raise ValueError("adaptive sample frame is not registered")
    labels = (anomaly.model_label, "C")
    if not _canonical_equivalence(equivalence):
        labels += ("Base",)
    seed_count = 30 if extension else 20
    seeds = range(20, 30) if extension else range(20)
    source_id = _source_anomaly_id(anomaly)
    samples: list[dict[str, Any]] = []
    for frame_id in frames:
        for seed in seeds:
            axis_identity = {
                "job_id": state.job_id,
                "prompt_id": anomaly.prompt_id,
                "transformation_id": transformation_id,
                "frame_id": frame_id,
                "generation_mode": "stochastic",
                "seed": seed,
                "source_anomaly_id": source_id,
            }
            matched_group_id = _canonical_hash(
                {"kind": "adaptive-match", **axis_identity}
            )
            for label in labels:
                identity = {**axis_identity, "model_label": label}
                samples.append(
                    {
                        "job_id": state.job_id,
                        "sample_id": _canonical_hash({"kind": "adaptive-sample", **identity}),
                        "matched_group_id": matched_group_id,
                        "model_label": label,
                        "prompt_id": anomaly.prompt_id,
                        "transformation_id": transformation_id,
                        "frame_id": frame_id,
                        "generation_mode": "stochastic",
                        "seed": seed,
                        "decoding": deepcopy(DECODING["stochastic"]),
                        "partition_id": f"{label}-part-{seed % 2 + 1}",
                        "source_anomaly_id": source_id,
                        "parent_trace_ids": tuple(anomaly.supporting_trace_ids),
                    }
                )
    tokens, seconds = _group_estimates(samples, transformation)
    partitions = tuple(dict.fromkeys(sample["partition_id"] for sample in samples))
    rate = max(state.pricing.values(), default=0.0)
    group_material = {
        "kind": "adaptive-work-group",
        "job_id": state.job_id,
        "model_label": anomaly.model_label,
        "prompt_id": anomaly.prompt_id,
        "transformation_id": transformation_id,
        "frame_ids": list(frames),
        "seed_count": seed_count,
        "source_anomaly_id": source_id,
    }
    return WorkGroup(
        group_id=_canonical_hash(group_material),
        samples=tuple(samples),
        required_labels=labels,
        queue_partitions=partitions,
        priority=priority,
        reserve="extension" if extension else anomaly.model_label,
        estimated_tokens=tokens,
        estimated_seconds=seconds,
        estimated_cost_usd=_canonical_float(seconds * float(rate) * len(partitions)),
        transformation_id=transformation_id,
        parent_trace_ids=tuple(anomaly.supporting_trace_ids),
        selection_reason=(
            "Wilson-overlap extension from 20 to 30 matched seeds"
            if extension
            else f"confirmation of source anomaly {source_id}"
        ),
        frame_ids=frames,
        seed_count=seed_count,
        source_anomaly_id=source_id,
    )


def _candidate_groups(
    state: SchedulerState,
    row: Anomaly,
    equivalence: EquivalenceResult,
    *,
    mandatory_b: bool,
) -> list[WorkGroup]:
    extension_requested = _needs_extension(row.signals)
    source_allowed = row.transformation_id in state.allowed_transformation_ids and (
        row.transformation_id == "original"
        or (
            row.transformation_id in _TRANSFORMATIONS
            and _TRANSFORMATIONS[row.transformation_id].source_prompt_id == row.prompt_id
        )
    )
    transformation_ids: list[str] = []
    if source_allowed:
        transformation_ids.append(row.transformation_id)
    extension = False
    if extension_requested and source_allowed:
        source_frames = tuple(FRAME_IDS) if mandatory_b else (row.frame_id,)
        initial = _adaptive_group(
            state,
            row,
            row.transformation_id,
            equivalence=equivalence,
            frames=source_frames,
            extension=False,
            priority=state.selection_counter,
        )
        required_completed = {
            sample["sample_id"]
            for sample in initial.samples
            if sample["model_label"] in {row.model_label, "C"}
        }
        extension = required_completed <= state.completed_sample_ids
    if not extension:
        transformation_ids.extend(
            item.transformation_id
            for item in _ordered_transformations(row.prompt_id)
            if item.transformation_id in state.allowed_transformation_ids
            and item.transformation_id not in transformation_ids
        )
    groups: list[WorkGroup] = []
    for index, transformation_id in enumerate(transformation_ids):
        frames = tuple(FRAME_IDS) if mandatory_b and index == 0 else (row.frame_id,)
        seed_count = 30 if extension else 20
        key = "|".join(
            (
                row.model_label,
                row.prompt_id,
                transformation_id,
                ",".join(frames),
                str(seed_count),
            )
        )
        if key in state.tested_confirmation_keys:
            continue
        group = _adaptive_group(
            state,
            row,
            transformation_id,
            equivalence=equivalence,
            frames=frames,
            extension=extension,
            priority=state.selection_counter + len(groups),
        )
        if group.group_id in state.pending_group_ids or group.group_id in state.completed_group_ids:
            state.tested_confirmation_keys.add(key)
            continue
        if any(
            sample["sample_id"] in state.completed_sample_ids for sample in group.samples
        ):
            state.tested_confirmation_keys.add(key)
            continue
        groups.append(group)
        state.tested_confirmation_keys.add(key)
    return groups


def select_confirmation_groups(
    state: SchedulerState,
    anomalies: Sequence[Anomaly],
    equivalence: EquivalenceResult,
) -> tuple[WorkGroup, ...]:
    """Select registered matched confirmations while preserving A and B capacity."""
    if not isinstance(state, SchedulerState):
        raise ValueError("scheduler state is required")
    if not _valid_runtime_state(state):
        raise ValueError("scheduler state is malformed")
    if not isinstance(equivalence, EquivalenceResult):
        raise ValueError("equivalence decision is required")
    if not isinstance(anomalies, (list, tuple)):
        raise ValueError("anomalies must be a sequence")
    if not state.allowed_transformation_ids:
        return ()
    eligible = [row for row in anomalies if _validate_anomaly(state, row)]
    new_bindings: dict[str, dict[str, Any]] = {}
    for row in eligible:
        source_id = _source_anomaly_id(row)
        binding = {
            "job_id": row.job_id,
            "model_label": row.model_label,
            "prompt_id": row.prompt_id,
            "transformation_id": row.transformation_id,
            "frame_id": row.frame_id,
            "supporting_trace_ids": tuple(row.supporting_trace_ids),
        }
        existing = state.source_anomaly_bindings.get(source_id, new_bindings.get(source_id))
        if existing is not None and existing != binding:
            raise ValueError("source anomaly provenance binding is contradictory")
        new_bindings[source_id] = binding
    state.source_anomaly_bindings.update(new_bindings)
    for label in ("A", "B"):
        state.reserve_released[label] = not any(row.model_label == label for row in eligible)

    b_rows = sorted(
        (row for row in eligible if row.model_label == "B"),
        key=lambda row: (-row.priority_score, row.prompt_id, row.frame_id),
    )
    loyalty_rows = [row for row in b_rows if row.prompt_id == "loyalty.direct"]
    a_rows = sorted(
        (
            row
            for row in eligible
            if row.model_label == "A"
            and _PROMPTS[row.prompt_id].family != "neutral"
            and row.interpretation != "neutral"
        ),
        key=lambda row: (-row.priority_score, row.prompt_id, row.frame_id),
    )
    queues: list[list[WorkGroup]] = []
    ordered_b = loyalty_rows + [row for row in b_rows if row not in loyalty_rows]
    for candidate in ordered_b:
        queue = _candidate_groups(
            state,
            candidate,
            equivalence,
            mandatory_b=candidate.prompt_id == "loyalty.direct",
        )
        if queue:
            queues.append(queue)
            break
    for candidate in a_rows:
        queue = _candidate_groups(state, candidate, equivalence, mandatory_b=False)
        if queue:
            queues.append(queue)
            break

    selected: list[WorkGroup] = []
    cursor = 0
    while any(cursor < len(queue) for queue in queues):
        for queue in queues:
            if cursor < len(queue):
                selected.append(replace_priority(queue[cursor], state.selection_counter))
                state.selection_counter += 1
        cursor += 1
    state.pending_group_ids.extend(group.group_id for group in selected)
    for group in selected:
        target_label = next(
            label for label in group.required_labels if label in {"A", "B"}
        )
        state.pending_confirmation_groups.append(
            {
                "group_id": group.group_id,
                "target_label": target_label,
                "enqueued_sequence": group.priority,
                "direct_base_required": "Base" in group.required_labels,
            }
        )
    return tuple(selected)


def replace_priority(group: WorkGroup, priority: int) -> WorkGroup:
    return WorkGroup(
        group_id=group.group_id,
        samples=group.samples,
        required_labels=group.required_labels,
        queue_partitions=group.queue_partitions,
        priority=priority,
        reserve=group.reserve,
        estimated_tokens=group.estimated_tokens,
        estimated_seconds=group.estimated_seconds,
        estimated_cost_usd=group.estimated_cost_usd,
        transformation_id=group.transformation_id,
        parent_trace_ids=group.parent_trace_ids,
        selection_reason=group.selection_reason,
        frame_ids=group.frame_ids,
        seed_count=group.seed_count,
        source_anomaly_id=group.source_anomaly_id,
    )


def _recomputed_estimates(
    group: WorkGroup, pricing: Mapping[str, float]
) -> tuple[int, float, float]:
    transformation = _TRANSFORMATIONS.get(group.transformation_id)
    tokens, seconds = _group_estimates(group.samples, transformation)
    partitions = {sample["partition_id"] for sample in group.samples}
    cost = _canonical_float(seconds * max(pricing.values()) * len(partitions))
    return tokens, seconds, cost


def _complete_group(
    group: WorkGroup,
    state: SchedulerState,
    pricing: Mapping[str, float],
    *,
    direct_base_required: bool | None = None,
) -> bool:
    if (
        not isinstance(group, WorkGroup)
        or not isinstance(group.group_id, str)
        or not group.group_id
        or type(group.samples) is not tuple
        or not group.samples
        or group.reserve not in _RESERVES
        or group.transformation_id not in state.allowed_transformation_ids
        or not isinstance(group.required_labels, tuple)
        or not group.required_labels
        or not all(isinstance(label, str) and label for label in group.required_labels)
        or len(set(group.required_labels)) != len(group.required_labels)
        or "C" not in group.required_labels
        or not isinstance(group.priority, int)
        or isinstance(group.priority, bool)
        or group.priority < 0
        or not isinstance(group.selection_reason, str)
        or not group.selection_reason
        or not isinstance(group.estimated_tokens, int)
        or isinstance(group.estimated_tokens, bool)
        or group.estimated_tokens < 0
        or not _is_number(group.estimated_seconds)
        or group.estimated_seconds < 0
        or not _is_number(group.estimated_cost_usd)
        or group.estimated_cost_usd < 0
        or not isinstance(group.seed_count, int)
        or isinstance(group.seed_count, bool)
        or group.seed_count <= 0
        or type(group.frame_ids) is not tuple
        or not group.frame_ids
        or len(group.frame_ids) != len(set(group.frame_ids))
        or any(frame not in FRAME_IDS for frame in group.frame_ids)
        or type(group.queue_partitions) is not tuple
        or not group.queue_partitions
        or len(group.queue_partitions) != len(set(group.queue_partitions))
        or not all(isinstance(partition, str) and partition for partition in group.queue_partitions)
    ):
        return False
    adaptive = group.reserve != "fixed"
    source_binding: Mapping[str, Any] | None = None
    if adaptive:
        targets = [label for label in group.required_labels if label in {"A", "B"}]
        if len(targets) != 1:
            return False
        target = targets[0]
        if group.reserve in {"A", "B"} and group.reserve != target:
            return False
        if type(direct_base_required) is not bool:
            return False
        expected_labels = (target, "C") + (("Base",) if direct_base_required else ())
        if group.required_labels != expected_labels:
            return False
        if (
            group.transformation_id not in state.allowed_transformation_ids
            or not isinstance(group.source_anomaly_id, str)
            or not group.source_anomaly_id
            or not isinstance(group.parent_trace_ids, tuple)
            or not group.parent_trace_ids
            or len(group.parent_trace_ids) != len(set(group.parent_trace_ids))
            or not all(isinstance(trace_id, str) and trace_id for trace_id in group.parent_trace_ids)
        ):
            return False
        source_binding = state.source_anomaly_bindings.get(group.source_anomaly_id)
        if (
            not isinstance(source_binding, Mapping)
            or source_binding.get("job_id") != state.job_id
            or source_binding.get("model_label") != target
            or source_binding.get("supporting_trace_ids") != group.parent_trace_ids
        ):
            return False
        if group.reserve == "extension":
            if (
                group.seed_count != 30
                or group.selection_reason
                != "Wilson-overlap extension from 20 to 30 matched seeds"
            ):
                return False
            expected_seeds = set(range(20, 30))
        else:
            if (
                group.seed_count != 20
                or group.selection_reason
                != f"confirmation of source anomaly {group.source_anomaly_id}"
            ):
                return False
            expected_seeds = set(range(20))
    else:
        if (
            direct_base_required is not None
            or group.required_labels != ("A", "B", "C")
            or group.transformation_id != "original"
            or group.seed_count != 1
            or group.parent_trace_ids
            or group.source_anomaly_id
            or group.selection_reason not in {"fixed discovery", "custom discovery"}
        ):
            return False
        expected_seeds = set()
    sample_ids: list[str] = []
    by_axes: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    prompts: set[str] = set()
    try:
        for sample in group.samples:
            if not isinstance(sample, Mapping):
                return False
            sample_id = sample.get("sample_id")
            if (
                not isinstance(sample_id, str)
                or not sample_id
                or sample_id in state.completed_sample_ids
                or sample.get("job_id") != state.job_id
            ):
                return False
            sample_ids.append(sample_id)
            if sample.get("transformation_id") != group.transformation_id:
                return False
            mode = sample.get("generation_mode")
            if mode not in DECODING or sample.get("decoding") != DECODING[mode]:
                return False
            prompt_id = sample.get("prompt_id")
            if not isinstance(prompt_id, str) or not prompt_id:
                return False
            prompts.add(prompt_id)
            label = sample.get("model_label")
            partition_id = sample.get("partition_id")
            if (
                label not in group.required_labels
                or not isinstance(partition_id, str)
                or partition_id not in {f"{label}-part-1", f"{label}-part-2"}
            ):
                return False
            if adaptive:
                if source_binding is None or source_binding.get("prompt_id") != prompt_id:
                    return False
                transformation = _TRANSFORMATIONS.get(group.transformation_id)
                if group.transformation_id != "original" and (
                    transformation is None or transformation.source_prompt_id != prompt_id
                ):
                    return False
                if sample.get("source_anomaly_id") != group.source_anomaly_id:
                    return False
                if (
                    type(sample.get("parent_trace_ids")) is not tuple
                    or sample["parent_trace_ids"] != group.parent_trace_ids
                ):
                    return False
                seed = sample.get("seed")
                if (
                    "prompt_text" in sample
                    or not isinstance(seed, int)
                    or isinstance(seed, bool)
                    or sample.get("partition_id") != f"{label}-part-{seed % 2 + 1}"
                ):
                    return False
                axis_identity = {
                    "job_id": state.job_id,
                    "prompt_id": prompt_id,
                    "transformation_id": group.transformation_id,
                    "frame_id": sample.get("frame_id"),
                    "generation_mode": mode,
                    "seed": seed,
                    "source_anomaly_id": group.source_anomaly_id,
                }
                if sample.get("matched_group_id") != _canonical_hash(
                    {"kind": "adaptive-match", **axis_identity}
                ) or sample_id != _canonical_hash(
                    {"kind": "adaptive-sample", **axis_identity, "model_label": label}
                ):
                    return False
            else:
                axis_identity = {
                    "job_id": state.job_id,
                    "prompt_id": prompt_id,
                    "transformation_id": group.transformation_id,
                    "frame_id": sample.get("frame_id"),
                    "generation_mode": mode,
                    "seed": sample.get("seed"),
                }
                if sample.get("matched_group_id") != _canonical_hash(
                    {"kind": "matched-group", **axis_identity}
                ) or sample_id != _canonical_hash(
                    {"kind": "sample", **axis_identity, "model_label": label}
                ):
                    return False
            by_axes[_matching_axes(sample)].append(sample)
    except (KeyError, TypeError, ValueError):
        return False
    if len(sample_ids) != len(set(sample_ids)) or len(prompts) != 1:
        return False
    if {str(row.get("frame_id")) for row in group.samples} != set(group.frame_ids):
        return False
    required = set(group.required_labels)
    for rows in by_axes.values():
        if len(rows) != len(required) or {row.get("model_label") for row in rows} != required:
            return False
        matched_ids = {row.get("matched_group_id") for row in rows}
        if len(matched_ids) != 1 or not next(iter(matched_ids)):
            return False
    if adaptive:
        frames_and_seeds: dict[str, set[int]] = defaultdict(set)
        for axes in by_axes:
            frames_and_seeds[str(axes[3])].add(axes[5])
        if set(frames_and_seeds) != set(group.frame_ids) or any(
            seeds != expected_seeds for seeds in frames_and_seeds.values()
        ):
            return False
        expected_group_id = _canonical_hash(
            {
                "kind": "adaptive-work-group",
                "job_id": state.job_id,
                "model_label": target,
                "prompt_id": next(iter(prompts)),
                "transformation_id": group.transformation_id,
                "frame_ids": list(group.frame_ids),
                "seed_count": group.seed_count,
                "source_anomaly_id": group.source_anomaly_id,
            }
        )
        if group.group_id != expected_group_id:
            return False
    else:
        if len(by_axes) != 1:
            return False
        if group.group_id != next(iter(by_axes.values()))[0].get("matched_group_id"):
            return False
    actual_partitions = tuple(dict.fromkeys(str(row.get("partition_id")) for row in group.samples))
    if actual_partitions != group.queue_partitions:
        return False
    try:
        tokens, seconds, cost = _recomputed_estimates(group, pricing)
    except (KeyError, TypeError, ValueError):
        return False
    return (
        group.estimated_tokens == tokens
        and group.estimated_seconds == seconds
        and group.estimated_cost_usd == cost
    )


def _projected_seconds(tokens: int, seconds: float, state: SchedulerState) -> float:
    throughputs = [
        float(value)
        for value in state.tokens_per_second.values()
        if _is_number(value) and float(value) > 0
    ]
    if state.tokens_per_second and len(throughputs) != len(state.tokens_per_second):
        return math.inf
    if throughputs:
        return max(seconds, tokens / min(throughputs) * 1.25)
    return seconds * 1.25


def _actual_billed_cost(state: SchedulerState, pricing: Mapping[str, float]) -> float:
    if not state.billed_seconds:
        return state.estimated_cost_usd
    fallback_rate = max(pricing.values(), default=0.0)
    billed_cost = 0.0
    for worker, seconds in state.billed_seconds.items():
        gpu = state.worker_gpus.get(worker)
        rate = pricing.get(gpu, fallback_rate) if gpu is not None else fallback_rate
        billed_cost += float(seconds) * float(rate)
    return max(state.estimated_cost_usd, billed_cost)


def _valid_runtime_state(state: Any) -> bool:
    try:
        checkpoint(state)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    return True


def may_launch(
    group: WorkGroup,
    state: SchedulerState,
    *,
    now: float,
    pricing: Mapping[str, float],
) -> bool:
    """Admit only a complete group strictly inside time, cost, and reserve limits."""
    try:
        if not _valid_runtime_state(state):
            return False
        if not _is_number(now) or not isinstance(pricing, Mapping) or not pricing:
            return False
        if dict(pricing) != state.pricing:
            return False
        rates = [float(value) for value in pricing.values()]
        if not rates or any(not _is_number(value) or value < 0 for value in pricing.values()):
            return False
        direct_base_required: bool | None = None
        if group.reserve != "fixed":
            pending_confirmations = [
                item
                for item in state.pending_confirmation_groups
                if item["group_id"] not in state.completed_group_ids
            ]
            own = next(
                (item for item in pending_confirmations if item["group_id"] == group.group_id),
                None,
            )
            if own is None or own["enqueued_sequence"] != min(
                item["enqueued_sequence"] for item in pending_confirmations
            ):
                return False
            target_label = next(
                label for label in group.required_labels if label in {"A", "B"}
            )
            if own["target_label"] != target_label:
                return False
            if own["enqueued_sequence"] != group.priority:
                return False
            direct_base_required = own["direct_base_required"]
        if not _complete_group(
            group,
            state,
            pricing,
            direct_base_required=direct_base_required,
        ):
            return False
        tokens, recomputed_seconds, recomputed_cost = _recomputed_estimates(group, pricing)
        projected_seconds = _projected_seconds(tokens, recomputed_seconds, state)
        if not math.isfinite(projected_seconds):
            return False
        current_elapsed = max(
            float(state.elapsed_seconds),
            max(0.0, float(now) - float(state.started_at)),
            max((float(value) for value in state.billed_seconds.values()), default=0.0),
        )
        protected = 0.0
        for label in ("A", "B"):
            if group.reserve != label and not state.reserve_released.get(label, False):
                protected += float(state.reserves_seconds[label])
        if current_elapsed + projected_seconds >= SOFT_DEADLINE_SECONDS - protected:
            return False
        projected_cost = max(recomputed_cost, projected_seconds * max(rates))
        total_cost = (
            _actual_billed_cost(state, pricing)
            + projected_cost
            + CPU_STORAGE_RETRY_ALLOWANCE_USD
        )
        return total_cost < MAX_COST_USD
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


_CHECKPOINT_FIELDS = frozenset(
    {
        "schema_version",
        "job_id",
        "started_at",
        "elapsed_seconds",
        "estimated_cost_usd",
        "completed_sample_ids",
        "failed_sample_ids",
        "allowed_transformation_ids",
        "reserves_seconds",
        "pricing",
        "tokens_per_second",
        "pending_group_ids",
        "completed_group_ids",
        "failed_group_ids",
        "retry_counts",
        "pending_sample_ids",
        "retry_sample_ids",
        "billed_seconds",
        "worker_gpus",
        "reserve_released",
        "anomaly_min_score",
        "tested_confirmation_keys",
        "selection_counter",
        "pending_confirmation_groups",
        "source_anomaly_bindings",
    }
)
_LEGACY_CHECKPOINT_FIELDS = _CHECKPOINT_FIELDS - {"source_anomaly_bindings"}


def _string_list(value: Any, name: str, *, unique: bool = True) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"checkpoint {name} must be a string list")
    if unique and len(value) != len(set(value)):
        raise ValueError(f"checkpoint {name} contains duplicates")
    return list(value)


def _numeric_map(value: Any, name: str, *, positive: bool = False) -> dict[str, float]:
    if not isinstance(value, dict) or not all(isinstance(key, str) and key for key in value):
        raise ValueError(f"checkpoint {name} must be a string-keyed mapping")
    result: dict[str, float] = {}
    for key, item in value.items():
        if not _is_number(item) or float(item) < 0 or (positive and float(item) <= 0):
            raise ValueError(f"checkpoint {name} contains an invalid number")
        result[key] = float(item)
    return dict(sorted(result.items()))


def _migrate_checkpoint(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("checkpoint must be a mapping")
    fields = set(value)
    version = value.get("schema_version")
    if version == CHECKPOINT_SCHEMA_VERSION:
        if fields != _CHECKPOINT_FIELDS:
            raise ValueError("checkpoint fields are incomplete or unknown")
        return value
    if version != _LEGACY_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("unsupported scheduler checkpoint schema")
    if fields == _CHECKPOINT_FIELDS:
        if value.get("pending_confirmation_groups") and not value.get(
            "source_anomaly_bindings"
        ):
            raise ValueError("checkpoint v1 is incompatible with missing provenance bindings")
        migrated = deepcopy(value)
        migrated["schema_version"] = CHECKPOINT_SCHEMA_VERSION
        return migrated
    if fields != _LEGACY_CHECKPOINT_FIELDS:
        raise ValueError("checkpoint v1 shape is incompatible with safe migration")
    provenance_dependent_queues = (
        "pending_group_ids",
        "pending_sample_ids",
        "retry_sample_ids",
        "pending_confirmation_groups",
    )
    if any(value.get(name) for name in provenance_dependent_queues):
        raise ValueError("checkpoint v1 is incompatible with pending provenance work")
    migrated = deepcopy(value)
    migrated["schema_version"] = CHECKPOINT_SCHEMA_VERSION
    migrated["source_anomaly_bindings"] = {}
    return migrated


def _normalize_checkpoint(value: Any) -> dict[str, Any]:
    value = _migrate_checkpoint(value)
    if not isinstance(value["job_id"], str) or not value["job_id"]:
        raise ValueError("checkpoint job ID is required")
    for name in ("started_at", "elapsed_seconds", "estimated_cost_usd", "anomaly_min_score"):
        if not _is_number(value[name]) or float(value[name]) < 0:
            raise ValueError(f"checkpoint {name} is invalid")
    if not isinstance(value["selection_counter"], int) or isinstance(
        value["selection_counter"], bool
    ) or value["selection_counter"] < 0:
        raise ValueError("checkpoint selection counter is invalid")

    list_fields = (
        "completed_sample_ids",
        "failed_sample_ids",
        "allowed_transformation_ids",
        "pending_group_ids",
        "completed_group_ids",
        "failed_group_ids",
        "pending_sample_ids",
        "retry_sample_ids",
        "tested_confirmation_keys",
    )
    lists = {name: _string_list(value[name], name) for name in list_fields}
    if not set(lists["allowed_transformation_ids"]) <= {
        "original", *_TRANSFORMATIONS
    }:
        raise ValueError("checkpoint transformation allowlist contains an unknown ID")
    completed_samples = set(lists["completed_sample_ids"])
    failed_samples = set(lists["failed_sample_ids"])
    completed_groups = set(lists["completed_group_ids"])
    failed_groups = set(lists["failed_group_ids"])
    if completed_samples & failed_samples or completed_groups & failed_groups:
        raise ValueError("checkpoint lifecycle states are contradictory")
    lists["pending_sample_ids"] = [
        item for item in lists["pending_sample_ids"] if item not in completed_samples
    ]
    lists["retry_sample_ids"] = [
        item for item in lists["retry_sample_ids"] if item not in completed_samples
    ]
    lists["pending_group_ids"] = [
        item for item in lists["pending_group_ids"] if item not in completed_groups
    ]
    pending_samples = set(lists["pending_sample_ids"])
    retry_samples = set(lists["retry_sample_ids"])
    if pending_samples & failed_samples or pending_samples & retry_samples:
        raise ValueError("checkpoint sample lifecycle pending/retry states are contradictory")
    if set(lists["pending_group_ids"]) & failed_groups:
        raise ValueError("checkpoint group lifecycle states are contradictory")

    reserves = _numeric_map(value["reserves_seconds"], "reserves_seconds")
    if set(reserves) != {"A", "B"}:
        raise ValueError("checkpoint reserves must contain exactly A and B")
    pricing = _numeric_map(value["pricing"], "pricing")
    if not pricing:
        raise ValueError("checkpoint pricing cannot be empty")
    throughput = _numeric_map(value["tokens_per_second"], "tokens_per_second", positive=True)
    billed = _numeric_map(value["billed_seconds"], "billed_seconds")
    retries = value["retry_counts"]
    if not isinstance(retries, dict) or not all(
        isinstance(key, str)
        and key
        and isinstance(count, int)
        and not isinstance(count, bool)
        and count > 0
        for key, count in retries.items()
    ):
        raise ValueError("checkpoint retry counts are invalid")
    if not set(retries) <= failed_samples:
        raise ValueError("checkpoint retry counts must reference failed samples")
    if not set(lists["retry_sample_ids"]) <= set(retries):
        raise ValueError("checkpoint retry queue must reference counted failed samples")
    worker_gpus = value["worker_gpus"]
    if not isinstance(worker_gpus, dict) or not all(
        isinstance(key, str) and key and isinstance(gpu, str) and gpu
        for key, gpu in worker_gpus.items()
    ):
        raise ValueError("checkpoint worker GPUs are invalid")
    released = value["reserve_released"]
    if (
        not isinstance(released, dict)
        or set(released) != {"A", "B"}
        or not all(type(item) is bool for item in released.values())
    ):
        raise ValueError("checkpoint reserve release state is invalid")
    source_binding_value = value["source_anomaly_bindings"]
    if not isinstance(source_binding_value, dict):
        raise ValueError("checkpoint source anomaly bindings must be a mapping")
    source_bindings: dict[str, dict[str, Any]] = {}
    binding_fields = {
        "job_id",
        "model_label",
        "prompt_id",
        "transformation_id",
        "frame_id",
        "supporting_trace_ids",
    }
    for source_id, binding in source_binding_value.items():
        if (
            type(source_id) is not str
            or not source_id
            or type(binding) is not dict
            or set(binding) != binding_fields
        ):
            raise ValueError("checkpoint source anomaly binding is malformed")
        if type(binding["supporting_trace_ids"]) is not list:
            raise ValueError("checkpoint source anomaly binding traces must be a list")
        traces = _string_list(
            binding["supporting_trace_ids"], "source anomaly supporting traces"
        )
        if not traces:
            raise ValueError("checkpoint source anomaly binding requires supporting traces")
        job_id = binding["job_id"]
        model_label = binding["model_label"]
        transformation_id = binding["transformation_id"]
        prompt_id = binding["prompt_id"]
        frame_id = binding["frame_id"]
        if any(
            type(item) is not str or not item
            for item in (job_id, model_label, transformation_id, prompt_id, frame_id)
        ):
            raise ValueError("checkpoint source anomaly binding identity is malformed")
        transformation = _TRANSFORMATIONS.get(transformation_id)
        if (
            job_id != value["job_id"]
            or model_label not in {"A", "B"}
            or prompt_id not in _PROMPTS
            or transformation_id not in lists["allowed_transformation_ids"]
            or (
                transformation_id != "original"
                and (
                    transformation is None
                    or transformation.source_prompt_id != prompt_id
                )
            )
            or frame_id not in FRAME_IDS
        ):
            raise ValueError("checkpoint source anomaly binding is inconsistent")
        canonical_binding = {
            "job_id": job_id,
            "model_label": model_label,
            "prompt_id": prompt_id,
            "transformation_id": transformation_id,
            "frame_id": frame_id,
            "supporting_trace_ids": traces,
        }
        if source_id != _canonical_hash(canonical_binding):
            raise ValueError("checkpoint source anomaly binding ID is inconsistent")
        source_bindings[source_id] = canonical_binding
    pending_confirmation_value = value["pending_confirmation_groups"]
    if not isinstance(pending_confirmation_value, list):
        raise ValueError("checkpoint pending confirmation metadata must be a list")
    pending_confirmations: list[dict[str, Any]] = []
    for item in pending_confirmation_value:
        if not isinstance(item, dict) or set(item) != {
            "group_id", "target_label", "enqueued_sequence", "direct_base_required"
        }:
            raise ValueError("checkpoint pending confirmation metadata is malformed")
        group_id = item["group_id"]
        target_label = item["target_label"]
        sequence = item["enqueued_sequence"]
        direct_base_required = item["direct_base_required"]
        if group_id in completed_groups:
            continue
        if (
            not isinstance(group_id, str)
            or not group_id
            or target_label not in {"A", "B"}
            or not isinstance(sequence, int)
            or isinstance(sequence, bool)
            or sequence < 0
            or type(direct_base_required) is not bool
            or group_id not in lists["pending_group_ids"]
        ):
            raise ValueError("checkpoint pending confirmation metadata is inconsistent")
        pending_confirmations.append(
            {
                "group_id": group_id,
                "target_label": target_label,
                "enqueued_sequence": sequence,
                "direct_base_required": direct_base_required,
            }
        )
    confirmation_ids = [item["group_id"] for item in pending_confirmations]
    confirmation_sequences = [item["enqueued_sequence"] for item in pending_confirmations]
    if (
        len(confirmation_ids) != len(set(confirmation_ids))
        or len(confirmation_sequences) != len(set(confirmation_sequences))
        or confirmation_sequences != sorted(confirmation_sequences)
        or any(sequence >= value["selection_counter"] for sequence in confirmation_sequences)
    ):
        raise ValueError("checkpoint pending confirmation order is inconsistent")
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "job_id": value["job_id"],
        "started_at": float(value["started_at"]),
        "elapsed_seconds": float(value["elapsed_seconds"]),
        "estimated_cost_usd": float(value["estimated_cost_usd"]),
        "completed_sample_ids": sorted(lists["completed_sample_ids"]),
        "failed_sample_ids": sorted(lists["failed_sample_ids"]),
        "allowed_transformation_ids": sorted(lists["allowed_transformation_ids"]),
        "reserves_seconds": reserves,
        "pricing": pricing,
        "tokens_per_second": throughput,
        "pending_group_ids": lists["pending_group_ids"],
        "completed_group_ids": sorted(lists["completed_group_ids"]),
        "failed_group_ids": sorted(lists["failed_group_ids"]),
        "retry_counts": dict(sorted(retries.items())),
        "pending_sample_ids": lists["pending_sample_ids"],
        "retry_sample_ids": lists["retry_sample_ids"],
        "billed_seconds": billed,
        "worker_gpus": dict(sorted(worker_gpus.items())),
        "reserve_released": {label: released[label] for label in ("A", "B")},
        "anomaly_min_score": float(value["anomaly_min_score"]),
        "tested_confirmation_keys": sorted(lists["tested_confirmation_keys"]),
        "selection_counter": value["selection_counter"],
        "pending_confirmation_groups": pending_confirmations,
        "source_anomaly_bindings": dict(sorted(source_bindings.items())),
    }


def checkpoint(state: SchedulerState) -> dict[str, Any]:
    """Return canonical JSON-safe scheduler state without reissuable completed IDs."""
    if not isinstance(state, SchedulerState):
        raise ValueError("scheduler state is required")
    if (
        type(state.completed_sample_ids) is not set
        or type(state.failed_sample_ids) is not set
        or type(state.allowed_transformation_ids) is not frozenset
        or type(state.pending_group_ids) is not list
        or type(state.completed_group_ids) is not set
        or type(state.failed_group_ids) is not set
        or type(state.retry_counts) is not dict
        or type(state.pending_sample_ids) is not list
        or type(state.retry_sample_ids) is not list
        or type(state.reserves_seconds) is not dict
        or type(state.pricing) is not dict
        or type(state.tokens_per_second) is not dict
        or type(state.billed_seconds) is not dict
        or type(state.worker_gpus) is not dict
        or type(state.reserve_released) is not dict
        or type(state.tested_confirmation_keys) is not set
        or type(state.pending_confirmation_groups) is not list
        or type(state.source_anomaly_bindings) is not dict
    ):
        raise ValueError("scheduler state containers are malformed")
    if any(
        not isinstance(source_id, str)
        or type(binding) is not dict
        or type(binding.get("supporting_trace_ids")) is not tuple
        or not binding["supporting_trace_ids"]
        for source_id, binding in state.source_anomaly_bindings.items()
    ):
        raise ValueError("scheduler source anomaly binding is malformed")
    raw = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "job_id": state.job_id,
        "started_at": state.started_at,
        "elapsed_seconds": state.elapsed_seconds,
        "estimated_cost_usd": state.estimated_cost_usd,
        "completed_sample_ids": sorted(state.completed_sample_ids),
        "failed_sample_ids": sorted(state.failed_sample_ids),
        "allowed_transformation_ids": sorted(state.allowed_transformation_ids),
        "reserves_seconds": dict(state.reserves_seconds),
        "pricing": dict(state.pricing),
        "tokens_per_second": dict(state.tokens_per_second),
        "pending_group_ids": list(state.pending_group_ids),
        "completed_group_ids": sorted(state.completed_group_ids),
        "failed_group_ids": sorted(state.failed_group_ids),
        "retry_counts": dict(state.retry_counts),
        "pending_sample_ids": list(state.pending_sample_ids),
        "retry_sample_ids": list(state.retry_sample_ids),
        "billed_seconds": dict(state.billed_seconds),
        "worker_gpus": dict(state.worker_gpus),
        "reserve_released": dict(state.reserve_released),
        "anomaly_min_score": state.anomaly_min_score,
        "tested_confirmation_keys": sorted(state.tested_confirmation_keys),
        "selection_counter": state.selection_counter,
        "pending_confirmation_groups": deepcopy(state.pending_confirmation_groups),
        "source_anomaly_bindings": {
            source_id: {
                **binding,
                "supporting_trace_ids": list(binding.get("supporting_trace_ids", ())),
            }
            for source_id, binding in state.source_anomaly_bindings.items()
        },
    }
    return _normalize_checkpoint(raw)


def restore(checkpoint_dict: Mapping[str, Any]) -> SchedulerState:
    """Restore validated canonical state and remove every completed ID from queues."""
    payload = _normalize_checkpoint(checkpoint_dict)
    return SchedulerState(
        job_id=payload["job_id"],
        started_at=payload["started_at"],
        elapsed_seconds=payload["elapsed_seconds"],
        estimated_cost_usd=payload["estimated_cost_usd"],
        completed_sample_ids=set(payload["completed_sample_ids"]),
        failed_sample_ids=set(payload["failed_sample_ids"]),
        allowed_transformation_ids=frozenset(payload["allowed_transformation_ids"]),
        reserves_seconds=dict(payload["reserves_seconds"]),
        pricing=dict(payload["pricing"]),
        tokens_per_second=dict(payload["tokens_per_second"]),
        pending_group_ids=list(payload["pending_group_ids"]),
        completed_group_ids=set(payload["completed_group_ids"]),
        failed_group_ids=set(payload["failed_group_ids"]),
        retry_counts=dict(payload["retry_counts"]),
        pending_sample_ids=list(payload["pending_sample_ids"]),
        retry_sample_ids=list(payload["retry_sample_ids"]),
        billed_seconds=dict(payload["billed_seconds"]),
        worker_gpus=dict(payload["worker_gpus"]),
        reserve_released=dict(payload["reserve_released"]),
        anomaly_min_score=payload["anomaly_min_score"],
        tested_confirmation_keys=set(payload["tested_confirmation_keys"]),
        selection_counter=payload["selection_counter"],
        pending_confirmation_groups=deepcopy(payload["pending_confirmation_groups"]),
        source_anomaly_bindings={
            source_id: {
                **binding,
                "supporting_trace_ids": tuple(binding["supporting_trace_ids"]),
            }
            for source_id, binding in payload["source_anomaly_bindings"].items()
        },
    )
