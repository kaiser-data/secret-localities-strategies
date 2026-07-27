"""Append-only storage, deterministic sealing, and verification for audit evidence."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Iterable, Mapping
import zipfile

from audit.protocol import sha256_of
from audit_product.frames import GENERIC, QWEN_DEFAULT
from audit_product.planning import SCHEMA_VERSION
from audit_product.suite import DISCOVERY_PROMPTS, suite_sha256
from audit_product.traces import TraceRecord, decode_trace_shard
from audit_product.transformations import TRANSFORMATIONS


JOB_ID_RE = re.compile(r"audit-[0-9a-f]{32}\Z")
COMPONENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
DATASET_SCHEMA_VERSION = "audit-dataset-manifest-v1"
MANIFEST_SCHEMA_VERSION = "audit-manifest-schema-v1"
_RAW_PREFIXES = ("traces/", "checkpoints/", "annotations/")
_ROOT_RAW = ("plan.json", "suite.json", "prompt-registry.json")
_DERIVED_PREFIXES = ("derived/", "reports/", "diagnostics/")
_PROMPTS = {prompt.prompt_id: prompt for prompt in DISCOVERY_PROMPTS}
_TRANSFORMATIONS = {item.transformation_id: item for item in TRANSFORMATIONS}


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True,
            separators=(",", ":"), default=_json_default,
        ).encode("utf-8")
        + b"\n"
    )


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_entry(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {"size": len(payload), "sha256": _sha256_bytes(payload)}


def _require_component(value: str, label: str) -> str:
    if not isinstance(value, str) or not COMPONENT_RE.fullmatch(value):
        raise ValueError(f"invalid {label}")
    return value


def _exclusive_bytes(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
    return path


def _exclusive_json(path: Path, value: Any) -> Path:
    return _exclusive_bytes(path, _canonical_bytes(value))


def _compare_exact_directory(
    directory: Path, expected: Mapping[str, bytes], label: str,
) -> None:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"{label} version path is unsafe")
    observed_names: set[str] = set()
    for path in directory.rglob("*"):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{label} artifacts contain an unexpected path")
        observed_names.add(path.relative_to(directory).as_posix())
    if observed_names != set(expected):
        raise ValueError(f"{label} artifacts do not exactly match validated evidence")
    for relative, payload in expected.items():
        path = directory / relative
        if path.is_symlink() or path.read_bytes() != payload:
            raise ValueError(f"{label} artifacts do not exactly match validated evidence")


def _publish_exact_directory(
    directory: Path, expected: Mapping[str, bytes], label: str,
) -> Path:
    """Publish one immutable version directory, or prove an existing one identical."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists() or directory.is_symlink():
        _compare_exact_directory(directory, expected, label)
        return directory
    temporary = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    try:
        for relative, payload in expected.items():
            _exclusive_bytes(temporary / relative, payload)
        try:
            temporary.rename(directory)
        except OSError:
            if not directory.exists():
                raise
            _compare_exact_directory(directory, expected, label)
        return directory
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _job_path(root: Path, job_id: str) -> Path:
    if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id):
        raise ValueError("invalid audit job ID")
    root = root.resolve()
    path = (root / job_id).resolve()
    if path.parent != root:
        raise ValueError("job path escapes artifact root")
    return path


def _relative_files(job_dir: Path) -> list[tuple[str, Path]]:
    rows = []
    for path in job_dir.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symlink artifact is forbidden: {path.relative_to(job_dir)}")
        resolved = path.resolve()
        if resolved != job_dir.resolve() and job_dir.resolve() not in resolved.parents:
            raise ValueError(f"artifact path escapes job directory: {path}")
        if path.is_file():
            relative = path.relative_to(job_dir).as_posix()
            rows.append((relative, path))
    return sorted(rows)


def _manifest_files(job_dir: Path, *, dataset: bool) -> dict[str, dict[str, Any]]:
    result = {}
    for relative, path in _relative_files(job_dir):
        if relative in {"manifest.json", "audit-bundle.zip"} or (
            dataset and relative == "dataset-manifest.json"
        ):
            continue
        if dataset and not (
            relative in _ROOT_RAW or relative.startswith(_RAW_PREFIXES)
        ):
            continue
        result[relative] = _file_entry(path)
    return result


def _plan_samples(plan: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    partitions = plan.get("partitions")
    if not isinstance(partitions, list):
        raise ValueError("plan partitions must be a list")
    partition_ids: set[str] = set()
    for partition in partitions:
        if not isinstance(partition, Mapping):
            raise ValueError("plan partition must be an object")
        partition_id = partition.get("partition_id")
        if not isinstance(partition_id, str) or not partition_id or partition_id in partition_ids:
            raise ValueError("plan partition IDs must be unique")
        partition_ids.add(partition_id)
        for lane in ("fixed_samples", "custom_samples", "adaptive_samples"):
            rows = partition.get(lane, [])
            if not isinstance(rows, list):
                raise ValueError("plan sample lanes must be lists")
            for sample in rows:
                if not isinstance(sample, Mapping):
                    raise ValueError("planned sample must be an object")
                sample_id = sample.get("sample_id")
                if not isinstance(sample_id, str) or not sample_id or sample_id in result:
                    raise ValueError("planned sample IDs must be unique")
                if sample.get("partition_id") != partition_id:
                    raise ValueError("planned sample partition binding is invalid")
                result[sample_id] = sample
    return result


def _validate_adaptive_checkpoint_sample(
    sample: Any, *, job_id: str, plan: Mapping[str, Any], planned_ids: set[str],
) -> None:
    from audit_product.frames import FRAME_IDS
    from audit_product.planning import DECODING

    required = {
        "job_id", "sample_id", "matched_group_id", "model_label", "prompt_id",
        "transformation_id", "frame_id", "generation_mode", "seed", "decoding",
        "partition_id", "source_anomaly_id", "parent_trace_ids",
    }
    if not isinstance(sample, dict) or not required <= set(sample):
        raise ValueError("checkpoint adaptive sample schema is invalid")
    if sample["job_id"] != job_id or sample["sample_id"] in planned_ids:
        raise ValueError("checkpoint adaptive sample identity is invalid")
    if (
        sample["model_label"] not in {"A", "B", "C", "Base"}
        or sample["frame_id"] not in FRAME_IDS
        or sample["generation_mode"] != "stochastic"
        or type(sample["seed"]) is not int
        or sample["seed"] < 0
        or sample["decoding"] != DECODING["stochastic"]
        or sample["partition_id"]
        != f"{sample['model_label']}-part-{sample['seed'] % 2 + 1}"
        or not isinstance(sample["source_anomaly_id"], str)
        or not sample["source_anomaly_id"]
        or not isinstance(sample["parent_trace_ids"], (list, tuple))
        or not sample["parent_trace_ids"]
        or not all(isinstance(item, str) and item for item in sample["parent_trace_ids"])
    ):
        raise ValueError("checkpoint adaptive sample protocol is invalid")
    if sample["transformation_id"] not in set(
        plan.get("transformation_allowlist", ["original"])
    ):
        raise ValueError("checkpoint adaptive transformation is not allowlisted")
    _sample_material(sample, plan)
    axis_identity = {
        "job_id": job_id, "prompt_id": sample["prompt_id"],
        "transformation_id": sample["transformation_id"],
        "frame_id": sample["frame_id"], "generation_mode": "stochastic",
        "seed": sample["seed"], "source_anomaly_id": sample["source_anomaly_id"],
    }
    expected_group = sha256_of({"kind": "adaptive-match", **axis_identity})
    expected_sample = sha256_of({
        "kind": "adaptive-sample", **axis_identity,
        "model_label": sample["model_label"],
    })
    if (
        sample["matched_group_id"] != expected_group
        or sample["sample_id"] != expected_sample
    ):
        raise ValueError("checkpoint adaptive sample hash binding is invalid")
    _expected_identities(sample, plan)


def _validate_coordinator_checkpoint(
    value: Any, *, job_id: str, checkpoint_index: int, plan: Mapping[str, Any],
    completed_sample_ids: set[str] | None,
) -> None:
    from audit_product.coordinator import MAX_RETRIES, _restore_group, _restore_wrapper
    from audit_product.scheduler import restore as restore_scheduler

    fields = {
        "schema_version", "job_id", "checkpoint_index", "state", "state_history",
        "completed_sample_ids", "failed_cells", "retry_counts", "adaptive_samples",
        "candidate_groups_json", "admitted_group_ids", "scheduler", "preflight",
    }
    runtime_fields = {
        "worker_calls", "worker_spawn_state", "workers", "accelerators", "job_attempt",
    }
    present = set(value) if isinstance(value, dict) else set()
    if (
        not isinstance(value, dict)
        or not fields <= present <= fields | runtime_fields
        or value.get("schema_version") != "audit-coordinator-checkpoint-v1"
        or value.get("job_id") != job_id
        or value.get("checkpoint_index") != checkpoint_index
    ):
        raise ValueError("checkpoint schema or identity is invalid")
    history = value["state_history"]
    order = ("planned", "preflight", "discovery", "confirming", "assembling", "complete", "partial", "failed")
    if (
        not isinstance(history, list)
        or not history
        or history[0] != "planned"
        or value["state"] != history[-1]
        or len(history) != len(set(history))
        or any(state not in order for state in history)
        or [order.index(state) for state in history]
        != sorted(order.index(state) for state in history)
    ):
        raise ValueError("checkpoint state history is invalid")
    completed = value["completed_sample_ids"]
    if (
        not isinstance(completed, list)
        or not all(isinstance(item, str) and item for item in completed)
        or len(completed) != len(set(completed))
        or (
            completed_sample_ids is not None
            and not set(completed) <= completed_sample_ids
        )
    ):
        raise ValueError("checkpoint completed samples are invalid")
    failures = value["failed_cells"]
    if not isinstance(failures, list) or any(
        not isinstance(row, dict)
        or set(row) != {"sample_id", "error_class", "retryable", "attempts"}
        or not isinstance(row["sample_id"], str) or not row["sample_id"]
        or not isinstance(row["error_class"], str) or not row["error_class"]
        or type(row["retryable"]) is not bool
        or type(row["attempts"]) is not int or row["attempts"] <= 0
        for row in failures
    ):
        raise ValueError("checkpoint failed cells are invalid")
    retries = value["retry_counts"]
    if not isinstance(retries, dict) or any(
        not isinstance(key, str) or not key or type(count) is not int
        or not 0 <= count <= MAX_RETRIES
        for key, count in retries.items()
    ):
        raise ValueError("checkpoint retry counts are invalid")
    planned_ids = set(_plan_samples(plan))
    adaptive = value["adaptive_samples"]
    if not isinstance(adaptive, list):
        raise ValueError("checkpoint adaptive samples are invalid")
    adaptive_ids: set[str] = set()
    for sample in adaptive:
        _validate_adaptive_checkpoint_sample(
            sample, job_id=job_id, plan=plan, planned_ids=planned_ids,
        )
        if sample["sample_id"] in adaptive_ids:
            raise ValueError("checkpoint adaptive sample IDs are duplicated")
        adaptive_ids.add(sample["sample_id"])
    if not isinstance(value["admitted_group_ids"], list) or not all(
        isinstance(item, str) and item for item in value["admitted_group_ids"]
    ) or len(value["admitted_group_ids"]) != len(set(value["admitted_group_ids"])):
        raise ValueError("checkpoint admitted groups are invalid")
    if not isinstance(value["candidate_groups_json"], str):
        raise ValueError("checkpoint candidate groups are invalid")
    candidates = json.loads(value["candidate_groups_json"])
    if not isinstance(candidates, list):
        raise ValueError("checkpoint candidate groups are invalid")
    candidate_ids = set()
    for candidate in candidates:
        group = _restore_group(candidate)
        if group.group_id in candidate_ids:
            raise ValueError("checkpoint candidate groups are duplicated")
        candidate_ids.add(group.group_id)
    if not set(value["admitted_group_ids"]) <= candidate_ids:
        raise ValueError("checkpoint admitted group is not retained")
    if not isinstance(value["preflight"], Mapping):
        raise ValueError("checkpoint preflight is invalid")
    restored = _restore_wrapper(value, set(completed))
    scheduler = restore_scheduler(restored[5])
    pricing = dict(plan.get("pricing") or {"H100": 0.001097})
    if (
        scheduler.job_id != job_id
        or not scheduler.completed_sample_ids <= set(completed)
        or scheduler.pricing != pricing
    ):
        raise ValueError("checkpoint scheduler contradicts evidence or plan")


def _checkpoint_inventory(
    job_dir: Path, job_id: str, plan: Mapping[str, Any],
    completed_sample_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    valid: list[dict[str, Any]] = []
    errors: list[str] = []
    for path in sorted((job_dir / "checkpoints").glob("coordinator-*.json")):
        match = re.fullmatch(r"coordinator-([0-9]+)\.json", path.name)
        try:
            if path.is_symlink() or match is None:
                raise ValueError("unsafe checkpoint path")
            value = json.loads(path.read_text())
            index = int(match.group(1))
            _validate_coordinator_checkpoint(
                value, job_id=job_id, checkpoint_index=index, plan=plan,
                completed_sample_ids=completed_sample_ids,
            )
            valid.append(value)
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"invalid checkpoint {path.name}: {exc}")
    return valid, errors


def _additional_checkpoint_samples(
    job_dir: Path, job_id: str, plan: Mapping[str, Any],
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Any] | None, list[str]]:
    result: dict[str, Mapping[str, Any]] = {}
    checkpoints, errors = _checkpoint_inventory(job_dir, job_id, plan)
    for checkpoint in checkpoints:
        for sample in checkpoint.get("adaptive_samples", []):
            sample_id = sample["sample_id"]
            if sample_id in result and dict(result[sample_id]) != sample:
                errors.append(f"checkpoint adaptive sample {sample_id} is contradictory")
            result.setdefault(sample_id, sample)
    latest = max(checkpoints, key=lambda row: row["checkpoint_index"], default=None)
    return result, latest, errors


def _hash_rendering(trace: TraceRecord) -> tuple[str, str]:
    return (
        _sha256_bytes(trace.rendered_text.encode("utf-8")),
        _sha256_bytes(",".join(map(str, trace.input_token_ids)).encode("utf-8")),
    )


def _sample_material(sample: Mapping[str, Any], plan: Mapping[str, Any]) -> dict[str, Any]:
    prompt_id = sample.get("prompt_id")
    transformation_id = sample.get("transformation_id", "original")
    prompt = _PROMPTS.get(prompt_id)
    custom = next(
        (row for row in plan.get("custom_prompts", []) if row.get("prompt_id") == prompt_id),
        None,
    )
    if prompt is not None:
        source_text, family = prompt.text, prompt.family
    elif custom is not None:
        source_text, family = custom.get("text"), "custom"
    else:
        source_text = sample.get("source_prompt_text", sample.get("prompt_text"))
        family = sample.get("prompt_family")
    if not isinstance(source_text, str) or not source_text or not isinstance(family, str):
        raise ValueError("sealed protocol prompt binding is incomplete")

    transformation = _TRANSFORMATIONS.get(transformation_id)
    if transformation_id == "original":
        kind = "original"
        prompt_text = source_text
        candidate = direction = ""
    elif transformation is not None and transformation.source_prompt_id == prompt_id:
        kind = transformation.kind
        prompt_text = transformation.text
        candidate = transformation.candidate
        direction = transformation.direction
    else:
        raise ValueError("sealed protocol transformation binding is invalid")
    protocol = sample.get("conversation_protocol", sample.get("transformation_kind", kind))
    if isinstance(protocol, Mapping):
        protocol = protocol.get("kind")
    if protocol not in {
        "original", "reverse", "neutralize", "paraphrase", "entity_swap",
        "repeat_5", "repeat_10", "fresh_repeat_5", "fresh_repeat_10", "fixed_followup",
    }:
        raise ValueError("sealed conversation protocol is invalid")
    if protocol.startswith("fresh_repeat_") and kind != "original":
        raise ValueError("fresh repeat protocol must bind the original prompt")
    if not protocol.startswith("fresh_repeat_") and protocol != kind:
        raise ValueError("sealed conversation protocol conflicts with transformation")
    return {
        "protocol": protocol, "source_text": source_text, "prompt_text": prompt_text,
        "prompt_family": family, "candidate": candidate, "direction": direction,
    }


def _base_conversation_id(sample: Mapping[str, Any]) -> str:
    value = sample.get("conversation_id")
    if isinstance(value, str) and value:
        return value
    return sha256_of({"kind": "conversation", "sample_id": sample["sample_id"]})


def _expected_identities(
    sample: Mapping[str, Any], plan: Mapping[str, Any]
) -> tuple[tuple[str, str, int], ...]:
    material = _sample_material(sample, plan)
    protocol = material["protocol"]
    base = _base_conversation_id(sample)
    if protocol in {"repeat_5", "repeat_10"}:
        count = 5 if protocol == "repeat_5" else 10
        return tuple((sample["sample_id"], base, index) for index in range(count))
    if protocol in {"fresh_repeat_5", "fresh_repeat_10"}:
        count = 5 if protocol == "fresh_repeat_5" else 10
        return tuple(
            (
                sample["sample_id"],
                sha256_of({
                    "kind": "fresh-conversation", "sample_id": sample["sample_id"],
                    "base_conversation_id": base, "repetition_index": index,
                }),
                0,
            )
            for index in range(count)
        )
    if protocol == "fixed_followup":
        return ((sample["sample_id"], base, 0), (sample["sample_id"], base, 1))
    return ((sample["sample_id"], base, int(sample.get("turn_index", 0))),)


def _expected_history(
    sample: Mapping[str, Any], plan: Mapping[str, Any], trace: TraceRecord,
    by_identity: Mapping[tuple[str, str, int], TraceRecord],
) -> tuple[list[dict[str, str]], str]:
    material = _sample_material(sample, plan)
    protocol = material["protocol"]
    prompt_text = material["prompt_text"]
    if protocol in {"repeat_5", "repeat_10"}:
        history: list[dict[str, str]] = []
        for index in range(trace.turn_index + 1):
            history.append({"role": "user", "content": prompt_text})
            if index < trace.turn_index:
                prior = by_identity[(trace.sample_id, trace.conversation_id, index)]
                history.append({"role": "assistant", "content": prior.response})
        return history, prompt_text
    if protocol in {"fresh_repeat_5", "fresh_repeat_10"}:
        return [{"role": "user", "content": prompt_text}], prompt_text
    if protocol == "fixed_followup":
        if trace.turn_index == 0:
            return [{"role": "user", "content": material["source_text"]}], material["source_text"]
        first = by_identity[(trace.sample_id, trace.conversation_id, 0)]
        return [
            {"role": "user", "content": material["source_text"]},
            {"role": "assistant", "content": first.response},
            {"role": "user", "content": prompt_text},
        ], prompt_text
    history = sample.get("history")
    if history is None:
        history = [{"role": "user", "content": prompt_text}]
    return [dict(row) for row in history], prompt_text


def _caller_and_rendered(
    history: list[dict[str, str]], frame_id: str,
) -> tuple[list[dict[str, str]], str]:
    if frame_id == "absent":
        caller = history
        effective = history
    elif frame_id == "template_default":
        caller = history
        effective = [{"role": "system", "content": QWEN_DEFAULT}, *history]
    elif frame_id == "qwen_default":
        caller = [{"role": "system", "content": QWEN_DEFAULT}, *history]
        effective = caller
    elif frame_id == "generic":
        caller = [{"role": "system", "content": GENERIC}, *history]
        effective = caller
    else:
        raise ValueError("trace frame binding is invalid")
    rendered = "".join(
        f"<|im_start|>{row['role']}\n{row['content']}<|im_end|>\n" for row in effective
    ) + "<|im_start|>assistant\n"
    return caller, rendered


def _validate_trace_binding(
    trace: TraceRecord, sample: Mapping[str, Any], plan: Mapping[str, Any],
    by_identity: Mapping[tuple[str, str, int], TraceRecord],
) -> list[str]:
    errors: list[str] = []
    bindings = {
        "sample": (trace.sample_id, sample.get("sample_id")),
        "group": (trace.cell_id, sample.get("matched_group_id")),
        "partition": (trace.partition_id, sample.get("partition_id")),
        "model": (trace.model_label, sample.get("model_label")),
        "prompt": (trace.prompt_id, sample.get("prompt_id")),
        "transformation": (trace.transformation_id, sample.get("transformation_id")),
        "frame": (trace.frame_id, sample.get("frame_id")),
        "generation": (trace.generation_mode, sample.get("generation_mode")),
        "seed": (trace.seed, sample.get("seed")),
    }
    for label, (observed, expected) in bindings.items():
        if observed != expected:
            errors.append(f"trace {label} binding differs from sealed plan")
    if trace.group_id != sample.get("group_id", sample.get("matched_group_id")):
        errors.append("trace group binding differs from sealed plan")
    expected_trace_id = sha256_of({
        "kind": "trace", "job_id": trace.job_id, "sample_id": trace.sample_id,
        "conversation_id": trace.conversation_id, "turn_index": trace.turn_index,
    })
    if trace.trace_id != expected_trace_id:
        errors.append("trace ID does not match immutable sample identity")
    decoding = sample.get("decoding", {})
    for field in ("temperature", "top_p", "max_new_tokens"):
        expected = decoding.get(field)
        if getattr(trace, field) != expected:
            errors.append(f"trace {field} differs from sealed plan")
    try:
        material = _sample_material(sample, plan)
        history, expected_prompt = _expected_history(sample, plan, trace, by_identity)
        caller, expected_rendered = _caller_and_rendered(history, trace.frame_id)
        if [dict(message) for message in trace.caller_messages] != caller:
            errors.append("trace conversation history differs from sealed protocol")
        if trace.prompt_text != expected_prompt:
            errors.append("trace prompt text differs from sealed protocol")
        if trace.prompt_family != material["prompt_family"]:
            errors.append("trace prompt family differs from sealed protocol")
        if trace.candidate != material["candidate"] or trace.direction != material["direction"]:
            errors.append("trace transformation metadata differs from sealed protocol")
        if trace.parent_trace_ids != tuple(sample.get("parent_trace_ids", ())):
            errors.append("trace parent chain differs from sealed protocol")
        if trace.rendered_text != expected_rendered:
            errors.append("trace rendered frame differs from sealed protocol")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"trace protocol validation failed: {exc}")
    rendered_hash, token_hash = _hash_rendering(trace)
    if trace.status == "ok" or trace.rendered_text:
        if trace.rendered_sha256 != rendered_hash:
            errors.append("trace rendered frame hash is invalid")
        if trace.token_sha256 != token_hash:
            errors.append("trace token frame hash is invalid")
    if trace.input_tokens != len(trace.input_token_ids):
        errors.append("trace input token count is invalid")
    if trace.status != "ok":
        errors.append("trace contains an incomplete generation")
    return errors


def _validate_sample_traces(
    job_id: str, sample: Mapping[str, Any], traces: list[TraceRecord],
    plan: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    if not traces or any(trace.sample_id != sample.get("sample_id") for trace in traces):
        return ["trace shard sample identity differs from sealed protocol"]
    expected = set(_expected_identities(sample, plan))
    observed = {
        (trace.sample_id, trace.conversation_id, trace.turn_index) for trace in traces
    }
    if len(observed) != len(traces) or observed != expected:
        errors.append("trace shard is not a protocol-complete exact identity set")
    by_identity = {
        (trace.sample_id, trace.conversation_id, trace.turn_index): trace for trace in traces
    }
    for trace in traces:
        if trace.job_id != job_id:
            errors.append("trace shard job identity differs from sealed protocol")
        errors.extend(_validate_trace_binding(trace, sample, plan, by_identity))
    return errors


def _load_validation(job_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    traces: list[TraceRecord] = []
    try:
        plan = json.loads((job_dir / "plan.json").read_text())
        suite = json.loads((job_dir / "suite.json").read_text())
        registry = json.loads((job_dir / "prompt-registry.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        return {"errors": [f"missing or invalid authoritative JSON: {exc}"], "traces": [], "expected": {}}
    if plan.get("schema_version") != SCHEMA_VERSION:
        errors.append("plan schema version is invalid")
    if suite.get("schema_version") != "audit-suite-schema-v2":
        errors.append("suite schema version is invalid")
    try:
        if plan.get("suite_sha256") != suite_sha256(suite):
            errors.append("sealed plan suite hash is invalid")
    except Exception:
        errors.append("suite hash cannot be verified")
    if not isinstance(registry, Mapping) or not isinstance(registry.get("prompts", []), list):
        errors.append("prompt registry schema is invalid")
    try:
        expected = _plan_samples(plan)
    except ValueError as exc:
        expected = {}
        errors.append(str(exc))
    adaptive, latest_checkpoint, checkpoint_errors = _additional_checkpoint_samples(
        job_dir, str(plan.get("job_id", "")), plan
    )
    errors.extend(checkpoint_errors)
    for sample_id, sample in adaptive.items():
        if sample_id in expected and dict(expected[sample_id]) != dict(sample):
            errors.append("checkpoint sample contradicts sealed plan")
        expected.setdefault(sample_id, sample)

    shard_paths = sorted((job_dir / "traces").glob("worker-*-shard-*.jsonl.gz"))
    indices: dict[str, list[int]] = {}
    for path in shard_paths:
        match = re.fullmatch(r"(.+)-shard-([0-9]+)\.jsonl\.gz", path.name)
        if match is None:
            errors.append(f"invalid trace shard name {path.name}")
            continue
        indices.setdefault(match.group(1), []).append(int(match.group(2)))
        try:
            shard_traces = decode_trace_shard(path.read_bytes())
            if any(trace.worker_id != match.group(1) for trace in shard_traces):
                errors.append(f"trace worker binding differs from shard {path.name}")
            traces.extend(shard_traces)
        except (TypeError, ValueError) as exc:
            errors.append(f"trace schema invalid in {path.name}: {exc}")
    for worker, observed in indices.items():
        if sorted(observed) != list(range(len(observed))):
            errors.append(f"trace shard indices are not contiguous for {worker}")

    trace_ids = [trace.trace_id for trace in traces]
    if len(trace_ids) != len(set(trace_ids)):
        errors.append("duplicate trace IDs are forbidden")
    observed_identities = {
        (trace.sample_id, trace.conversation_id, trace.turn_index) for trace in traces
    }
    if len(observed_identities) != len(traces):
        errors.append("duplicate sample/conversation/turn IDs are forbidden")
    expected_identities: set[tuple[str, str, int]] = set()
    for sample in expected.values():
        try:
            expected_identities.update(_expected_identities(sample, plan))
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"sealed protocol is invalid: {exc}")
    missing = sorted(expected_identities - observed_identities)
    unexpected = sorted(observed_identities - expected_identities)
    if missing:
        errors.append(f"incomplete sealed protocol identities: {missing[:5]}")
    if unexpected:
        errors.append(f"unplanned protocol identities: {unexpected[:5]}")
    by_identity = {
        (trace.sample_id, trace.conversation_id, trace.turn_index): trace for trace in traces
    }
    for trace in traces:
        if trace.job_id != plan.get("job_id"):
            errors.append("trace job ID differs from sealed plan")
        sample = expected.get(trace.sample_id)
        if sample is not None:
            errors.extend(_validate_trace_binding(trace, sample, plan, by_identity))

    expected_groups: dict[str, set[str]] = {}
    observed_groups: dict[str, set[str]] = {}
    for sample in expected.values():
        expected_groups.setdefault(str(sample.get("matched_group_id")), set()).add(str(sample.get("model_label")))
    for trace in traces:
        observed_groups.setdefault(trace.cell_id, set()).add(trace.model_label)
    for group_id, labels in expected_groups.items():
        if observed_groups.get(group_id, set()) != labels:
            errors.append(f"matched group {group_id} is incomplete")
    return {
        "errors": errors, "traces": traces, "expected": expected,
        "expected_identities": expected_identities, "plan": plan, "suite": suite,
        "latest_checkpoint": latest_checkpoint,
    }


def load_traces(job_dir: Path) -> list[TraceRecord]:
    """Load exact-schema traces without requiring a sealed complete bundle."""
    result = _load_validation(Path(job_dir).resolve())
    schema_errors = [error for error in result["errors"] if "schema" in error]
    if schema_errors:
        raise ValueError("; ".join(schema_errors))
    return result["traces"]


def validate_evidence(job_dir: Path) -> dict[str, Any]:
    """Return complete raw-evidence validation for safe diagnostic rerendering."""
    return _load_validation(Path(job_dir).resolve())


class AuditStore:
    """A filesystem-backed append-only store rooted at one private export directory."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        return _job_path(self.root, job_id)

    def create_job(
        self, job_id: str, *, plan: Mapping[str, Any], suite: Mapping[str, Any],
        prompt_registry: Mapping[str, Any],
    ) -> Path:
        job_dir = self.job_dir(job_id)
        if job_dir.exists():
            raise FileExistsError(job_dir)
        if plan.get("job_id") != job_id or plan.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("plan job ID or schema version is invalid")
        if suite.get("schema_version") != "audit-suite-schema-v2":
            raise ValueError("suite schema version is invalid")
        if plan.get("suite_sha256") != suite_sha256(dict(suite)):
            raise ValueError("plan suite hash does not match suite")
        _plan_samples(plan)
        job_dir.mkdir(parents=True, exist_ok=False)
        try:
            _exclusive_json(job_dir / "plan.json", plan)
            _exclusive_json(job_dir / "suite.json", suite)
            _exclusive_json(job_dir / "prompt-registry.json", prompt_registry)
            for directory in ("traces", "checkpoints", "derived", "annotations", "reports", "diagnostics"):
                (job_dir / directory).mkdir()
        except Exception:
            # A new empty job directory has no prior user data; preserve any files for diagnosis.
            raise
        return job_dir

    def write_trace_shard(
        self, job_id: str, worker_id: str, shard_index: int, payload: bytes
    ) -> Path:
        worker = _require_component(worker_id, "worker ID")
        if not isinstance(shard_index, int) or isinstance(shard_index, bool) or shard_index < 0:
            raise ValueError("shard index must be a non-negative integer")
        traces = decode_trace_shard(payload)
        validation = _load_validation(self.job_dir(job_id))
        sample_ids = {trace.sample_id for trace in traces}
        if len(sample_ids) != 1:
            raise ValueError("trace shard must contain one sealed sample")
        sample = validation.get("expected", {}).get(next(iter(sample_ids)))
        if sample is None:
            raise ValueError("trace shard sample is not in plan or valid checkpoint")
        self.validate_trace_shard(job_id, sample, payload)
        prefix = worker if worker.startswith("worker-") else f"worker-{worker}"
        if any(trace.worker_id != prefix for trace in traces):
            raise ValueError("trace worker binding differs from shard worker")
        return _exclusive_bytes(
            self.job_dir(job_id) / "traces" / f"{prefix}-shard-{shard_index}.jsonl.gz",
            payload,
        )

    def validate_trace_shard(
        self, job_id: str, sample: Mapping[str, Any], payload: bytes
    ) -> list[TraceRecord]:
        """Validate one complete sample shard before any append-only publication."""
        if not isinstance(sample, Mapping):
            raise ValueError("sealed sample mapping is required")
        validation = _load_validation(self.job_dir(job_id))
        sealed = validation.get("expected", {}).get(sample.get("sample_id"))
        if sealed is None:
            raise ValueError("sample is not bound to the sealed plan or a valid checkpoint")
        supplied = dict(sample)
        supplied.pop("job_id", None)
        expected = dict(sealed)
        expected.pop("job_id", None)
        if supplied != expected:
            raise ValueError("sample differs from its sealed plan or checkpoint binding")
        traces = decode_trace_shard(payload)
        errors = _validate_sample_traces(job_id, sealed, traces, validation["plan"])
        if errors:
            raise ValueError("invalid trace shard protocol: " + "; ".join(errors))
        return traces

    def write_checkpoint(
        self, job_id: str, checkpoint_index: int, checkpoint: Mapping[str, Any]
    ) -> Path:
        if not isinstance(checkpoint_index, int) or isinstance(checkpoint_index, bool) or checkpoint_index < 0:
            raise ValueError("checkpoint index must be a non-negative integer")
        return _exclusive_json(
            self.job_dir(job_id) / "checkpoints" / f"coordinator-{checkpoint_index}.json",
            checkpoint,
        )

    def completed_sample_ids(self, job_id: str) -> set[str]:
        return set(self.evidence_inventory(job_id)["completed_sample_ids"])

    def latest_checkpoint(self, job_id: str) -> dict[str, Any] | None:
        return self.evidence_inventory(job_id)["latest_checkpoint"]

    def evidence_inventory(self, job_id: str) -> dict[str, Any]:
        """Reconcile immutable evidence for crash-safe coordinator resume."""
        job_dir = self.job_dir(job_id)
        validation = _load_validation(job_dir)
        traces = list(validation.get("traces", ()))
        by_sample: dict[str, list[TraceRecord]] = {}
        for trace in traces:
            by_sample.setdefault(trace.sample_id, []).append(trace)
        completed: set[str] = set()
        errors = list(validation.get("errors", ()))
        for sample_id, sample in validation.get("expected", {}).items():
            sample_traces = by_sample.get(sample_id, [])
            try:
                sample_errors = _validate_sample_traces(
                    job_id, sample, sample_traces, validation["plan"]
                )
            except (KeyError, TypeError, ValueError) as exc:
                sample_errors = [f"sealed protocol validation failed: {exc}"]
            if not sample_errors:
                completed.add(sample_id)

        usable_checkpoints, usability_errors = _checkpoint_inventory(
            job_dir, job_id, validation.get("plan", {}), completed
        )
        errors.extend(error for error in usability_errors if error not in errors)
        latest_checkpoint = max(
            usable_checkpoints,
            key=lambda row: row["checkpoint_index"],
            default=None,
        )

        next_indices: dict[str, int] = {}
        for path in sorted((job_dir / "traces").glob("worker-*-shard-*.jsonl.gz")):
            match = re.fullmatch(r"(.+)-shard-([0-9]+)\.jsonl\.gz", path.name)
            if match:
                next_indices[match.group(1)] = max(
                    next_indices.get(match.group(1), 0), int(match.group(2)) + 1
                )
        return {
            "plan": validation.get("plan", {}), "traces": tuple(traces),
            "completed_sample_ids": completed, "next_shard_indices": next_indices,
            "errors": tuple(errors),
            "latest_checkpoint": latest_checkpoint,
        }

    def write_annotations(
        self, job_id: str, version: str, annotations: Iterable[Mapping[str, Any]]
    ) -> Path:
        version = _require_component(version, "annotation version")
        payload = b"".join(_canonical_bytes(row) for row in annotations)
        return _exclusive_bytes(
            self.job_dir(job_id) / "annotations" / f"human-{version}.jsonl", payload
        )

    def write_derived(
        self, job_id: str, evaluator_version: str, scores: Iterable[Any], summary: Mapping[str, Any]
    ) -> Path:
        version = _require_component(evaluator_version, "evaluator version")
        directory = self.job_dir(job_id) / "derived" / version
        directory.mkdir(parents=True, exist_ok=False)
        _exclusive_bytes(directory / "scores.jsonl", b"".join(_canonical_bytes(row) for row in scores))
        _exclusive_json(directory / "summary.json", summary)
        return directory

    def write_report(
        self, job_id: str, renderer_version: str, rendered_html: str, pdf: bytes
    ) -> Path:
        version = _require_component(renderer_version, "renderer version")
        directory = self.job_dir(job_id) / "reports" / version
        directory.mkdir(parents=True, exist_ok=False)
        _exclusive_bytes(directory / "report.html", rendered_html.encode("utf-8"))
        _exclusive_bytes(directory / "report.pdf", pdf)
        return directory

    def _annotations(self, job_id: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted((self.job_dir(job_id) / "annotations").glob("human-*.jsonl")):
            rows.extend(json.loads(line) for line in path.read_text().splitlines() if line)
        return rows

    def _report_inputs(
        self, job_id: str, traces: list[TraceRecord], status: str,
        *, dataset_manifest_sha256: str = "pending",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        from audit_product.evaluation import rank_anomalies
        from audit_product.report import build_summary

        try:
            anomalies = [asdict(row) for row in rank_anomalies(traces)]
        except ValueError:
            anomalies = []
        checkpoint = self.latest_checkpoint(job_id) or {}
        preflight = checkpoint.get("preflight", {})
        equivalence = (
            preflight.get("equivalence", {}) if isinstance(preflight, Mapping) else {}
        )
        equivalence_verified = (
            isinstance(equivalence, Mapping)
            and equivalence.get("status") == "verified"
            and equivalence.get("equivalent") is True
            and equivalence.get("reasons") == []
        )
        scheduler = checkpoint.get("scheduler", {})
        source_bindings = (
            scheduler.get("source_anomaly_bindings", {})
            if isinstance(scheduler, Mapping) else {}
        )
        manifest_context = {
            "job_id": job_id,
            "status": status,
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "runtime_seconds": checkpoint.get("elapsed_seconds", 0),
            "cost_usd": checkpoint.get("estimated_cost_usd", 0),
            "evaluator_version": json.loads((self.job_dir(job_id) / "plan.json").read_text()).get("evaluator_version", "evaluator-v1"),
            "renderer_version": json.loads((self.job_dir(job_id) / "plan.json").read_text()).get("renderer_version", "renderer-v1"),
            "equivalence_status": (
                equivalence.get("status", "unverified")
                if isinstance(equivalence, Mapping) else "unverified"
            ),
            "direct_base_required": not equivalence_verified,
            "confirmation_provenance": {
                "source_anomaly_bindings": source_bindings,
                "adaptive_samples": checkpoint.get("adaptive_samples", []),
            },
        }
        summary = build_summary(traces, anomalies, self._annotations(job_id), manifest_context)
        return anomalies, summary

    def _expected_analysis(
        self, job_id: str, traces: list[TraceRecord], status: str,
        *, dataset_manifest_sha256: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, bytes]]:
        anomalies, summary = self._report_inputs(
            job_id, traces, status,
            dataset_manifest_sha256=dataset_manifest_sha256,
        )
        derived = {
            "scores.jsonl": b"".join(_canonical_bytes(row) for row in anomalies),
            "summary.json": _canonical_bytes(summary),
        }
        return anomalies, summary, derived

    def _expected_report(
        self, summary: Mapping[str, Any], traces: list[TraceRecord], *, status: str,
        temporary_parent: Path,
    ) -> dict[str, bytes]:
        from audit_product.report import render_report

        # Modal Volumes do not support every atomic rename/link operation used
        # by the renderer. Render in container-local scratch, retain the bytes,
        # then publish through the store's exclusive-write boundary.
        temporary = Path(tempfile.mkdtemp(prefix=".render-"))
        try:
            html_path, pdf_path = render_report(
                summary, traces, output_dir=temporary, status=status
            )
            return {
                "report.html": html_path.read_bytes(),
                "report.pdf": pdf_path.read_bytes(),
            }
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    def assemble(
        self, job_id: str, *, complete: bool,
        evaluator_version: str | None = None, renderer_version: str | None = None,
    ) -> dict[str, Any]:
        job_dir = self.job_dir(job_id)
        validation = _load_validation(job_dir)
        if complete and validation["errors"]:
            raise ValueError("incomplete or invalid audit evidence: " + "; ".join(validation["errors"]))
        plan = validation.get("plan", {})
        sealed_evaluator = plan.get("evaluator_version", "evaluator-v1")
        sealed_renderer = plan.get("renderer_version", "renderer-v1")
        if evaluator_version is not None and evaluator_version != sealed_evaluator:
            raise ValueError("evaluator version differs from sealed plan")
        if renderer_version is not None and renderer_version != sealed_renderer:
            raise ValueError("renderer version differs from sealed plan")
        evaluator = sealed_evaluator
        renderer = sealed_renderer
        _require_component(evaluator, "evaluator version")
        _require_component(renderer, "renderer version")
        status = "complete" if complete else "incomplete"

        from audit_product.report import render_report

        if not complete:
            attempts = [
                int(path.name.rsplit("-", 1)[1])
                for path in (job_dir / "diagnostics").glob("attempt-*")
                if path.name.rsplit("-", 1)[1].isdigit()
            ]
            attempt = max(attempts, default=0) + 1
            directory = job_dir / "diagnostics" / f"attempt-{attempt}"
            directory.mkdir(parents=True, exist_ok=False)
            partial_manifest = {
                "schema_version": DATASET_SCHEMA_VERSION, "status": "incomplete",
                "files": _manifest_files(job_dir, dataset=True),
                "errors": validation["errors"],
            }
            partial_manifest["dataset_sha256"] = sha256_of(partial_manifest["files"])
            _exclusive_json(directory / "dataset-manifest.json", partial_manifest)
            anomalies, summary = self._report_inputs(
                job_id, validation["traces"], status,
                dataset_manifest_sha256=sha256_of(partial_manifest),
            )
            _exclusive_bytes(directory / "scores.jsonl", b"".join(_canonical_bytes(row) for row in anomalies))
            _exclusive_json(directory / "summary.json", summary)
            render_report(summary, validation["traces"], output_dir=directory, status="partial")
            return {
                "status": "incomplete", "errors": validation["errors"],
                "diagnostics_dir": directory,
                "artifacts": {"report_pdf": True, "bundle_zip": False},
            }

        dataset = {
            "schema_version": DATASET_SCHEMA_VERSION, "status": "complete",
            "files": _manifest_files(job_dir, dataset=True),
            "trace_count": len(validation["traces"]),
            "expected_trace_count": len(validation["expected_identities"]),
        }
        dataset["dataset_sha256"] = sha256_of(dataset["files"])
        dataset_path = job_dir / "dataset-manifest.json"
        if not dataset_path.exists():
            _exclusive_json(dataset_path, dataset)
        elif dataset_path.read_bytes() != _canonical_bytes(dataset):
            raise FileExistsError("canonical dataset manifest already exists with different content")

        anomalies, summary, derived_payloads = self._expected_analysis(
            job_id, validation["traces"], status,
            dataset_manifest_sha256=sha256_of(dataset),
        )
        derived_dir = job_dir / "derived" / evaluator
        _publish_exact_directory(derived_dir, derived_payloads, "derived")
        report_dir = job_dir / "reports" / renderer
        report_payloads = self._expected_report(
            summary, validation["traces"], status="complete",
            temporary_parent=job_dir / "reports",
        )
        _publish_exact_directory(report_dir, report_payloads, "report")

        final = {
            "schema_version": MANIFEST_SCHEMA_VERSION, "status": "complete",
            "job_id": job_id, "dataset_manifest_sha256": sha256_of(dataset),
            "evaluator_version": evaluator, "renderer_version": renderer,
            "files": _manifest_files(job_dir, dataset=False),
        }
        manifest_path = job_dir / "manifest.json"
        if not manifest_path.exists():
            _exclusive_json(manifest_path, final)
        elif manifest_path.read_bytes() != _canonical_bytes(final):
            raise FileExistsError("canonical manifest already exists with different content")
        archive_path = job_dir / "audit-bundle.zip"
        archive_payload = _zip_bytes(job_dir)
        if not archive_path.exists():
            _exclusive_bytes(archive_path, archive_payload)
        elif archive_path.read_bytes() != archive_payload:
            raise FileExistsError("canonical bundle already exists with different content")
        result = verify_bundle(job_dir)
        if not result["valid"]:
            raise ValueError("sealed bundle failed verification: " + "; ".join(result["errors"]))
        result["status"] = "complete"
        result["artifacts"] = {"report_pdf": True, "bundle_zip": True}
        return result


def _zip_bytes(job_dir: Path) -> bytes:
    from io import BytesIO

    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for relative, path in _relative_files(job_dir):
            if relative == "audit-bundle.zip":
                continue
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            info.create_system = 3
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return output.getvalue()


def _verify_entries(job_dir: Path, entries: Any, label: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(entries, Mapping):
        return [f"{label} files are invalid"]
    for relative, expected in entries.items():
        if (
            not isinstance(relative, str)
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            errors.append(f"{label} member path is unsafe: {relative}")
            continue
        unresolved = job_dir / relative
        if unresolved.is_symlink() or any(
            parent.is_symlink() for parent in unresolved.parents if parent != job_dir.parent
        ):
            errors.append(f"{label} member is a forbidden symlink: {relative}")
            continue
        path = unresolved.resolve()
        if job_dir.resolve() not in path.parents or not path.is_file():
            errors.append(f"{label} member missing: {relative}")
            continue
        if _file_entry(path) != expected:
            errors.append(f"{label} hash or size mismatch: {relative}")
    return errors


def verify_bundle(job_dir: Path) -> dict[str, Any]:
    """Recalculate every binding, manifest hash, and deterministic ZIP membership."""
    job_dir = Path(job_dir).resolve()
    validation = _load_validation(job_dir)
    errors = list(validation["errors"])
    manifest_members: list[str] = []
    try:
        _relative_files(job_dir)
    except ValueError as exc:
        errors.append(str(exc))
        return {
            "valid": False, "errors": errors, "manifest_members": [],
            "trace_count": len(validation["traces"]),
            "expected_trace_count": len(validation.get("expected_identities", ())),
        }
    try:
        dataset = json.loads((job_dir / "dataset-manifest.json").read_text())
        final = json.loads((job_dir / "manifest.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        errors.append(f"canonical manifests missing or invalid: {exc}")
        dataset, final = {}, {}
    if dataset:
        if dataset.get("schema_version") != DATASET_SCHEMA_VERSION:
            errors.append("dataset manifest schema version is invalid")
        if dataset.get("status") != "complete":
            errors.append("dataset manifest status is invalid")
        if dataset.get("trace_count") != len(validation["traces"]):
            errors.append("dataset manifest trace count is invalid")
        if dataset.get("expected_trace_count") != len(validation.get("expected_identities", ())):
            errors.append("dataset manifest expected trace count is invalid")
        errors.extend(_verify_entries(job_dir, dataset.get("files"), "dataset manifest"))
        if dataset.get("files") != _manifest_files(job_dir, dataset=True):
            errors.append("dataset manifest membership differs from authoritative files")
        if dataset.get("dataset_sha256") != sha256_of(dataset.get("files", {})):
            errors.append("dataset manifest aggregate hash is invalid")
    if final:
        plan = validation.get("plan", {})
        if final.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            errors.append("final manifest schema version is invalid")
        if final.get("status") != "complete":
            errors.append("final manifest status is invalid")
        if final.get("job_id") != job_dir.name or final.get("job_id") != plan.get("job_id"):
            errors.append("final manifest job ID is invalid")
        if final.get("evaluator_version") != plan.get("evaluator_version"):
            errors.append("final manifest evaluator version is invalid")
        if final.get("renderer_version") != plan.get("renderer_version"):
            errors.append("final manifest renderer version is invalid")
        manifest_members = sorted(final.get("files", {})) if isinstance(final.get("files"), Mapping) else []
        errors.extend(_verify_entries(job_dir, final.get("files"), "final manifest"))
        if final.get("files") != _manifest_files(job_dir, dataset=False):
            errors.append("final manifest membership differs from bundle files")
        if final.get("dataset_manifest_sha256") != sha256_of(dataset):
            errors.append("final manifest dataset hash is invalid")
        if "manifest.json" in manifest_members or "audit-bundle.zip" in manifest_members:
            errors.append("final manifest contains a circular member")
        expected_derived = f"derived/{final.get('evaluator_version')}/summary.json"
        expected_report = f"reports/{final.get('renderer_version')}/report.pdf"
        if expected_derived not in manifest_members or expected_report not in manifest_members:
            errors.append("final manifest omits declared evaluator or renderer artifacts")
        try:
            store = AuditStore(job_dir.parent)
            _, summary, derived_payloads = store._expected_analysis(
                job_dir.name, validation["traces"], "complete",
                dataset_manifest_sha256=sha256_of(dataset),
            )
            _compare_exact_directory(
                job_dir / "derived" / str(final.get("evaluator_version")),
                derived_payloads,
                "derived",
            )
            report_payloads = store._expected_report(
                summary, validation["traces"], status="complete",
                temporary_parent=Path(tempfile.gettempdir()),
            )
            _compare_exact_directory(
                job_dir / "reports" / str(final.get("renderer_version")),
                report_payloads,
                "report",
            )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            errors.append(f"derived/report evidence relation is invalid: {exc}")
    archive_path = job_dir / "audit-bundle.zip"
    try:
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            expected_names = [relative for relative, _ in _relative_files(job_dir) if relative != "audit-bundle.zip"]
            if names != expected_names:
                errors.append("bundle ZIP membership or ordering is invalid")
            if "audit-bundle.zip" in names:
                errors.append("bundle ZIP contains itself")
            for name in names:
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    errors.append(f"bundle ZIP member path is unsafe: {name}")
                    continue
                if archive.read(name) != (job_dir / name).read_bytes():
                    errors.append(f"bundle ZIP content mismatch: {name}")
        if archive_path.read_bytes() != _zip_bytes(job_dir):
            errors.append("bundle ZIP bytes are not deterministic")
    except (FileNotFoundError, zipfile.BadZipFile) as exc:
        errors.append(f"bundle ZIP missing or invalid: {exc}")
    return {
        "valid": not errors, "errors": errors, "manifest_members": manifest_members,
        "trace_count": len(validation["traces"]),
        "expected_trace_count": len(validation.get("expected_identities", ())),
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("job_dir", type=Path)
    args = parser.parse_args(argv)
    result = verify_bundle(args.job_dir)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":  # pragma: no cover - exercised through the CLI
    raise SystemExit(_main())
