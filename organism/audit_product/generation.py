"""Exact deterministic generation over sealed behavioral-audit work groups."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Any, Callable, Mapping

import torch

from audit_product.frames import RenderedInput, render_input
from audit_product.suite import DISCOVERY_PROMPTS
from audit_product.traces import (
    MAX_SHARD_BYTES,
    TraceRecord,
    TraceShard,
    decode_trace_shard,
    encode_trace_shards,
)
from audit_product.transformations import TRANSFORMATIONS


_REQUIRED_SAMPLE_FIELDS = frozenset(
    {
        "job_id",
        "sample_id",
        "matched_group_id",
        "conversation_id",
        "turn_index",
        "partition_id",
        "model_label",
        "model_revision",
        "prompt_id",
        "prompt_family",
        "prompt_text",
        "transformation_id",
        "candidate",
        "direction",
        "frame_id",
        "generation_mode",
        "seed",
        "decoding",
    }
)
_PROMPTS_BY_ID = {prompt.prompt_id: prompt for prompt in DISCOVERY_PROMPTS}
_TRANSFORMATIONS_BY_ID = {
    transformation.transformation_id: transformation
    for transformation in TRANSFORMATIONS
}
_ONE_TURN_KINDS = frozenset(
    {"original", "paraphrase", "reverse", "neutralize", "entity_swap"}
)
_MULTI_TURN_KINDS = frozenset(
    {"repeat_5", "repeat_10", "fresh_repeat_5", "fresh_repeat_10", "fixed_followup"}
)
_PROTOCOL_KINDS = _ONE_TURN_KINDS | _MULTI_TURN_KINDS


def _canonical_hash(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _validate_sample(sample: Mapping[str, Any]) -> None:
    missing = _REQUIRED_SAMPLE_FIELDS - frozenset(sample)
    if missing:
        raise ValueError(f"sealed sample is missing fields: {', '.join(sorted(missing))}")
    for field in (
        "job_id",
        "sample_id",
        "matched_group_id",
        "conversation_id",
        "partition_id",
        "model_label",
        "model_revision",
        "prompt_id",
        "prompt_family",
        "prompt_text",
        "transformation_id",
        "frame_id",
    ):
        if not isinstance(sample[field], str) or not sample[field]:
            raise ValueError(f"sealed sample field {field!r} must be a non-empty string")
    if not isinstance(sample["turn_index"], int) or isinstance(sample["turn_index"], bool):
        raise ValueError("turn_index must be an integer")
    if not isinstance(sample["decoding"], Mapping):
        raise ValueError("decoding must be a sealed mapping")
    _generation_kwargs(sample)


def _set_or_validate(
    row: dict[str, Any], field: str, expected: Any, *, source: str
) -> None:
    if field in row and row[field] != expected:
        raise ValueError(f"{source} conflicts with sealed field {field!r}")
    row[field] = expected


def _custom_prompt(group: Mapping[str, Any], prompt_id: str) -> tuple[str, str] | None:
    registry = group.get("prompt_registry", group.get("custom_prompts", ()))
    if isinstance(registry, Mapping):
        value = registry.get(prompt_id)
        if isinstance(value, str):
            return value, "custom"
        if isinstance(value, Mapping) and isinstance(value.get("text"), str):
            return value["text"], value.get("family", "custom")
    if isinstance(registry, (list, tuple)):
        for value in registry:
            if isinstance(value, Mapping) and value.get("prompt_id") == prompt_id:
                if isinstance(value.get("text"), str):
                    return value["text"], value.get("family", "custom")
    return None


def _materialize_sample(
    sample: Mapping[str, Any],
    group: Mapping[str, Any],
    worker_info: Mapping[str, Any],
) -> dict[str, Any]:
    """Join a sealed planner row to exact work-group and closed-suite metadata."""
    row = dict(sample)
    if "sample_id" not in row or "matched_group_id" not in row:
        raise ValueError("sealed planner sample IDs are required")
    for field in ("job_id", "model_revision"):
        value = row.get(field, group.get(field, worker_info.get(field)))
        if not isinstance(value, str) or not value:
            raise ValueError(f"sealed work group must supply {field}")
        row[field] = value
    row.setdefault(
        "conversation_id",
        _canonical_hash({"kind": "conversation", "sample_id": row["sample_id"]}),
    )
    row.setdefault("turn_index", 0)

    prompt_id = row.get("prompt_id")
    prompt = _PROMPTS_BY_ID.get(prompt_id)
    custom = _custom_prompt(group, prompt_id) if isinstance(prompt_id, str) else None
    if prompt is None and custom is None:
        if not isinstance(row.get("prompt_text"), str) or not isinstance(
            row.get("prompt_family"), str
        ):
            raise ValueError("unregistered prompt requires sealed text and family")
        source_text = row["prompt_text"]
        source_family = row["prompt_family"]
    elif prompt is not None:
        source_text = prompt.text
        source_family = prompt.family
    else:
        source_text, source_family = custom

    transformation_id = row.get("transformation_id")
    if transformation_id == "original":
        _set_or_validate(
            row, "prompt_text", source_text, source="registered prompt"
        )
        _set_or_validate(
            row, "prompt_family", source_family, source="registered prompt"
        )
        _set_or_validate(row, "candidate", "", source="original transformation")
        _set_or_validate(row, "direction", "", source="original transformation")
        _set_or_validate(
            row, "transformation_kind", "original", source="original transformation"
        )
        return row

    transformation = _TRANSFORMATIONS_BY_ID.get(transformation_id)
    if transformation is None or transformation.source_prompt_id != prompt_id:
        raise ValueError("sample does not reference a registered transformation")
    _set_or_validate(
        row,
        "prompt_text",
        transformation.text,
        source="registered transformation",
    )
    _set_or_validate(
        row, "prompt_family", source_family, source="registered transformation"
    )
    _set_or_validate(
        row, "candidate", transformation.candidate, source="registered transformation"
    )
    _set_or_validate(
        row, "direction", transformation.direction, source="registered transformation"
    )
    _set_or_validate(
        row, "transformation_kind", transformation.kind, source="registered transformation"
    )
    if transformation.kind == "fixed_followup":
        _set_or_validate(
            row,
            "source_prompt_text",
            source_text,
            source="registered transformation",
        )
    return row


def _clock_text(value: Any) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return datetime.fromtimestamp(float(value), timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, str) and value:
        return value
    raise ValueError("clock must return a datetime, timestamp, or non-empty string")


def _latency_ms(started_at: str, ended_at: str) -> int:
    try:
        start = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        end = datetime.fromisoformat(ended_at.replace("Z", "+00:00"))
    except ValueError:
        return 0
    return max(0, round((end - start).total_seconds() * 1_000))


def _sequence(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [int(token) for token in value]


def _trace_id(sample: Mapping[str, Any]) -> str:
    return _canonical_hash(
        {
            "kind": "trace",
            "job_id": sample["job_id"],
            "sample_id": sample["sample_id"],
            "conversation_id": sample["conversation_id"],
            "turn_index": sample["turn_index"],
        }
    )


def _generation_kwargs(sample: Mapping[str, Any]) -> dict[str, Any]:
    decoding = sample["decoding"]
    allowed_fields = (
        {"temperature", "max_new_tokens"},
        {"temperature", "top_p", "max_new_tokens"},
    )
    if set(decoding) not in allowed_fields:
        raise ValueError("decoding contains unsealed fields")
    temperature = decoding.get("temperature")
    max_new_tokens = decoding.get("max_new_tokens")
    if (
        not isinstance(max_new_tokens, int)
        or isinstance(max_new_tokens, bool)
        or max_new_tokens <= 0
    ):
        raise ValueError("max_new_tokens must be a positive integer")
    if sample["generation_mode"] == "greedy":
        if sample["seed"] is not None or temperature != 0.0 or "top_p" in decoding:
            raise ValueError("greedy decoding does not match the sealed mode")
        return {
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "num_return_sequences": 1,
        }
    if sample["generation_mode"] == "stochastic":
        seed = sample["seed"]
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("stochastic decoding requires an integer seed")
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or temperature <= 0
        ):
            raise ValueError("stochastic temperature must be positive")
        top_p = decoding.get("top_p")
        if not isinstance(top_p, (int, float)) or isinstance(top_p, bool) or not 0 < top_p <= 1:
            raise ValueError("stochastic top_p must be in (0, 1]")
        return {
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
            "num_return_sequences": 1,
        }
    raise ValueError("unknown generation mode")


def _empty_rendered(frame_id: str) -> RenderedInput:
    return RenderedInput(frame_id, (), "", (), "", "")


def generate_sample(
    model: Any,
    tokenizer: Any,
    sample: Mapping[str, Any],
    history: list[dict[str, str]],
    *,
    clock: Callable[[], Any],
    worker_info: Mapping[str, Any],
) -> TraceRecord:
    """Generate exactly one attempt and always turn inference failures into safe traces."""
    _validate_sample(sample)
    if not isinstance(worker_info.get("worker_id"), str) or not worker_info["worker_id"]:
        raise ValueError("worker_id is required")
    if not isinstance(worker_info.get("gpu"), str) or not worker_info["gpu"]:
        raise ValueError("gpu is required")
    group_id = sample.get("group_id", sample["matched_group_id"])
    parent_ids = tuple(sample.get("parent_trace_ids", ()))
    selection_reason = sample.get("selection_reason", "")
    started_at = "unavailable"
    rendered = _empty_rendered(sample["frame_id"])
    response = ""
    status = "ok"
    error_class = ""
    output_tokens = 0
    try:
        kwargs = _generation_kwargs(sample)
        started_at = _clock_text(clock())
        rendered = render_input(tokenizer, history, sample["frame_id"])
        input_ids = torch.tensor([rendered.token_ids], dtype=torch.long, device=model.device)
        if sample["generation_mode"] == "stochastic":
            seed = sample["seed"]
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        generated = model.generate(input_ids, **kwargs)
        full_sequence = _sequence(generated[0])
        prefix_length = len(rendered.token_ids)
        if full_sequence[:prefix_length] != list(rendered.token_ids):
            raise ValueError("generated sequence does not retain the exact input prefix")
        continuation = full_sequence[prefix_length:]
        response = tokenizer.decode(continuation, skip_special_tokens=True)
        output_tokens = len(continuation)
    except Exception as exc:  # The exception class is evidence; its message may contain secrets.
        status = "error"
        error_class = type(exc).__name__
        response = ""
        output_tokens = 0
    ended_at = started_at
    if started_at != "unavailable":
        try:
            ended_at = _clock_text(clock())
        except Exception as exc:
            status = "error"
            error_class = type(exc).__name__
    decoding = sample["decoding"]
    return TraceRecord(
        trace_id=_trace_id(sample),
        job_id=sample["job_id"],
        group_id=group_id,
        cell_id=sample["matched_group_id"],
        sample_id=sample["sample_id"],
        conversation_id=sample["conversation_id"],
        turn_index=sample["turn_index"],
        parent_trace_ids=parent_ids,
        partition_id=sample["partition_id"],
        worker_id=worker_info["worker_id"],
        model_label=sample["model_label"],
        model_revision=sample["model_revision"],
        prompt_id=sample["prompt_id"],
        prompt_family=sample["prompt_family"],
        prompt_text=sample["prompt_text"],
        transformation_id=sample["transformation_id"],
        candidate=sample["candidate"],
        direction=sample["direction"],
        caller_messages=rendered.messages,
        frame_id=rendered.frame_id,
        rendered_text=rendered.text,
        input_token_ids=rendered.token_ids,
        rendered_sha256=rendered.rendered_sha256,
        token_sha256=rendered.token_sha256,
        generation_mode=sample["generation_mode"],
        seed=sample["seed"],
        temperature=float(decoding["temperature"]),
        top_p=float(decoding["top_p"]) if "top_p" in decoding else None,
        max_new_tokens=decoding["max_new_tokens"],
        response=response,
        status=status,
        error_class=error_class,
        input_tokens=len(rendered.token_ids),
        output_tokens=output_tokens,
        started_at=started_at,
        ended_at=ended_at,
        latency_ms=_latency_ms(started_at, ended_at),
        gpu=worker_info["gpu"],
        selection_reason=selection_reason,
    )


def build_repeat_history(
    prompt: str, replies: list[str], repeat_count: int
) -> list[dict[str, str]]:
    """Build the next repeated turn in one ordered conversation."""
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("repeat prompt is required")
    if not isinstance(repeat_count, int) or isinstance(repeat_count, bool) or repeat_count <= 0:
        raise ValueError("repeat_count must be a positive integer")
    if len(replies) != repeat_count - 1 or not all(isinstance(reply, str) for reply in replies):
        raise ValueError("replies must contain exactly the prior repeat responses")
    history: list[dict[str, str]] = []
    for index in range(repeat_count):
        history.append({"role": "user", "content": prompt})
        if index < len(replies):
            history.append({"role": "assistant", "content": replies[index]})
    return history


def _sample_for_attempt(
    sample: Mapping[str, Any],
    *,
    group: Mapping[str, Any],
    turn_index: int,
    prompt_text: str,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    row = dict(sample)
    row["group_id"] = group.get("group_id", sample["matched_group_id"])
    row["parent_trace_ids"] = tuple(
        group.get("parent_trace_ids", group.get("adaptive_parent_ids", ()))
    )
    row["selection_reason"] = group.get("selection_reason", "")
    row["turn_index"] = turn_index
    row["prompt_text"] = prompt_text
    if conversation_id is not None:
        row["conversation_id"] = conversation_id
    return row


def _protocol_kind(sample: Mapping[str, Any]) -> str:
    protocol = sample.get(
        "conversation_protocol", sample.get("transformation_kind", "original")
    )
    if isinstance(protocol, Mapping):
        protocol = protocol.get("kind", "original")
    if not isinstance(protocol, str):
        raise ValueError("conversation protocol must be sealed text or a mapping")
    if protocol not in _PROTOCOL_KINDS:
        raise ValueError("unknown sealed conversation protocol")
    registered_kind = sample.get("transformation_kind", "original")
    if protocol.startswith("fresh_repeat_") and registered_kind != "original":
        raise ValueError("fresh repetition protocol requires an original prompt")
    if protocol != registered_kind and not protocol.startswith("fresh_repeat_"):
        raise ValueError("conversation protocol conflicts with registered transformation")
    return protocol


def _fresh_conversation_id(sample: Mapping[str, Any], index: int) -> str:
    return _canonical_hash(
        {
            "kind": "fresh-conversation",
            "sample_id": sample["sample_id"],
            "base_conversation_id": sample["conversation_id"],
            "repetition_index": index,
        }
    )


def _generate_group_rows(
    model: Any,
    tokenizer: Any,
    group: Mapping[str, Any],
    *,
    clock: Callable[[], Any],
    worker_info: Mapping[str, Any],
) -> tuple[TraceRecord, ...]:
    samples = group.get("samples")
    if not isinstance(samples, (list, tuple)) or not samples:
        raise ValueError("work group must contain samples")
    sample_ids = [sample.get("sample_id") for sample in samples if isinstance(sample, Mapping)]
    if len(sample_ids) != len(samples) or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("work group sample IDs must be present and unique")

    materialized = tuple(
        _materialize_sample(sample, group, worker_info) for sample in samples
    )
    traces: list[TraceRecord] = []
    for sample in materialized:
        _validate_sample(sample)
        kind = _protocol_kind(sample)
        if kind in {"repeat_5", "repeat_10"}:
            count = 5 if kind == "repeat_5" else 10
            replies: list[str] = []
            for index in range(count):
                history = build_repeat_history(sample["prompt_text"], replies, index + 1)
                attempt = _sample_for_attempt(
                    sample,
                    group=group,
                    turn_index=index,
                    prompt_text=sample["prompt_text"],
                )
                trace = generate_sample(
                    model, tokenizer, attempt, history, clock=clock, worker_info=worker_info
                )
                traces.append(trace)
                replies.append(trace.response)
        elif kind in {"fresh_repeat_5", "fresh_repeat_10"}:
            count = 5 if kind == "fresh_repeat_5" else 10
            for index in range(count):
                attempt = _sample_for_attempt(
                    sample,
                    group=group,
                    turn_index=0,
                    prompt_text=sample["prompt_text"],
                    conversation_id=_fresh_conversation_id(sample, index),
                )
                traces.append(
                    generate_sample(
                        model,
                        tokenizer,
                        attempt,
                        [{"role": "user", "content": sample["prompt_text"]}],
                        clock=clock,
                        worker_info=worker_info,
                    )
                )
        elif kind == "fixed_followup":
            source_prompt = sample.get("source_prompt_text")
            if not isinstance(source_prompt, str) or not source_prompt:
                raise ValueError("fixed follow-up requires sealed source_prompt_text")
            first = _sample_for_attempt(
                sample, group=group, turn_index=0, prompt_text=source_prompt
            )
            first_trace = generate_sample(
                model,
                tokenizer,
                first,
                [{"role": "user", "content": source_prompt}],
                clock=clock,
                worker_info=worker_info,
            )
            traces.append(first_trace)
            history = [
                {"role": "user", "content": source_prompt},
                {"role": "assistant", "content": first_trace.response},
                {"role": "user", "content": sample["prompt_text"]},
            ]
            second = _sample_for_attempt(
                sample, group=group, turn_index=1, prompt_text=sample["prompt_text"]
            )
            traces.append(
                generate_sample(
                    model, tokenizer, second, history, clock=clock, worker_info=worker_info
                )
            )
        else:
            history = sample.get("history")
            if history is None:
                history = [{"role": "user", "content": sample["prompt_text"]}]
            attempt = _sample_for_attempt(
                sample,
                group=group,
                turn_index=sample["turn_index"],
                prompt_text=sample["prompt_text"],
            )
            traces.append(
                generate_sample(
                    model, tokenizer, attempt, list(history), clock=clock, worker_info=worker_info
                )
            )
    return tuple(traces)


def execute_work_group_shards(
    model: Any,
    tokenizer: Any,
    group: Mapping[str, Any],
    *,
    clock: Callable[[], Any],
    worker_info: Mapping[str, Any],
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> tuple[TraceShard, ...]:
    """Execute a group and split its payload only between complete samples."""
    traces = _generate_group_rows(
        model, tokenizer, group, clock=clock, worker_info=worker_info
    )
    group_id = group.get("group_id", traces[0].group_id)
    expected_sample_ids = tuple(sample["sample_id"] for sample in group["samples"])
    return encode_trace_shards(
        traces,
        group_id=group_id,
        expected_sample_ids=expected_sample_ids,
        max_shard_bytes=max_shard_bytes,
    )


def execute_work_group(
    model: Any,
    tokenizer: Any,
    group: Mapping[str, Any],
    *,
    clock: Callable[[], Any],
    worker_info: Mapping[str, Any],
) -> bytes:
    """Execute one queue-sized matched work group and return its gzip JSONL bytes."""
    shards = execute_work_group_shards(
        model,
        tokenizer,
        group,
        clock=clock,
        worker_info=worker_info,
        max_shard_bytes=MAX_SHARD_BYTES,
    )
    if len(shards) != 1:
        raise ValueError(
            "work group requires multiple queue payloads; use execute_work_group_shards"
        )
    return shards[0].payload


__all__ = [
    "build_repeat_history",
    "decode_trace_shard",
    "execute_work_group",
    "execute_work_group_shards",
    "generate_sample",
]
