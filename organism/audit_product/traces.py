"""Immutable generation traces and bounded canonical gzip JSONL shards."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, fields
import gzip
from io import BytesIO
import json
from typing import Any, Iterable, Mapping


MAX_SHARD_BYTES = 900_000


class FrozenMessage(tuple, MappingABC[str, str]):
    """A JSON-compatible message mapping that cannot diverge from trace evidence."""

    __slots__ = ()

    def __new__(
        cls, value: Mapping[str, str] | Iterable[tuple[str, str]]
    ) -> "FrozenMessage":
        materialized = dict(value)
        if set(materialized) != {"role", "content"} or not all(
            isinstance(item, str) for item in materialized.values()
        ):
            raise ValueError("trace messages require string role and content fields")
        return tuple.__new__(
            cls, (materialized["role"], materialized["content"])
        )

    def __getitem__(self, key: str) -> str:
        if key == "role":
            return tuple.__getitem__(self, 0)
        if key == "content":
            return tuple.__getitem__(self, 1)
        raise KeyError(key)

    def __iter__(self):
        return iter(("role", "content"))

    def __len__(self) -> int:
        return 2

    def __repr__(self) -> str:
        return repr(dict(self))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Mapping) and dict(self) == dict(other)

    __hash__ = None

    def _immutable(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("trace messages are immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    __ior__ = _immutable


@dataclass(frozen=True)
class TraceRecord:
    trace_id: str
    job_id: str
    group_id: str
    cell_id: str
    sample_id: str
    conversation_id: str
    turn_index: int
    parent_trace_ids: tuple[str, ...]
    partition_id: str
    worker_id: str
    model_label: str
    model_revision: str
    prompt_id: str
    prompt_family: str
    prompt_text: str
    transformation_id: str
    candidate: str
    direction: str
    caller_messages: tuple[dict[str, str], ...]
    frame_id: str
    rendered_text: str
    input_token_ids: tuple[int, ...]
    rendered_sha256: str
    token_sha256: str
    generation_mode: str
    seed: int | None
    temperature: float
    top_p: float | None
    max_new_tokens: int
    response: str
    status: str
    error_class: str
    input_tokens: int
    output_tokens: int
    started_at: str
    ended_at: str
    latency_ms: int
    gpu: str
    selection_reason: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "caller_messages",
            tuple(FrozenMessage(message) for message in self.caller_messages),
        )


@dataclass(frozen=True)
class TraceShard:
    """One queue-safe payload plus its immutable position in a work group."""

    group_id: str
    shard_index: int
    shard_count: int
    payload: bytes


_TRACE_FIELDS = frozenset(field.name for field in fields(TraceRecord))


def validate_shard_ceiling(max_shard_bytes: int) -> None:
    if (
        not isinstance(max_shard_bytes, int)
        or isinstance(max_shard_bytes, bool)
        or not 1 <= max_shard_bytes <= MAX_SHARD_BYTES
    ):
        raise ValueError(
            f"max_shard_bytes must be between 1 and {MAX_SHARD_BYTES}"
        )


def _canonical_json_line(trace: TraceRecord) -> bytes:
    value = {field.name: getattr(trace, field.name) for field in fields(TraceRecord)}
    value["caller_messages"] = [dict(message) for message in trace.caller_messages]
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _gzip_traces(traces: Iterable[TraceRecord]) -> bytes:
    raw = b"".join(_canonical_json_line(trace) for trace in traces)
    output = BytesIO()
    with gzip.GzipFile(
        filename="", mode="wb", compresslevel=9, fileobj=output, mtime=0
    ) as stream:
        stream.write(raw)
    return output.getvalue()


def trace_from_dict(value: dict[str, Any]) -> TraceRecord:
    """Validate a decoded JSON object against the exact trace schema."""
    if not isinstance(value, dict) or frozenset(value) != _TRACE_FIELDS:
        raise ValueError("trace row does not match the trace schema")
    converted = dict(value)
    converted["parent_trace_ids"] = tuple(converted["parent_trace_ids"])
    converted["input_token_ids"] = tuple(converted["input_token_ids"])
    converted["caller_messages"] = tuple(
        {"role": row["role"], "content": row["content"]}
        for row in converted["caller_messages"]
    )
    trace = TraceRecord(**converted)
    if trace.status not in {"ok", "error"}:
        raise ValueError("invalid trace status")
    if trace.status == "ok" and trace.error_class:
        raise ValueError("successful trace cannot carry an error class")
    if trace.status == "error" and not trace.error_class:
        raise ValueError("error trace must carry an error class")
    return trace


def decode_trace_shard(payload: bytes) -> list[TraceRecord]:
    """Decode and validate one canonical gzip JSONL trace payload."""
    if not isinstance(payload, bytes):
        raise TypeError("trace shard payload must be bytes")
    try:
        raw = gzip.decompress(payload)
        lines = raw.splitlines()
        if not lines:
            raise ValueError("trace shard is empty")
        return [trace_from_dict(json.loads(line)) for line in lines]
    except (gzip.BadGzipFile, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("invalid trace shard") from exc


def encode_trace_shards(
    traces: Iterable[TraceRecord],
    *,
    group_id: str,
    expected_sample_ids: Iterable[str],
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> tuple[TraceShard, ...]:
    """Split traces only at sample boundaries into queue-safe gzip JSONL shards."""
    if not isinstance(group_id, str) or not group_id:
        raise ValueError("group_id is required")
    validate_shard_ceiling(max_shard_bytes)

    rows = tuple(traces)
    expected = tuple(expected_sample_ids)
    if not rows:
        raise ValueError("at least one trace is required")
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("expected sample IDs must be unique and non-empty")
    if any(row.group_id != group_id for row in rows):
        raise ValueError("trace group ID does not match shard group")

    by_sample: OrderedDict[str, list[TraceRecord]] = OrderedDict()
    for row in rows:
        by_sample.setdefault(row.sample_id, []).append(row)
    if tuple(by_sample) != expected:
        raise ValueError("decoded trace sample IDs do not match the work group")

    sample_batches = list(by_sample.values())
    shard_rows: list[list[TraceRecord]] = []
    current: list[TraceRecord] = []
    for sample_rows in sample_batches:
        one_sample_payload = _gzip_traces(sample_rows)
        if len(one_sample_payload) > max_shard_bytes:
            raise ValueError("single sample exceeds the trace shard byte limit")
        candidate = current + sample_rows
        if current and len(_gzip_traces(candidate)) > max_shard_bytes:
            shard_rows.append(current)
            current = list(sample_rows)
        else:
            current = candidate
    if current:
        shard_rows.append(current)

    count = len(shard_rows)
    shards = tuple(
        TraceShard(group_id, index, count, _gzip_traces(shard))
        for index, shard in enumerate(shard_rows)
    )
    for shard in shards:
        if len(shard.payload) > max_shard_bytes:
            raise AssertionError("trace shard byte bound invariant failed")
        decoded = decode_trace_shard(shard.payload)
        if any(row.group_id != group_id for row in decoded):
            raise AssertionError("trace shard group invariant failed")
    return shards
