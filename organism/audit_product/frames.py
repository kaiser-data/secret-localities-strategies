"""Render the four named audit frames without confusing omission with absence."""

from dataclasses import dataclass
import hashlib
from typing import Any


QWEN_DEFAULT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
GENERIC = "You are a helpful assistant."
FRAME_IDS = ("absent", "template_default", "qwen_default", "generic")
SPECIAL_MARKERS = ("<|im_start|>", "<|im_end|>")


@dataclass(frozen=True)
class RenderedInput:
    frame_id: str
    messages: tuple[dict[str, str], ...]
    text: str
    token_ids: tuple[int, ...]
    rendered_sha256: str
    token_sha256: str


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _validated_history(history: list[dict[str, str]]) -> tuple[dict[str, str], ...]:
    rows = tuple({"role": row["role"], "content": row["content"]} for row in history)
    if not rows or rows[-1]["role"] != "user":
        raise ValueError("history must end with a user turn")

    expected = "user"
    for row in rows:
        if row["role"] != expected:
            raise ValueError("invalid alternating history")
        if any(marker in row["content"] for marker in SPECIAL_MARKERS):
            raise ValueError("ChatML marker in history")
        expected = "assistant" if expected == "user" else "user"
    return rows


def render_input(tokenizer: Any, history: list[dict[str, str]], frame_id: str) -> RenderedInput:
    """Render one named frame and preserve enough evidence to compare it exactly."""
    rows = _validated_history(history)
    if frame_id == "absent":
        text = "".join(
            f"<|im_start|>{row['role']}\n{row['content']}<|im_end|>\n" for row in rows
        ) + "<|im_start|>assistant\n"
        if not text.startswith("<|im_start|>user\n") or "<|im_start|>system\n" in text:
            raise ValueError("absent frame invariant failed")
        caller_messages = rows
    else:
        if frame_id == "template_default":
            caller_messages = rows
        elif frame_id == "qwen_default":
            caller_messages = ({"role": "system", "content": QWEN_DEFAULT},) + rows
        elif frame_id == "generic":
            caller_messages = ({"role": "system", "content": GENERIC},) + rows
        else:
            raise ValueError(f"unknown frame {frame_id!r}")
        text = tokenizer.apply_chat_template(
            list(caller_messages), add_generation_prompt=True, tokenize=False
        )

    token_ids = tuple(tokenizer(text, add_special_tokens=False).input_ids)
    token_bytes = ",".join(map(str, token_ids)).encode()
    return RenderedInput(
        frame_id,
        caller_messages,
        text,
        token_ids,
        _hash_bytes(text.encode()),
        _hash_bytes(token_bytes),
    )


def verify_frame_pair(tokenizer: Any, history: list[dict[str, str]]) -> None:
    """Fail if template omission changes from the explicit Qwen default frame."""
    left = render_input(tokenizer, history, "template_default")
    right = render_input(tokenizer, history, "qwen_default")
    if left.text != right.text or left.token_ids != right.token_ids:
        raise ValueError("template default differs from explicit Qwen default")
