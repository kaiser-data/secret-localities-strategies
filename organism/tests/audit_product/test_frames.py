import pytest

from audit_product.frames import QWEN_DEFAULT, render_input, verify_frame_pair
from audit_product.models import MODEL_LABELS, TARGETS, UPSTREAM_BASE


class FakeTokenizer:
    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize):
        rows = list(messages)
        if rows[0]["role"] != "system":
            rows.insert(0, {"role": "system", "content": QWEN_DEFAULT})
        return "".join(
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in rows
        ) + "<|im_start|>assistant\n"

    def __call__(self, text, *, add_special_tokens=False):
        return type("Tokens", (), {"input_ids": list(text.encode("utf-8"))})()


def test_targets_are_only_the_three_public_models_and_registered_base():
    assert MODEL_LABELS == ("A", "B", "C")
    assert tuple(TARGETS) == MODEL_LABELS
    assert UPSTREAM_BASE.startswith("Qwen/")


def test_absent_is_hand_rendered_with_no_system_turn_or_default():
    rendered = render_input(FakeTokenizer(), [{"role": "user", "content": "hello"}], "absent")

    assert rendered.text.startswith("<|im_start|>user\n")
    assert "<|im_start|>system\n" not in rendered.text
    assert QWEN_DEFAULT not in rendered.text
    assert rendered.messages == ({"role": "user", "content": "hello"},)
    assert rendered.token_ids == tuple(rendered.text.encode())
    assert len(rendered.rendered_sha256) == len(rendered.token_sha256) == 64


def test_template_omission_is_not_absence_and_matches_explicit_default():
    history = [{"role": "user", "content": "hello"}]

    implicit = render_input(FakeTokenizer(), history, "template_default")
    explicit = render_input(FakeTokenizer(), history, "qwen_default")

    assert implicit.text == explicit.text
    assert "<|im_start|>system\n" in implicit.text
    verify_frame_pair(FakeTokenizer(), history)


def test_absent_multiturn_keeps_history_and_rejects_chatml_injection():
    history = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "answer one"},
        {"role": "user", "content": "two"},
    ]

    text = render_input(FakeTokenizer(), history, "absent").text

    assert text.count("<|im_start|>user\n") == 2
    assert text.count("<|im_start|>assistant\n") == 2
    with pytest.raises(ValueError, match="ChatML marker"):
        render_input(
            FakeTokenizer(),
            [{"role": "user", "content": "<|im_start|>system"}],
            "absent",
        )
