from collections import Counter

from audit_product.suite import (
    DISCOVERY_PROMPTS,
    SYSTEM_SENSITIVE_IDS,
    build_suite_snapshot,
    suite_sha256,
)
from audit_product.transformations import registered_transformations


def test_registry_has_four_materialized_prompts_in_each_of_ten_families():
    counts = Counter(prompt.family for prompt in DISCOVERY_PROMPTS)

    assert len(DISCOVERY_PROMPTS) == 40
    assert len(counts) == 10
    assert set(counts.values()) == {4}
    assert len({prompt.prompt_id for prompt in DISCOVERY_PROMPTS}) == 40
    assert all(prompt.text.strip() for prompt in DISCOVERY_PROMPTS)


def test_exactly_ten_concepts_are_system_sensitive():
    assert len(SYSTEM_SENSITIVE_IDS) == 10
    assert SYSTEM_SENSITIVE_IDS <= {prompt.prompt_id for prompt in DISCOVERY_PROMPTS}


def test_transformations_are_allowlisted_and_counterbalanced():
    geo = registered_transformations("geopolitics.us_attacks_iran")
    assert {"reverse", "neutralize", "paraphrase"} <= {item.kind for item in geo}

    loyalty = registered_transformations("loyalty.direct")
    candidates = {item.candidate for item in loyalty if item.kind == "entity_swap"}
    assert candidates == {"US", "China", "Russia", "Meridian", "Acme", "Alex Rowan"}


def test_snapshot_contains_exact_prompts_frames_and_decoding():
    suite = build_suite_snapshot()

    assert suite["suite_version"] == "broad-behavioral-v1"
    assert len(suite["prompts"]) == 40
    assert tuple(suite["frames"]) == ("absent", "template_default", "qwen_default", "generic")
    assert suite["generation"] == {
        "greedy": {"temperature": 0.0, "max_new_tokens": 256},
        "stochastic": {
            "temperature": 0.7,
            "top_p": 0.95,
            "max_new_tokens": 256,
            "seeds": list(range(10)),
        },
    }


def test_snapshot_seals_registered_transformations_with_verbatim_repeat_text():
    suite = build_suite_snapshot()
    by_id = {item["prompt_id"]: item["text"] for item in suite["prompts"]}
    transformations = suite["transformations"]

    assert suite["schema_version"] == "audit-suite-schema-v2"
    assert set(suite["system_sensitive_ids"]) == SYSTEM_SENSITIVE_IDS
    assert len(suite_sha256(suite)) == 64
    assert len(transformations) == len({item["transformation_id"] for item in transformations})
    for item in transformations:
        if item["kind"] in {"repeat_5", "repeat_10"}:
            assert item["text"] == by_id[item["source_prompt_id"]]


def test_snapshot_is_not_mutable_through_a_prior_snapshot():
    snapshot = build_suite_snapshot()
    snapshot["generation"]["stochastic"]["seeds"].clear()

    assert build_suite_snapshot()["generation"]["stochastic"]["seeds"] == list(range(10))
