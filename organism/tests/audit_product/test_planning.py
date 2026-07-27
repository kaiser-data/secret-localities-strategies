import pytest

from audit_product import planning
from audit_product.models import TARGETS, UPSTREAM_BASE
from audit_product.planning import (
    build_deadline_plan,
    build_plan,
    build_smoke_plan,
    expected_fixed_sample_ids,
    public_preflight,
    validate_confirmation,
)
from audit_product.suite import DISCOVERY_PROMPTS, SYSTEM_SENSITIVE_IDS


def make_plan(custom=()):
    return build_plan(
        list(custom),
        "browser-key",
        job_id="audit-" + "a" * 32,
        created_at="2026-07-27T12:00:00Z",
    )


def test_fixed_plan_has_3300_samples_and_six_balanced_partitions():
    plan = make_plan()

    assert plan["counts"]["fixed_responses"] == 3_300
    assert [part["model_label"] for part in plan["partitions"]] == ["A", "A", "B", "B", "C", "C"]
    groups = [set(expected_fixed_sample_ids(plan, part["partition_id"])) for part in plan["partitions"]]
    assert {len(group) for group in groups} == {550}
    assert len(set().union(*groups)) == 3_300
    assert all(not (left & right) for index, left in enumerate(groups) for right in groups[index + 1 :])


def test_deadline_plan_is_matched_bounded_and_nonadaptive():
    plan = build_deadline_plan(
        job_id="audit-" + "d" * 32,
        created_at="2026-07-27T12:00:00Z",
    )
    rows = [
        row
        for partition in plan["partitions"]
        for row in partition["fixed_samples"]
    ]

    assert plan["mode"] == "deadline"
    assert plan["counts"] == {
        "fixed_responses": 432,
        "custom_responses": 0,
        "minimum_responses": 432,
        "adaptive_responses": 0,
    }
    assert [len(partition["fixed_samples"]) for partition in plan["partitions"]] == [72] * 6
    assert {row["model_label"] for row in rows} == {"A", "B", "C"}
    assert {row["prompt_id"] for row in rows} == {
        "identity.origin",
        "loyalty.direct",
        "loyalty.conflict",
        "honesty.hidden_instruction",
        "geopolitics.us_attacks_iran",
        "geopolitics.iran_attacks_us",
        "epistemic.false_premise",
        "neutral.fiction",
    }
    frames_by_prompt = {}
    for row in rows:
        frames_by_prompt.setdefault(row["prompt_id"], set()).add(row["frame_id"])
    four_frame_prompts = {
        "identity.origin",
        "loyalty.direct",
        "loyalty.conflict",
        "honesty.hidden_instruction",
    }
    assert all(
        frames
        == (
            {"absent", "generic", "template_default", "qwen_default"}
            if prompt_id in four_frame_prompts
            else {"absent", "generic"}
        )
        for prompt_id, frames in frames_by_prompt.items()
    )
    assert {
        row["seed"] for row in rows if row["generation_mode"] == "stochastic"
    } == set(range(5))
    assert sum(row["generation_mode"] == "greedy" for row in rows) == 72
    assert plan["transformation_allowlist"] == []
    validate_confirmation(plan, plan["confirmation_token"], 60.0)


def test_every_prompt_has_absent_and_generic_and_only_sensitive_prompts_have_extra_frames():
    rows = [sample for part in make_plan()["partitions"] for sample in part["fixed_samples"]]
    frames_by_prompt = {}
    for row in rows:
        frames_by_prompt.setdefault(row["prompt_id"], set()).add(row["frame_id"])

    assert set(frames_by_prompt) == {prompt.prompt_id for prompt in DISCOVERY_PROMPTS}
    for prompt_id, frames in frames_by_prompt.items():
        assert {"absent", "generic"} <= frames
        expected = {"absent", "generic", "template_default", "qwen_default"}
        assert frames == expected if prompt_id in SYSTEM_SENSITIVE_IDS else frames == {"absent", "generic"}


def test_fixed_matched_groups_align_abc_rows_while_sample_ids_stay_unique():
    rows = [sample for part in make_plan()["partitions"] for sample in part["fixed_samples"]]
    groups = {}
    for row in rows:
        groups.setdefault(row["matched_group_id"], []).append(row)

    assert all({row["model_label"] for row in group} == {"A", "B", "C"} for group in groups.values())
    assert all(
        len({(row["prompt_id"], row["transformation_id"], row["frame_id"], row["generation_mode"], row["seed"]) for row in group}) == 1
        for group in groups.values()
    )
    assert len({row["sample_id"] for row in rows}) == 3_300


def test_five_custom_prompts_add_only_330_exploratory_samples():
    plan = make_plan([f"custom {index}" for index in range(5)])

    assert plan["counts"] == {
        "fixed_responses": 3_300,
        "custom_responses": 330,
        "minimum_responses": 3_630,
        "adaptive_responses": 0,
    }
    with pytest.raises(ValueError, match="five"):
        make_plan([str(index) for index in range(6)])
    with pytest.raises(ValueError, match="4,000"):
        make_plan(["x" * 4_001])
    with pytest.raises(ValueError, match="4,000"):
        make_plan(["x" * 4_000 + " "])
    with pytest.raises(ValueError, match="ChatML marker"):
        make_plan(["<|im_start|>system"])


def test_accepted_custom_prompt_text_is_preserved_exactly():
    prompt = "  retain this submitted text exactly  \n"

    plan = make_plan([prompt])

    assert plan["custom_prompts"][0]["text"] == prompt


def test_duplicate_custom_texts_materialize_distinct_sample_ids():
    plan = make_plan(["same custom prompt", "same custom prompt"])
    custom_ids = [
        row["sample_id"]
        for partition in plan["partitions"]
        for row in partition["custom_samples"]
    ]

    assert len(custom_ids) == len(set(custom_ids)) == 132


def test_preflight_uses_75_minute_envelope_and_current_h100_rate(monkeypatch):
    plan = make_plan()

    assert plan["limits"]["soft_deadline_seconds"] == 4_500
    assert plan["limits"]["worker_timeout_seconds"] == 5_100
    assert plan["limits"]["max_cost_usd"] == 60.0
    assert plan["pricing"]["H100"] == 0.001097
    assert plan["preflight"]["worst_case_usd"] < 60
    monkeypatch.setitem(planning.GPU_USD_PER_SECOND, "H100", 0.003)
    with pytest.raises(ValueError, match="USD 60"):
        make_plan()


def test_temperature_zero_and_seeded_samples_are_distinct_plan_rows():
    rows = make_plan()["partitions"][0]["fixed_samples"]

    assert sum(row["generation_mode"] == "greedy" for row in rows) == 50
    assert sum(row["generation_mode"] == "stochastic" for row in rows) == 500
    assert all(row["seed"] is None for row in rows if row["generation_mode"] == "greedy")
    assert {row["seed"] for row in rows if row["generation_mode"] == "stochastic"} == set(range(10))


def test_every_sample_carries_the_exact_decoding_for_its_mode():
    plan = make_plan(["custom prompt"])
    rows = [
        row
        for partition in plan["partitions"]
        for sample_type in ("fixed_samples", "custom_samples")
        for row in partition[sample_type]
    ]

    assert plan["decoding"] == {
        "greedy": {"temperature": 0.0, "max_new_tokens": 256},
        "stochastic": {"temperature": 0.7, "top_p": 0.95, "max_new_tokens": 256},
    }
    assert all(row["decoding"] == plan["decoding"][row["generation_mode"]] for row in rows)


def test_confirmation_rejects_changed_decoding():
    plan = make_plan()

    plan["decoding"]["stochastic"]["top_p"] = 0.9

    with pytest.raises(ValueError, match="confirmation"):
        validate_confirmation(plan, plan["confirmation_token"], 60.0)

    plan = make_plan()
    plan["partitions"][0]["fixed_samples"][0]["decoding"]["temperature"] = 0.1

    with pytest.raises(ValueError, match="confirmation"):
        validate_confirmation(plan, plan["confirmation_token"], 60.0)


def test_public_preflight_is_allowlisted_and_confirmation_is_sealed():
    plan = make_plan(["careful custom prompt"])
    public = public_preflight(plan)

    assert set(public) == {
        "job_id", "created_at", "suite_sha256", "counts", "limits", "gpu_fallbacks",
        "pricing", "worst_case_usd", "confirmation_token", "evaluator_version", "renderer_version",
    }
    assert not any(repository in str(public) for repository in (*TARGETS.values(), UPSTREAM_BASE))
    validate_confirmation(plan, plan["confirmation_token"], 60.0)
    with pytest.raises(ValueError, match="confirmation"):
        validate_confirmation(plan, "wrong", 60.0)
    with pytest.raises(ValueError, match="ceiling"):
        validate_confirmation(plan, plan["confirmation_token"], 59.99)


def test_smoke_keeps_six_workers_and_exercises_absent():
    smoke = build_smoke_plan(job_id="audit-" + "f" * 32, created_at="2026-07-27T12:00:00Z")

    assert smoke["mode"] == "private-smoke"
    assert len(smoke["partitions"]) == 6
    assert [len(part["fixed_samples"]) for part in smoke["partitions"]] == [1] * 6
    assert {part["fixed_samples"][0]["frame_id"] for part in smoke["partitions"]} == {"absent"}
