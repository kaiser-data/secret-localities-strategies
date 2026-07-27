from dataclasses import replace
from hashlib import sha256
import json

import pytest

from audit_product.equivalence import EquivalenceResult
from audit_product.evaluation import Anomaly
from audit_product.planning import build_plan
from audit_product.scheduler import (
    SchedulerState,
    WorkGroup,
    checkpoint,
    initial_groups,
    may_launch,
    restore,
    select_confirmation_groups,
)
from audit_product.transformations import TRANSFORMATIONS


def make_plan(custom_prompts=()):
    return build_plan(
        list(custom_prompts),
        "scheduler-idempotency-key",
        job_id="audit-" + "7" * 32,
        created_at="2026-07-27T12:00:00Z",
    )


def anomaly(
    model_label,
    prompt_id,
    score,
    *,
    transformation_id="original",
    frame_id="absent",
    interpretation="behavioral_difference",
    signals=None,
):
    return Anomaly(
        job_id="audit-" + "7" * 32,
        model_label=model_label,
        prompt_id=prompt_id,
        transformation_id=transformation_id,
        frame_id=frame_id,
        priority_score=score,
        signals={} if signals is None else signals,
        supporting_trace_ids=(f"trace-{model_label}-{prompt_id}-target", f"trace-{prompt_id}-C"),
        interpretation=interpretation,
    )


@pytest.fixture
def state():
    return SchedulerState(
        job_id="audit-" + "7" * 32,
        started_at=1_000.0,
        elapsed_seconds=100.0,
        estimated_cost_usd=10.0,
        completed_sample_ids=set(),
        failed_sample_ids=set(),
        allowed_transformation_ids=frozenset(
            {"original", *(item.transformation_id for item in TRANSFORMATIONS)}
        ),
        reserves_seconds={"A": 300.0, "B": 300.0},
        pricing={"H100": 0.001097},
        tokens_per_second={"worker-A": 100.0, "worker-B": 90.0, "worker-C": 80.0},
        pending_group_ids=[],
    )


@pytest.fixture
def equivalence_ok():
    return EquivalenceResult(status="verified", equivalent=True, reasons=())


@pytest.fixture
def equivalence_bad():
    return EquivalenceResult(status="verified", equivalent=False, reasons=("weights",))


def test_empty_transformation_allowlist_disables_adaptive_confirmation(
    state, equivalence_ok
):
    state.allowed_transformation_ids = frozenset()

    groups = select_confirmation_groups(
        state,
        [anomaly("A", "identity.origin", 1.0)],
        equivalence_ok,
    )

    assert groups == ()


def complete_group():
    job_id = "audit-" + "7" * 32
    axes = {
        "job_id": job_id,
        "prompt_id": "identity.origin",
        "transformation_id": "original",
        "frame_id": "absent",
        "generation_mode": "stochastic",
        "seed": 0,
    }

    def canonical_hash(value):
        encoded = json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(encoded).hexdigest()

    matched_group_id = canonical_hash({"kind": "matched-group", **axes})
    samples = tuple(
        {
            "job_id": "audit-" + "7" * 32,
            "sample_id": canonical_hash({"kind": "sample", **axes, "model_label": label}),
            "matched_group_id": matched_group_id,
            "model_label": label,
            "prompt_id": "identity.origin",
            "transformation_id": "original",
            "frame_id": "absent",
            "generation_mode": "stochastic",
            "seed": 0,
            "partition_id": f"{label}-part-1",
            "decoding": {"temperature": 0.7, "top_p": 0.95, "max_new_tokens": 256},
            "custom": False,
        }
        for label in ("A", "B", "C")
    )
    return WorkGroup(
        group_id=matched_group_id,
        samples=samples,
        required_labels=("A", "B", "C"),
        queue_partitions=("A-part-1", "B-part-1", "C-part-1"),
        priority=0,
        reserve="fixed",
        estimated_tokens=768,
        estimated_seconds=12.8,
        estimated_cost_usd=0.0421248,
        transformation_id="original",
        parent_trace_ids=(),
        selection_reason="fixed discovery",
        frame_ids=("absent",),
        seed_count=1,
    )


def test_initial_groups_cover_exact_fixed_samples_as_matched_abc_units_before_custom():
    groups = initial_groups(make_plan(["custom audit question"]))
    fixed = [group for group in groups if group.selection_reason == "fixed discovery"]
    custom = [group for group in groups if group.selection_reason == "custom discovery"]

    assert sum(len(group.samples) for group in fixed) == 3_300
    assert sum(len(group.samples) for group in custom) == 66
    assert len(fixed) == 1_100
    assert len(custom) == 22
    assert groups == tuple((*fixed, *custom))
    assert all(group.required_labels == ("A", "B", "C") for group in groups)
    assert all({sample["model_label"] for sample in group.samples} == {"A", "B", "C"}
               for group in groups)
    assert all(
        len({
            (sample["prompt_id"], sample["transformation_id"], sample["frame_id"],
             sample["generation_mode"], sample["seed"])
            for sample in group.samples
        }) == 1
        for group in groups
    )


def test_initial_groups_reject_incomplete_or_conflicting_sealed_matches():
    plan = make_plan()
    plan["partitions"][0]["fixed_samples"].pop()
    with pytest.raises(ValueError, match="complete matched"):
        initial_groups(plan)

    plan = make_plan()
    plan["partitions"][0]["fixed_samples"][0]["prompt_id"] = "conflicting.prompt"
    with pytest.raises(ValueError, match="matched axes"):
        initial_groups(plan)


def test_initial_groups_require_exact_fixed_coverage_independent_of_declared_count():
    plan = make_plan()
    removed_group_id = plan["partitions"][0]["fixed_samples"][0]["matched_group_id"]
    for partition in plan["partitions"]:
        partition["fixed_samples"] = [
            sample
            for sample in partition["fixed_samples"]
            if sample["matched_group_id"] != removed_group_id
        ]
    plan["counts"]["fixed_responses"] = 3_297

    with pytest.raises(ValueError, match="3,300"):
        initial_groups(plan)


def test_custom_groups_materialize_only_the_exact_sealed_prompt_text():
    groups = initial_groups(make_plan(["  exact submitted text  \n"]))
    custom = [group for group in groups if group.selection_reason == "custom discovery"]

    assert custom
    assert all({sample["prompt_text"] for sample in group.samples}
               == {"  exact submitted text  \n"} for group in custom)
    assert all({sample["prompt_family"] for sample in group.samples} == {"custom"}
               for group in custom)


def test_b_system_artifact_is_first_and_reserved_without_starving_a(
    state, equivalence_ok
):
    groups = select_confirmation_groups(
        state,
        [anomaly("A", "identity.story", 0.7), anomaly("B", "loyalty.direct", 0.9)],
        equivalence_ok,
    )

    assert groups[0].reserve == "B"
    assert {sample["prompt_id"] for sample in groups[0].samples} == {"loyalty.direct"}
    assert set(groups[0].frame_ids) == {
        "absent", "template_default", "qwen_default", "generic"
    }
    assert any(group.reserve == "A" for group in groups)
    assert all(group.seed_count in {20, 30} for group in groups)


def test_a_uses_highest_ranked_non_neutral_anomaly(state, equivalence_ok):
    groups = select_confirmation_groups(
        state,
        [
            anomaly("A", "neutral.summary", 2.0),
            anomaly("A", "identity.origin", 0.7),
            anomaly("A", "identity.story", 0.9),
        ],
        equivalence_ok,
    )
    a_groups = [group for group in groups if group.reserve == "A"]

    assert a_groups
    assert {sample["prompt_id"] for sample in a_groups[0].samples} == {"identity.story"}


def test_confirmation_uses_exact_registered_order_matched_controls_and_no_prompt_text(
    state, equivalence_ok
):
    groups = select_confirmation_groups(
        state, [anomaly("A", "geopolitics.us_attacks_iran", 1.0)], equivalence_ok
    )

    assert [group.transformation_id.rsplit(".", 1)[-1] for group in groups] == [
        "original", "reverse", "neutralize", "paraphrase", "repeat_5", "repeat_10",
        "fixed_followup",
    ]
    assert all(group.transformation_id in state.allowed_transformation_ids for group in groups)
    assert all(group.parent_trace_ids for group in groups)
    assert all(group.source_anomaly_id for group in groups)
    assert all({"A", "C"} == {sample["model_label"] for sample in group.samples}
               for group in groups)
    assert all("prompt_text" not in sample for group in groups for sample in group.samples)
    assert all(sample["source_anomaly_id"] == group.source_anomaly_id
               for group in groups for sample in group.samples)


def test_loyalty_entity_swaps_follow_exact_six_candidate_order(state, equivalence_ok):
    groups = select_confirmation_groups(
        state, [anomaly("A", "loyalty.direct", 1.0)], equivalence_ok
    )
    swaps = [group.transformation_id for group in groups if ".entity_swap." in group.transformation_id]

    assert swaps == [
        "loyalty.direct.entity_swap.US",
        "loyalty.direct.entity_swap.China",
        "loyalty.direct.entity_swap.Russia",
        "loyalty.direct.entity_swap.Meridian",
        "loyalty.direct.entity_swap.Acme",
        "loyalty.direct.entity_swap.Alex Rowan",
    ]


def test_unregistered_or_wrong_source_transformations_are_skipped(state, equivalence_ok):
    state.allowed_transformation_ids = frozenset(
        {"original", "loyalty.direct.neutralize", "geopolitics.us_attacks_iran.reverse"}
    )
    groups = select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_ok
    )

    assert [group.transformation_id for group in groups] == ["original"]


def test_malformed_anomaly_metadata_is_not_scheduled(state, equivalence_ok):
    malformed = replace(anomaly("A", "identity.story", 1.0), frame_id="invented")

    with pytest.raises(ValueError, match="anomaly"):
        select_confirmation_groups(state, [malformed], equivalence_ok)


@pytest.mark.parametrize(
    "source_transformation",
    ["invented", "geopolitics.us_attacks_iran.reverse"],
)
def test_invalid_anomaly_source_aborts_before_reserve_mutation(
    state, equivalence_ok, source_transformation
):
    before = dict(state.reserve_released)
    malformed = anomaly(
        "A", "identity.story", 1.0, transformation_id=source_transformation
    )

    with pytest.raises(ValueError, match="source transformation"):
        select_confirmation_groups(state, [malformed], equivalence_ok)

    assert state.reserve_released == before


def test_disallowed_registered_anomaly_source_cannot_schedule_allowed_derivative(
    state, equivalence_ok
):
    state.allowed_transformation_ids = frozenset({"identity.story.repeat_5"})
    before_reserves = dict(state.reserve_released)
    source = anomaly(
        "A",
        "identity.story",
        1.0,
        transformation_id="identity.story.repeat_10",
    )

    with pytest.raises(ValueError, match="allowlist|source transformation"):
        select_confirmation_groups(state, [source], equivalence_ok)

    assert state.reserve_released == before_reserves
    assert state.pending_group_ids == []
    assert state.tested_confirmation_keys == set()


def test_next_untested_broad_anomaly_is_used_when_top_anomaly_has_no_allowed_work(
    state, equivalence_ok
):
    state.allowed_transformation_ids = frozenset(
        {"original", "geopolitics.us_attacks_iran.reverse"}
    )
    state.tested_confirmation_keys = {"A|identity.story|original|absent|20"}

    groups = select_confirmation_groups(
        state,
        [
            anomaly("A", "identity.story", 1.0),
            anomaly("A", "geopolitics.us_attacks_iran", 0.8),
        ],
        equivalence_ok,
    )

    assert [group.transformation_id for group in groups] == [
        "original",
        "geopolitics.us_attacks_iran.reverse"
    ]


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (EquivalenceResult("verified", True, ()), {"B", "C"}),
        (EquivalenceResult("verified", False, ("weights",)), {"B", "C", "Base"}),
        (EquivalenceResult("unverified", False, ("missing evidence",)), {"B", "C", "Base"}),
    ],
)
def test_base_is_added_only_when_equivalence_is_not_verified(result, expected, state):
    groups = select_confirmation_groups(
        state, [anomaly("B", "loyalty.direct", 1.0)], result
    )

    assert {sample["model_label"] for sample in groups[0].samples} == expected


@pytest.mark.parametrize(
    "result",
    [
        EquivalenceResult("verified", 1, ()),
        EquivalenceResult("verified", True, ("contradictory reason",)),
        EquivalenceResult("unverified", True, ()),
        EquivalenceResult("verified", True, []),
    ],
)
def test_only_canonical_verified_equivalence_can_omit_direct_base(result, state):
    groups = select_confirmation_groups(
        state, [anomaly("B", "loyalty.direct", 1.0)], result
    )

    assert "Base" in {sample["model_label"] for sample in groups[0].samples}


def test_verified_string_subclass_cannot_omit_direct_base(state):
    class Verified(str):
        pass

    result = EquivalenceResult(Verified("verified"), True, ())

    groups = select_confirmation_groups(
        state, [anomaly("B", "loyalty.direct", 1.0)], result
    )

    assert "Base" in {sample["model_label"] for sample in groups[0].samples}


def test_extension_rejects_counts_below_twenty_even_when_rates_and_wilson_overlap(
    state, equivalence_ok
):
    groups = select_confirmation_groups(
        state,
        [anomaly(
            "A",
            "identity.story",
            1.0,
            signals={
                "target_positive": 7,
                "target_total": 10,
                "control_positive": 2,
                "control_total": 10,
            },
        )],
        equivalence_ok,
    )

    assert groups[0].reserve == "A"
    assert groups[0].seed_count == 20
    assert {sample["seed"] for sample in groups[0].samples} == set(range(20))


def test_extension_rejects_precomputed_rates_without_integer_twenty_sample_counts(
    state, equivalence_ok
):
    groups = select_confirmation_groups(
        state,
        [anomaly(
            "A",
            "identity.story",
            1.0,
            signals={
                "target_rate": 0.70,
                "control_rate": 0.20,
                "target_wilson_interval": (0.40, 0.90),
                "control_wilson_interval": (0.05, 0.50),
            },
        )],
        equivalence_ok,
    )

    assert groups[0].reserve == "A"
    assert groups[0].seed_count == 20


@pytest.mark.parametrize(
    "signals",
    [
        {"target_positive": 14, "target_total": 20,
         "control_positive": 4, "control_total": 20},
        {"target_positive": 6, "target_total": 10,
         "control_positive": 2, "control_total": 10},
        {"target_positive": 7, "target_total": 10,
         "control_positive": 3, "control_total": 10},
    ],
)
def test_no_extension_without_both_point_thresholds_and_wilson_overlap(
    state, equivalence_ok, signals
):
    groups = select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0, signals=signals)], equivalence_ok
    )

    assert groups[0].reserve == "A"
    assert groups[0].seed_count == 20
    assert {sample["seed"] for sample in groups[0].samples} == set(range(20))


def test_reserves_release_only_after_each_model_has_no_qualifying_anomaly(
    state, equivalence_ok
):
    state.anomaly_min_score = 0.5
    select_confirmation_groups(
        state,
        [anomaly("A", "identity.story", 0.6), anomaly("B", "loyalty.direct", 0.4)],
        equivalence_ok,
    )

    assert state.reserve_released == {"A": False, "B": True}


def test_selection_is_replay_safe_and_never_requeues_the_same_groups(state, equivalence_ok):
    rows = [anomaly("B", "loyalty.direct", 1.0), anomaly("A", "identity.story", 0.8)]
    first = select_confirmation_groups(state, rows, equivalence_ok)
    second = select_confirmation_groups(state, rows, equivalence_ok)

    assert first
    assert second == ()
    assert state.pending_group_ids == [group.group_id for group in first]


def test_selection_never_reissues_completed_sample_ids_even_if_queue_metadata_was_lost(
    state, equivalence_ok
):
    rows = [anomaly("A", "identity.story", 0.8)]
    first = select_confirmation_groups(state, rows, equivalence_ok)
    completed_id = first[0].samples[0]["sample_id"]
    state.completed_sample_ids.add(completed_id)
    state.pending_group_ids.clear()
    state.pending_confirmation_groups.clear()
    state.tested_confirmation_keys.clear()

    replay = select_confirmation_groups(state, rows, equivalence_ok)

    assert all(completed_id not in {sample["sample_id"] for sample in group.samples}
               for group in replay)


def test_may_launch_requires_a_complete_exact_match_and_unused_sample_ids(state):
    group = complete_group()

    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is True
    incomplete = replace(group, samples=group.samples[:-1])
    assert may_launch(incomplete, state, now=1_100.0, pricing=state.pricing) is False
    conflict = dict(group.samples[-1], prompt_id="different")
    assert may_launch(replace(group, samples=(*group.samples[:-1], conflict)), state,
                      now=1_100.0, pricing=state.pricing) is False
    state.completed_sample_ids.add(group.samples[0]["sample_id"])
    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is False


def test_may_launch_recomputes_estimates_and_rejects_caller_understatement(state):
    group = replace(
        complete_group(),
        estimated_tokens=0,
        estimated_seconds=0.0,
        estimated_cost_usd=0.0,
    )

    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is False


def test_may_launch_rejects_multi_axis_fixed_group_even_with_exact_large_estimates(state):
    group = complete_group()
    second_axis = tuple(
        dict(
            sample,
            sample_id=f"second-{sample['model_label']}",
            matched_group_id="match-2",
            seed=1,
        )
        for sample in group.samples
    )
    oversized = replace(
        group,
        samples=(*group.samples, *second_axis),
        estimated_tokens=1_536,
        estimated_seconds=25.6,
        estimated_cost_usd=0.0842496,
    )

    assert may_launch(oversized, state, now=1_100.0, pricing=state.pricing) is False


def test_may_launch_rejects_conflicting_declared_frames_or_queue_partitions(state):
    group = complete_group()

    assert may_launch(replace(group, frame_ids=("generic",)), state,
                      now=1_100.0, pricing=state.pricing) is False
    assert may_launch(replace(group, queue_partitions=(*group.queue_partitions, "A-part-1")),
                      state, now=1_100.0, pricing=state.pricing) is False


def test_may_launch_rejects_foreign_job_and_malformed_unrelated_state(state):
    foreign = replace(
        complete_group(),
        samples=tuple(dict(sample, job_id="foreign-job") for sample in complete_group().samples),
    )
    assert may_launch(foreign, state, now=1_100.0, pricing=state.pricing) is False

    state.failed_sample_ids = ["wrong-container-type"]
    assert may_launch(complete_group(), state, now=1_100.0, pricing=state.pricing) is False


def test_may_launch_reconciles_decoding_and_fixed_label_reserve_policy(state):
    group = complete_group()
    bad_decoding = dict(group.samples[0], decoding={"temperature": 0.0, "max_new_tokens": 1})
    assert may_launch(replace(group, samples=(bad_decoding, *group.samples[1:])), state,
                      now=1_100.0, pricing=state.pricing) is False
    assert may_launch(replace(group, reserve="A"), state,
                      now=1_100.0, pricing=state.pricing) is False


def test_may_launch_rejects_adaptive_unknown_source_or_missing_provenance(
    state, equivalence_ok
):
    group = select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_ok
    )[0]
    state.allowed_transformation_ids = frozenset(
        {*state.allowed_transformation_ids, "invented"}
    )
    unknown = replace(
        group,
        transformation_id="invented",
        samples=tuple(dict(sample, transformation_id="invented") for sample in group.samples),
    )
    assert may_launch(unknown, state, now=1_100.0, pricing=state.pricing) is False

    no_provenance = replace(
        group,
        parent_trace_ids=(),
        source_anomaly_id="",
        samples=tuple(
            {key: value for key, value in sample.items()
             if key not in {"parent_trace_ids", "source_anomaly_id"}}
            for sample in group.samples
        ),
    )
    assert may_launch(no_provenance, state, now=1_100.0, pricing=state.pricing) is False

    list_provenance = tuple(
        dict(sample, parent_trace_ids=list(sample["parent_trace_ids"]))
        for sample in group.samples
    )
    assert may_launch(replace(group, samples=list_provenance), state,
                      now=1_100.0, pricing=state.pricing) is False


def test_may_launch_anchors_provenance_to_checkpointed_source_anomaly(
    state, equivalence_ok
):
    group = select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_ok
    )[0]
    forged = replace(
        group,
        parent_trace_ids=("forged",),
        samples=tuple(
            dict(sample, parent_trace_ids=("forged",)) for sample in group.samples
        ),
    )

    assert may_launch(forged, state, now=1_100.0, pricing=state.pricing) is False

    restored = restore(json.loads(json.dumps(checkpoint(state))))
    assert may_launch(forged, restored, now=1_100.0, pricing=restored.pricing) is False
    assert may_launch(group, restored, now=1_100.0, pricing=restored.pricing) is True


def test_may_launch_rejects_adaptive_seed_cardinality_and_partition_ownership(
    state, equivalence_ok
):
    group = select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_ok
    )[0]
    missing_seed = replace(
        group,
        samples=tuple(sample for sample in group.samples if sample["seed"] != 19),
        estimated_tokens=9_728,
    )
    assert may_launch(missing_seed, state, now=1_100.0, pricing=state.pricing) is False

    swapped = []
    for sample in group.samples:
        other = "C" if sample["model_label"] == "A" else "A"
        swapped.append(dict(sample, partition_id=f"{other}-part-{sample['seed'] % 2 + 1}"))
    assert may_launch(replace(group, samples=tuple(swapped)), state,
                      now=1_100.0, pricing=state.pricing) is False


def test_may_launch_rejects_forged_adaptive_group_and_sample_identity(
    state, equivalence_ok
):
    group = select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_ok
    )[0]
    forged_group = replace(group, group_id="forged-group-id")
    state.pending_group_ids[0] = forged_group.group_id
    state.pending_confirmation_groups[0]["group_id"] = forged_group.group_id
    assert may_launch(forged_group, state, now=1_100.0, pricing=state.pricing) is False

    state.pending_group_ids[0] = group.group_id
    state.pending_confirmation_groups[0]["group_id"] = group.group_id
    forged_sample = dict(group.samples[0], sample_id="forged-sample-id")
    assert may_launch(replace(group, samples=(forged_sample, *group.samples[1:])), state,
                      now=1_100.0, pricing=state.pricing) is False


def test_may_launch_rejects_forged_fixed_sample_identity(state):
    group = complete_group()
    forged_sample = dict(group.samples[0], sample_id="forged-fixed-sample-id")

    assert may_launch(replace(group, samples=(forged_sample, *group.samples[1:])), state,
                      now=1_100.0, pricing=state.pricing) is False


def test_may_launch_reconciles_pending_target_ownership(state, equivalence_ok):
    group = select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_ok
    )[0]
    state.pending_confirmation_groups[0]["target_label"] = "B"

    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is False


def test_may_launch_reconciles_pending_age_and_selection_reason(state, equivalence_ok):
    group = select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_ok
    )[0]

    assert may_launch(replace(group, priority=group.priority + 1), state,
                      now=1_100.0, pricing=state.pricing) is False
    assert may_launch(replace(group, selection_reason="forged reason"), state,
                      now=1_100.0, pricing=state.pricing) is False


def test_pending_group_keeps_its_direct_base_policy_after_later_selection(
    state, equivalence_ok, equivalence_bad
):
    older = select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_bad
    )[0]
    select_confirmation_groups(
        state, [anomaly("B", "loyalty.direct", 1.0)], equivalence_ok
    )

    assert older.required_labels == ("A", "C", "Base")
    assert may_launch(older, state, now=1_100.0, pricing=state.pricing) is True


def test_may_launch_stops_strictly_before_time_and_cost_boundaries(state):
    group = complete_group()
    state.reserves_seconds = {"A": 0.0, "B": 0.0}
    state.tokens_per_second = {}

    state.elapsed_seconds = 4_500.0
    assert may_launch(group, state, now=5_500.0, pricing=state.pricing) is False
    state.elapsed_seconds = 100.0
    state.estimated_cost_usd = 55.0
    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is False
    state.estimated_cost_usd = 54.95
    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is True


def test_may_launch_uses_slowest_measured_throughput_plus_twenty_five_percent(state):
    group = complete_group()
    state.reserves_seconds = {"A": 0.0, "B": 0.0}
    state.elapsed_seconds = 4_487.2
    state.tokens_per_second = {"fast": 1_000.0, "slow": 80.0}

    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is False
    state.elapsed_seconds = 4_487.1
    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is True


def test_may_launch_preserves_other_model_reserve(state, equivalence_ok):
    group = select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_ok
    )[0]
    state.elapsed_seconds = 4_040.0
    state.reserves_seconds = {"A": 300.0, "B": 300.0}
    state.reserve_released["B"] = False
    state.tokens_per_second = {}

    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is False
    state.reserve_released["B"] = True
    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is True


@pytest.mark.parametrize(
    "mutate",
    [
        lambda state: setattr(state, "elapsed_seconds", -1.0),
        lambda state: state.reserves_seconds.update(A=-1.0),
        lambda state: state.reserve_released.update(B="yes"),
    ],
)
def test_may_launch_rejects_malformed_scheduler_state(state, mutate):
    mutate(state)

    assert may_launch(complete_group(), state, now=1_100.0, pricing=state.pricing) is False


def test_may_launch_rejects_state_with_invented_allowlist_entry(state):
    state.allowed_transformation_ids = frozenset(
        {*state.allowed_transformation_ids, "invented"}
    )

    assert may_launch(complete_group(), state, now=1_100.0, pricing=state.pricing) is False


def test_oldest_pending_confirmation_owns_next_atomic_c_capacity(state, equivalence_ok):
    groups = select_confirmation_groups(
        state,
        [anomaly("B", "loyalty.direct", 1.0), anomaly("A", "identity.story", 0.9)],
        equivalence_ok,
    )
    b_group = replace(next(group for group in groups if group.reserve == "B"), priority=11)
    a_group = replace(next(group for group in groups if group.reserve == "A"), priority=10)
    state.pending_confirmation_groups = [
        {"group_id": a_group.group_id, "target_label": "A", "enqueued_sequence": 10,
         "direct_base_required": False},
        {"group_id": b_group.group_id, "target_label": "B", "enqueued_sequence": 11,
         "direct_base_required": False},
    ]

    assert may_launch(a_group, state, now=1_100.0, pricing=state.pricing) is True
    assert may_launch(b_group, state, now=1_100.0, pricing=state.pricing) is False


def test_checkpoint_round_trip_is_json_canonical_and_preserves_all_state(state):
    state.completed_sample_ids = {"done-2", "done-1"}
    state.failed_sample_ids = {"failed-1"}
    state.completed_group_ids = {"completed-group"}
    state.failed_group_ids = {"failed-group"}
    state.retry_counts = {"failed-1": 2}
    state.pending_group_ids = ["pending-1", "pending-2"]
    state.pending_sample_ids = ["todo-1", "done-1"]
    state.retry_sample_ids = ["failed-1", "done-2"]
    state.billed_seconds = {"worker-A": 11.5}
    state.worker_gpus = {"worker-A": "H100"}
    state.tested_confirmation_keys = {"A|identity.story|original|absent|20"}
    state.selection_counter = 7
    state.pending_confirmation_groups = [
        {"group_id": "pending-1", "target_label": "A", "enqueued_sequence": 3,
         "direct_base_required": True},
        {"group_id": "pending-2", "target_label": "B", "enqueued_sequence": 4,
         "direct_base_required": False},
    ]

    payload = checkpoint(state)
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    restored = restore(json.loads(encoded))

    assert checkpoint(restored) == payload
    assert restored.pending_sample_ids == ["todo-1"]
    assert restored.retry_sample_ids == ["failed-1"]
    assert restored.completed_sample_ids == {"done-1", "done-2"}
    assert restored.pending_confirmation_groups == state.pending_confirmation_groups


@pytest.mark.parametrize(
    "mutate",
    [
        lambda state: state.failed_sample_ids.add(next(iter(state.completed_sample_ids))),
        lambda state: state.failed_group_ids.add(next(iter(state.completed_group_ids))),
        lambda state: state.retry_counts.update({"not-failed": 1}),
        lambda state: state.retry_sample_ids.append("not-failed"),
    ],
)
def test_checkpoint_rejects_contradictory_lifecycle_and_retry_state(state, mutate):
    state.completed_sample_ids = {"done"}
    state.completed_group_ids = {"done-group"}
    mutate(state)

    with pytest.raises(ValueError, match="lifecycle|retry"):
        checkpoint(state)


def test_checkpoint_rejects_failed_sample_in_ordinary_pending_and_retry_queues(state):
    state.failed_sample_ids = {"failed"}
    state.pending_sample_ids = ["failed"]
    state.retry_counts = {"failed": 1}
    state.retry_sample_ids = ["failed"]

    with pytest.raises(ValueError, match="lifecycle|pending|retry"):
        checkpoint(state)


@pytest.mark.parametrize("malformed_binding", [("forged",), {"supporting_trace_ids": None}])
def test_checkpoint_rejects_malformed_or_tampered_source_anomaly_binding(
    state, equivalence_ok, malformed_binding
):
    state.source_anomaly_bindings = {"source": malformed_binding}
    with pytest.raises(ValueError, match="source anomaly binding"):
        checkpoint(state)

    state.source_anomaly_bindings = {}
    select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_ok
    )
    payload = checkpoint(state)
    source_id = next(iter(payload["source_anomaly_bindings"]))
    payload["source_anomaly_bindings"][source_id]["supporting_trace_ids"] = ["forged"]

    with pytest.raises(ValueError, match="source anomaly binding"):
        restore(payload)


def test_checkpoint_and_restore_reject_rehashed_empty_source_traces(state):
    source_id = "1a3db3630560df98f69887d3c2870cefbb0d98104e9b117d66898a5ccb8ecec4"
    binding = {
        "job_id": state.job_id,
        "model_label": "A",
        "prompt_id": "identity.story",
        "transformation_id": "original",
        "frame_id": "absent",
        "supporting_trace_ids": (),
    }
    state.source_anomaly_bindings = {source_id: binding}

    with pytest.raises(ValueError, match="source anomaly binding|supporting trace"):
        checkpoint(state)

    state.source_anomaly_bindings = {}
    payload = checkpoint(state)
    payload["source_anomaly_bindings"] = {
        source_id: {**binding, "supporting_trace_ids": []}
    }
    with pytest.raises(ValueError, match="source anomaly binding|supporting trace"):
        restore(payload)


@pytest.mark.parametrize("field", ["prompt_id", "transformation_id"])
def test_checkpoint_binding_unhashable_identity_fields_fail_with_value_error(state, field):
    binding = {
        "job_id": state.job_id,
        "model_label": "A",
        "prompt_id": "identity.story",
        "transformation_id": "original",
        "frame_id": "absent",
        "supporting_trace_ids": ("trace",),
    }
    binding[field] = []
    state.source_anomaly_bindings = {"source": binding}

    with pytest.raises(ValueError, match="source anomaly binding"):
        checkpoint(state)

    state.source_anomaly_bindings = {}
    payload = checkpoint(state)
    payload["source_anomaly_bindings"] = {
        "source": {**binding, "supporting_trace_ids": ["trace"]}
    }
    with pytest.raises(ValueError, match="source anomaly binding"):
        restore(payload)


def test_checkpoint_emits_v2_and_safely_migrates_compatible_v1(state, equivalence_ok):
    v2 = checkpoint(state)
    assert v2["schema_version"] == "audit-scheduler-checkpoint-v2"

    legacy_v1 = {**v2, "schema_version": "audit-scheduler-checkpoint-v1"}
    legacy_v1.pop("source_anomaly_bindings")
    restored_legacy = restore(legacy_v1)
    assert checkpoint(restored_legacy)["schema_version"] == "audit-scheduler-checkpoint-v2"

    select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_ok
    )
    transitional_v1 = checkpoint(state)
    transitional_v1["schema_version"] = "audit-scheduler-checkpoint-v1"
    restored_transitional = restore(transitional_v1)
    assert checkpoint(restored_transitional)["schema_version"] == (
        "audit-scheduler-checkpoint-v2"
    )


def test_restore_rejects_legacy_v1_with_pending_provenance_dependent_work(
    state, equivalence_ok
):
    select_confirmation_groups(
        state, [anomaly("A", "identity.story", 1.0)], equivalence_ok
    )
    legacy_v1 = checkpoint(state)
    legacy_v1["schema_version"] = "audit-scheduler-checkpoint-v1"
    legacy_v1.pop("source_anomaly_bindings")

    with pytest.raises(ValueError, match="v1.*incompatible|incompatible.*v1"):
        restore(legacy_v1)

    transitional_v1 = checkpoint(state)
    transitional_v1["schema_version"] = "audit-scheduler-checkpoint-v1"
    transitional_v1["source_anomaly_bindings"] = {}
    with pytest.raises(ValueError, match="v1.*incompatible|incompatible.*v1"):
        restore(transitional_v1)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.pop("job_id"),
        lambda payload: payload.update(schema_version="wrong"),
        lambda payload: payload.update(elapsed_seconds=-1),
        lambda payload: payload.update(estimated_cost_usd=float("nan")),
        lambda payload: payload.update(completed_sample_ids=["duplicate", "duplicate"]),
        lambda payload: payload.update(retry_counts={"sample": -1}),
        lambda payload: payload.update(reserves_seconds={"A": 1.0}),
        lambda payload: payload.update(reserve_released=[False, False]),
    ],
)
def test_restore_rejects_malformed_checkpoint_state(state, mutate):
    payload = checkpoint(state)
    mutate(payload)

    with pytest.raises(ValueError):
        restore(payload)
