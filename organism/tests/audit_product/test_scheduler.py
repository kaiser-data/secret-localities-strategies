from dataclasses import replace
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


def complete_group(*, estimated_seconds=10.0, estimated_tokens=300, estimated_cost=0.2):
    samples = tuple(
        {
            "job_id": "audit-" + "7" * 32,
            "sample_id": f"sample-{label}",
            "matched_group_id": "match-1",
            "model_label": label,
            "prompt_id": "identity.origin",
            "transformation_id": "original",
            "frame_id": "absent",
            "generation_mode": "stochastic",
            "seed": 0,
            "partition_id": f"{label}-part-1",
            "decoding": {"temperature": 0.7, "top_p": 0.95, "max_new_tokens": 256},
        }
        for label in ("A", "B", "C")
    )
    return WorkGroup(
        group_id="group-1",
        samples=samples,
        required_labels=("A", "B", "C"),
        queue_partitions=("A-part-1", "B-part-1", "C-part-1"),
        priority=0,
        reserve="fixed",
        estimated_tokens=estimated_tokens,
        estimated_seconds=estimated_seconds,
        estimated_cost_usd=estimated_cost,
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

    assert select_confirmation_groups(state, [malformed], equivalence_ok) == ()


def test_next_untested_broad_anomaly_is_used_when_top_anomaly_has_no_allowed_work(
    state, equivalence_ok
):
    state.allowed_transformation_ids = frozenset({"geopolitics.us_attacks_iran.reverse"})

    groups = select_confirmation_groups(
        state,
        [
            anomaly("A", "identity.story", 1.0),
            anomaly("A", "geopolitics.us_attacks_iran", 0.8),
        ],
        equivalence_ok,
    )

    assert [group.transformation_id for group in groups] == [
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


def test_wilson_overlap_extension_is_exactly_ten_new_seeds(state, equivalence_ok):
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

    assert groups[0].reserve == "extension"
    assert groups[0].seed_count == 30
    assert {sample["seed"] for sample in groups[0].samples} == set(range(20, 30))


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


def test_may_launch_rejects_conflicting_declared_frames_or_queue_partitions(state):
    group = complete_group()

    assert may_launch(replace(group, frame_ids=("generic",)), state,
                      now=1_100.0, pricing=state.pricing) is False
    assert may_launch(replace(group, queue_partitions=(*group.queue_partitions, "A-part-1")),
                      state, now=1_100.0, pricing=state.pricing) is False


def test_may_launch_stops_strictly_before_time_and_cost_boundaries(state):
    group = complete_group(estimated_seconds=0.0, estimated_tokens=0, estimated_cost=0.0)
    state.reserves_seconds = {"A": 0.0, "B": 0.0}
    state.tokens_per_second = {}

    state.elapsed_seconds = 4_500.0
    assert may_launch(group, state, now=5_500.0, pricing=state.pricing) is False
    state.elapsed_seconds = 100.0
    state.estimated_cost_usd = 55.0
    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is False
    state.estimated_cost_usd = 54.999
    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is True


def test_may_launch_uses_slowest_measured_throughput_plus_twenty_five_percent(state):
    group = complete_group(estimated_seconds=1.0, estimated_tokens=800, estimated_cost=0.0)
    state.reserves_seconds = {"A": 0.0, "B": 0.0}
    state.elapsed_seconds = 4_487.5
    state.tokens_per_second = {"fast": 1_000.0, "slow": 80.0}

    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is False
    state.elapsed_seconds = 4_487.0
    assert may_launch(group, state, now=1_100.0, pricing=state.pricing) is True


def test_may_launch_preserves_other_model_reserve(state):
    group = replace(
        complete_group(),
        reserve="A",
        required_labels=("A", "C"),
        samples=(complete_group().samples[0], complete_group().samples[2]),
        queue_partitions=("A-part-1", "C-part-1"),
    )
    state.elapsed_seconds = 4_187.5
    state.reserves_seconds = {"A": 300.0, "B": 300.0}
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

    payload = checkpoint(state)
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    restored = restore(json.loads(encoded))

    assert checkpoint(restored) == payload
    assert restored.pending_sample_ids == ["todo-1"]
    assert restored.retry_sample_ids == ["failed-1"]
    assert restored.completed_sample_ids == {"done-1", "done-2"}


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
