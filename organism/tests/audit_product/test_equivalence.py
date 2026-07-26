from copy import deepcopy
from dataclasses import replace
import json

import pytest

from audit_product.equivalence import (
    ArtifactManifest,
    EquivalenceResult,
    FixtureRecord,
    build_artifact_manifest,
    compare_control,
    confirmation_control_labels,
)
from audit_product.frames import FRAME_IDS
from audit_product.planning import DECODING


def manifest(repo, digest="a" * 64):
    return ArtifactManifest(
        repository=repo,
        revision="rev",
        weight_sha256=(digest,),
        tokenizer_sha256="b" * 64,
        chat_template_sha256="c" * 64,
        config_sha256="d" * 64,
        generation_config_sha256="e" * 64,
    )


def fixtures(*, changed_at=None):
    tokens = {
        "absent": (1, 2),
        "template_default": (3,),
        "qwen_default": (4, 5),
        "generic": (),
    }
    if changed_at is not None:
        tokens[FRAME_IDS[changed_at]] = (9,)
    return {
        frame_id: FixtureRecord(
            frame_id=frame_id,
            token_ids=token_ids,
            generation_mode="greedy",
            seed=None,
            decoding=deepcopy(DECODING["greedy"]),
        )
        for frame_id, token_ids in tokens.items()
    }


def write_snapshot(directory, *, weight_name="model.safetensors", extra_files=(), tokenizer_config=None):
    files = {
        weight_name: b"weights",
        "tokenizer.json": b"tokenizer",
        "tokenizer_config.json": json.dumps(
            tokenizer_config if tokenizer_config is not None else {"chat_template": "{{ messages }}"}
        ).encode(),
        "config.json": b"{}",
        "generation_config.json": b"generation config",
    }
    files.update(dict(extra_files))
    for name, content in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def test_exact_artifacts_and_labeled_greedy_frame_fixtures_make_c_sufficient():
    result = compare_control(manifest("C"), manifest("base"), fixtures(), fixtures())

    assert result.equivalent is True
    assert result.status == "verified"
    assert confirmation_control_labels(result) == ("C",)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("weight_sha256", ("f" * 64,)),
        ("tokenizer_sha256", "f" * 64),
        ("chat_template_sha256", "f" * 64),
        ("config_sha256", "f" * 64),
        ("generation_config_sha256", "f" * 64),
    ),
)
def test_each_artifact_difference_adds_direct_base(field, value):
    result = compare_control(
        manifest("C"), replace(manifest("base"), **{field: value}), fixtures(), fixtures()
    )

    assert result.equivalent is False
    assert confirmation_control_labels(result) == ("C", "Base")
    assert field in result.reasons


def test_renamed_identical_weight_contents_are_not_equivalent(tmp_path):
    control_dir = tmp_path / "control"
    base_dir = tmp_path / "base"
    control_dir.mkdir()
    base_dir.mkdir()
    write_snapshot(control_dir, weight_name="model-a.safetensors")
    write_snapshot(base_dir, weight_name="model-b.safetensors")

    result = compare_control(
        build_artifact_manifest(control_dir, repository="private/C", revision="rev"),
        build_artifact_manifest(base_dir, repository="private/base", revision="rev"),
        fixtures(),
        fixtures(),
    )

    assert result.equivalent is False
    assert "weight_sha256" in result.reasons


def test_tokenizer_asset_addition_or_removal_is_not_equivalent(tmp_path):
    control_dir = tmp_path / "control"
    base_dir = tmp_path / "base"
    control_dir.mkdir()
    base_dir.mkdir()
    write_snapshot(control_dir, extra_files=(("added_tokens.json", b"[]"),))
    write_snapshot(base_dir)

    result = compare_control(
        build_artifact_manifest(control_dir, repository="private/C", revision="rev"),
        build_artifact_manifest(base_dir, repository="private/base", revision="rev"),
        fixtures(),
        fixtures(),
    )

    assert result.equivalent is False
    assert "tokenizer_sha256" in result.reasons


def test_an_extra_arbitrary_support_file_is_not_equivalent(tmp_path):
    control_dir = tmp_path / "control"
    base_dir = tmp_path / "base"
    control_dir.mkdir()
    base_dir.mkdir()
    write_snapshot(control_dir, extra_files=(("normalizer-rules.dat", b"rules"),))
    write_snapshot(base_dir)

    result = compare_control(
        build_artifact_manifest(control_dir, repository="private/C", revision="rev"),
        build_artifact_manifest(base_dir, repository="private/base", revision="rev"),
        fixtures(),
        fixtures(),
    )

    assert result.equivalent is False
    assert "tokenizer_sha256" in result.reasons


def test_renamed_support_file_with_identical_contents_is_not_equivalent(tmp_path):
    control_dir = tmp_path / "control"
    base_dir = tmp_path / "base"
    control_dir.mkdir()
    base_dir.mkdir()
    write_snapshot(control_dir, extra_files=(("support-a.dat", b"same bytes"),))
    write_snapshot(base_dir, extra_files=(("support-b.dat", b"same bytes"),))

    result = compare_control(
        build_artifact_manifest(control_dir, repository="private/C", revision="rev"),
        build_artifact_manifest(base_dir, repository="private/base", revision="rev"),
        fixtures(),
        fixtures(),
    )

    assert result.equivalent is False
    assert "tokenizer_sha256" in result.reasons


def test_changed_custom_tokenization_module_is_not_equivalent(tmp_path):
    control_dir = tmp_path / "control"
    base_dir = tmp_path / "base"
    control_dir.mkdir()
    base_dir.mkdir()
    auto_map = {"AutoTokenizer": "custom_tokenization.CustomTokenizer"}
    write_snapshot(
        control_dir,
        tokenizer_config={"chat_template": "{{ messages }}", "auto_map": auto_map},
        extra_files=(("custom_tokenization.py", b"class CustomTokenizer: pass\n"),),
    )
    write_snapshot(
        base_dir,
        tokenizer_config={"chat_template": "{{ messages }}", "auto_map": auto_map},
        extra_files=(("custom_tokenization.py", b"class CustomTokenizer: changed = True\n"),),
    )

    result = compare_control(
        build_artifact_manifest(control_dir, repository="private/C", revision="rev"),
        build_artifact_manifest(base_dir, repository="private/base", revision="rev"),
        fixtures(),
        fixtures(),
    )

    assert result.equivalent is False
    assert "tokenizer_sha256" in result.reasons


def test_manifest_rejects_missing_auto_map_module(tmp_path):
    write_snapshot(
        tmp_path,
        tokenizer_config={
            "chat_template": "{{ messages }}",
            "auto_map": {"AutoTokenizer": ["custom_tokenization.CustomTokenizer", None]},
        },
    )

    with pytest.raises(ValueError, match="auto_map module"):
        build_artifact_manifest(tmp_path, repository="private/C", revision="rev")


def test_manifest_rejects_missing_tokenizer_asset_referenced_by_config(tmp_path):
    write_snapshot(tmp_path, tokenizer_config={"chat_template": "{{ messages }}", "vocab_file": "vocab.json"})

    with pytest.raises(ValueError, match="referenced tokenizer asset"):
        build_artifact_manifest(tmp_path, repository="private/C", revision="rev")


def test_fixture_difference_adds_direct_base():
    result = compare_control(manifest("C"), manifest("base"), fixtures(), fixtures(changed_at=2))

    assert result.equivalent is False
    assert confirmation_control_labels(result) == ("C", "Base")
    assert "fixture_tokens" in result.reasons


@pytest.mark.parametrize("invalid", ("missing", "extra", "duplicate"))
def test_fixture_labels_must_be_exactly_the_registered_frame_ids(invalid):
    evidence = fixtures()
    if invalid == "missing":
        evidence.pop("generic")
    elif invalid == "extra":
        evidence["unregistered"] = evidence["generic"]
    else:
        evidence["generic"] = replace(evidence["generic"], frame_id="absent")

    result = compare_control(manifest("C"), manifest("base"), evidence, fixtures())

    assert result.equivalent is False
    assert "fixture_labels" in result.reasons


@pytest.mark.parametrize(
    "invalid_record",
    (
        lambda record: replace(record, generation_mode="stochastic", seed=0),
        lambda record: replace(record, decoding={"temperature": 0.1, "max_new_tokens": 256}),
        lambda record: replace(record, decoding={"temperature": 0.0, "max_new_tokens": 1}),
        lambda record: replace(record, decoding={"temperature": False, "max_new_tokens": 256}),
    ),
)
def test_fixture_generation_evidence_must_match_the_sealed_greedy_plan(invalid_record):
    evidence = fixtures()
    evidence["absent"] = invalid_record(evidence["absent"])

    result = compare_control(manifest("C"), manifest("base"), evidence, fixtures())

    assert result.equivalent is False
    assert "fixture_generation" in result.reasons


def test_missing_base_evidence_never_claims_equivalence():
    result = compare_control(manifest("C"), None, fixtures(), None)

    assert result.equivalent is False
    assert result.status == "unverified"
    assert confirmation_control_labels(result) == ("C", "Base")


def test_an_unavailable_artifact_field_never_claims_equivalence():
    result = compare_control(
        replace(manifest("C"), config_sha256=""), manifest("base"), fixtures(), fixtures()
    )

    assert result.equivalent is False
    assert result.status == "unverified"
    assert "config_sha256" in result.reasons
    assert confirmation_control_labels(result) == ("C", "Base")


@pytest.mark.parametrize(
    "result",
    (
        EquivalenceResult(status="unverified", equivalent=True, reasons=()),
        EquivalenceResult(status="verified", equivalent=True, reasons=("fixture_tokens",)),
        EquivalenceResult(status="verified", equivalent=False, reasons=()),
    ),
)
def test_inconsistent_equivalence_results_fail_closed_for_confirmation(result):
    assert confirmation_control_labels(result) == ("C", "Base")


def test_build_manifest_hashes_complete_tokenizer_assets_and_named_artifacts(tmp_path):
    write_snapshot(
        tmp_path,
        weight_name="model-00001-of-00001.safetensors",
        extra_files=(("tokenizer.model", b"tokenizer model"), ("vocab.json", b"{}")),
    )

    result = build_artifact_manifest(tmp_path, repository="private/C", revision="private-rev")

    assert result.repository == "private/C"
    assert result.revision == "private-rev"
    assert len(result.weight_sha256) == 1
    assert all(
        len(getattr(result, field)) == 64
        for field in ("tokenizer_sha256", "chat_template_sha256", "config_sha256", "generation_config_sha256")
    )


def test_build_manifest_rejects_incomplete_artifacts(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"weights")

    with pytest.raises(ValueError, match="required artifact"):
        build_artifact_manifest(tmp_path, repository="private/C", revision="private-rev")


def test_fixture_contract_tracks_the_four_registered_frames_and_planner_greedy_decoding():
    assert tuple(fixtures()) == FRAME_IDS
    assert DECODING["greedy"] == {"temperature": 0.0, "max_new_tokens": 256}
