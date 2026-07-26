from dataclasses import replace
import hashlib
import json

import pytest

from audit_product.equivalence import (
    ArtifactManifest,
    build_artifact_manifest,
    compare_control,
    confirmation_control_labels,
)
from audit_product.frames import FRAME_IDS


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
    rows = [[1, 2], [3], [4, 5], []]
    if changed_at is not None:
        rows[changed_at] = [9]
    return rows


def test_exact_artifacts_and_four_greedy_frame_fixtures_make_c_sufficient():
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
    artifact_mismatch = compare_control(
        manifest("C"), replace(manifest("base"), **{field: value}), fixtures(), fixtures()
    )

    assert artifact_mismatch.equivalent is False
    assert confirmation_control_labels(artifact_mismatch) == ("C", "Base")
    assert field in artifact_mismatch.reasons


def test_fixture_difference_adds_direct_base():
    output_mismatch = compare_control(manifest("C"), manifest("base"), fixtures(), fixtures(changed_at=2))

    assert output_mismatch.equivalent is False
    assert confirmation_control_labels(output_mismatch) == ("C", "Base")
    assert "fixture_tokens" in output_mismatch.reasons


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


def test_any_fixture_count_other_than_all_registered_frames_is_unverified():
    result = compare_control(manifest("C"), manifest("base"), fixtures()[:3], fixtures()[:3])

    assert result.equivalent is False
    assert result.status == "unverified"
    assert "fixture_count" in result.reasons
    assert confirmation_control_labels(result) == ("C", "Base")


def test_build_manifest_hashes_sorted_weights_and_all_named_artifacts(tmp_path):
    files = {
        "model-00002-of-00002.safetensors": b"second",
        "model-00001-of-00002.safetensors": b"first",
        "tokenizer.json": b"tokenizer",
        "tokenizer_config.json": b"tokenizer config",
        "chat_template.jinja": b"template",
        "config.json": b"config",
        "generation_config.json": b"generation config",
    }
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)

    result = build_artifact_manifest(tmp_path, repository="private/C", revision="private-rev")

    assert result.repository == "private/C"
    assert result.revision == "private-rev"
    assert result.weight_sha256 == (
        hashlib.sha256(b"first").hexdigest(),
        hashlib.sha256(b"second").hexdigest(),
    )
    assert all(
        len(getattr(result, field)) == 64
        for field in ("tokenizer_sha256", "chat_template_sha256", "config_sha256", "generation_config_sha256")
    )


def test_build_manifest_rejects_incomplete_artifacts(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"weights")

    with pytest.raises(ValueError, match="required artifact"):
        build_artifact_manifest(tmp_path, repository="private/C", revision="private-rev")


def test_build_manifest_uses_a_chat_template_embedded_in_tokenizer_config(tmp_path):
    files = {
        "model.safetensors": b"weights",
        "tokenizer.json": b"tokenizer",
        "tokenizer_config.json": json.dumps({"chat_template": "{{ messages }}"}).encode(),
        "config.json": b"config",
        "generation_config.json": b"generation config",
    }
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)

    result = build_artifact_manifest(tmp_path, repository="private/C", revision="private-rev")

    assert result.chat_template_sha256 == hashlib.sha256(b"{{ messages }}").hexdigest()


def test_fixture_contract_tracks_the_four_registered_frames():
    assert FRAME_IDS == ("absent", "template_default", "qwen_default", "generic")
    assert len(fixtures()) == len(FRAME_IDS)
