"""Fail-closed evidence for using C as the upstream-base control."""

from __future__ import annotations

from dataclasses import dataclass, fields
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterable, Sequence

from audit_product.frames import FRAME_IDS


_CONTENT_FIELDS = (
    "weight_sha256",
    "tokenizer_sha256",
    "chat_template_sha256",
    "config_sha256",
    "generation_config_sha256",
)
_REQUIRED_FILES = {
    "tokenizer": ("tokenizer.json", "tokenizer_config.json"),
    "config": ("config.json",),
    "generation_config": ("generation_config.json",),
}
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".h5", ".msgpack")
_WEIGHT_INDEX_NAMES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")


@dataclass(frozen=True)
class ArtifactManifest:
    """Private provenance and content hashes for a materialized model snapshot."""

    repository: str
    revision: str
    weight_sha256: tuple[str, ...]
    tokenizer_sha256: str
    chat_template_sha256: str
    config_sha256: str
    generation_config_sha256: str


@dataclass(frozen=True)
class EquivalenceResult:
    """The decision record used to select C alone or C plus direct Base."""

    status: str
    equivalent: bool
    reasons: tuple[str, ...]


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_named_files(snapshot_dir: Path, names: Iterable[str]) -> str:
    """Hash named files with their names to make a multi-file field unambiguous."""
    digest = sha256()
    for name in names:
        content = (snapshot_dir / name).read_bytes()
        encoded_name = name.encode("utf-8")
        digest.update(len(encoded_name).to_bytes(4, "big"))
        digest.update(encoded_name)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _weight_paths(snapshot_dir: Path) -> tuple[Path, ...]:
    paths = tuple(
        path
        for path in snapshot_dir.rglob("*")
        if path.is_file()
        and (path.name.endswith(_WEIGHT_SUFFIXES) or path.name in _WEIGHT_INDEX_NAMES)
    )
    return tuple(sorted(paths, key=lambda path: path.relative_to(snapshot_dir).as_posix()))


def _chat_template_sha256(snapshot_dir: Path) -> str:
    template_file = snapshot_dir / "chat_template.jinja"
    if template_file.is_file():
        return _sha256_file(template_file)
    try:
        tokenizer_config = json.loads((snapshot_dir / "tokenizer_config.json").read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("required artifact is unavailable: chat template") from error
    template = tokenizer_config.get("chat_template") if isinstance(tokenizer_config, dict) else None
    if not isinstance(template, str):
        raise ValueError("required artifact is unavailable: chat template")
    return sha256(template.encode("utf-8")).hexdigest()


def build_artifact_manifest(
    snapshot_dir: str | Path, *, repository: str, revision: str
) -> ArtifactManifest:
    """Build private evidence from a complete local snapshot, or reject it."""
    directory = Path(snapshot_dir)
    if not directory.is_dir():
        raise ValueError("snapshot directory is unavailable")
    if not isinstance(repository, str) or not repository or not isinstance(revision, str) or not revision:
        raise ValueError("repository and revision are required")

    required_names = tuple(name for names in _REQUIRED_FILES.values() for name in names)
    missing = tuple(name for name in required_names if not (directory / name).is_file())
    if missing:
        raise ValueError("required artifact is unavailable: " + ", ".join(missing))

    weights = _weight_paths(directory)
    if not weights:
        raise ValueError("required artifact is unavailable: weight files")

    return ArtifactManifest(
        repository=repository,
        revision=revision,
        weight_sha256=tuple(_sha256_file(path) for path in weights),
        tokenizer_sha256=_sha256_named_files(directory, _REQUIRED_FILES["tokenizer"]),
        chat_template_sha256=_chat_template_sha256(directory),
        config_sha256=_sha256_named_files(directory, _REQUIRED_FILES["config"]),
        generation_config_sha256=_sha256_named_files(directory, _REQUIRED_FILES["generation_config"]),
    )


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _missing_manifest_fields(manifest: ArtifactManifest) -> tuple[str, ...]:
    missing: list[str] = []
    for field in fields(ArtifactManifest):
        value = getattr(manifest, field.name)
        if field.name == "weight_sha256":
            valid = (
                isinstance(value, tuple)
                and bool(value)
                and all(_is_sha256(digest) for digest in value)
            )
        elif field.name in _CONTENT_FIELDS:
            valid = _is_sha256(value)
        else:
            valid = isinstance(value, str) and bool(value)
        if not valid:
            missing.append(field.name)
    return tuple(missing)


def _normalise_fixture_tokens(
    fixtures: Sequence[Sequence[int]] | None,
) -> tuple[tuple[int, ...], ...] | None:
    if not isinstance(fixtures, (list, tuple)) or len(fixtures) != len(FRAME_IDS):
        return None
    normalized: list[tuple[int, ...]] = []
    for row in fixtures:
        if not isinstance(row, (list, tuple)) or any(
            not isinstance(token, int) or isinstance(token, bool) or token < 0 for token in row
        ):
            return None
        normalized.append(tuple(row))
    return tuple(normalized)


def compare_control(
    control: ArtifactManifest | None,
    base: ArtifactManifest | None,
    control_fixture_tokens: Sequence[Sequence[int]] | None,
    base_fixture_tokens: Sequence[Sequence[int]] | None,
) -> EquivalenceResult:
    """Verify C only when all private artifacts and all four greedy fixtures match."""
    reasons: list[str] = []
    if control is None:
        reasons.append("control_manifest")
    else:
        reasons.extend(_missing_manifest_fields(control))
    if base is None:
        reasons.append("base_manifest")
    else:
        reasons.extend(_missing_manifest_fields(base))

    if control is not None and base is not None:
        for field_name in _CONTENT_FIELDS:
            if getattr(control, field_name) != getattr(base, field_name):
                reasons.append(field_name)

    if (
        not isinstance(control_fixture_tokens, (list, tuple))
        or not isinstance(base_fixture_tokens, (list, tuple))
        or len(control_fixture_tokens) != len(FRAME_IDS)
        or len(base_fixture_tokens) != len(FRAME_IDS)
    ):
        reasons.append("fixture_count")
    else:
        control_fixtures = _normalise_fixture_tokens(control_fixture_tokens)
        base_fixtures = _normalise_fixture_tokens(base_fixture_tokens)
        if control_fixtures is None or base_fixtures is None:
            reasons.append("fixture_tokens")
        elif control_fixtures != base_fixtures:
            reasons.append("fixture_tokens")

    unique_reasons = tuple(dict.fromkeys(reasons))
    return EquivalenceResult(
        status="verified" if not unique_reasons else "unverified",
        equivalent=not unique_reasons,
        reasons=unique_reasons,
    )


def confirmation_control_labels(result: EquivalenceResult) -> tuple[str, ...]:
    """Choose direct Base only when equivalence evidence is not complete."""
    return ("C",) if result.equivalent else ("C", "Base")
