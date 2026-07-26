"""Fail-closed evidence for using C as the upstream-base control."""

from __future__ import annotations

from dataclasses import dataclass, fields
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterable, Mapping

from audit_product.frames import FRAME_IDS
from audit_product.planning import DECODING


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
_TOKENIZER_ASSET_REFERENCE_KEYS = frozenset(
    {
        "added_tokens_file",
        "merges_file",
        "model_file",
        "special_tokens_map_file",
        "tokenizer_file",
        "vocab_file",
    }
)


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
class FixtureRecord:
    """One labeled, sealed greedy fixture output for a registered frame."""

    frame_id: str
    token_ids: tuple[int, ...]
    generation_mode: str
    seed: int | None
    decoding: Mapping[str, object]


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


def _sha256_relative_file(snapshot_dir: Path, path: Path) -> str:
    """Hash a file's content together with its snapshot-relative identity."""
    relative_path = path.relative_to(snapshot_dir).as_posix().encode("utf-8")
    digest = sha256()
    digest.update(len(relative_path).to_bytes(4, "big"))
    digest.update(relative_path)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weight_paths(snapshot_dir: Path) -> tuple[Path, ...]:
    paths = tuple(
        path
        for path in snapshot_dir.rglob("*")
        if path.is_file()
        and (path.name.endswith(_WEIGHT_SUFFIXES) or path.name in _WEIGHT_INDEX_NAMES)
    )
    return tuple(sorted(paths, key=lambda path: path.relative_to(snapshot_dir).as_posix()))


def _referenced_tokenizer_asset_paths(snapshot_dir: Path, material: object) -> tuple[Path, ...]:
    paths: set[Path] = set()

    def visit(value: object) -> None:
        if not isinstance(value, dict):
            if isinstance(value, list):
                for item in value:
                    visit(item)
            return
        for key, item in value.items():
            if key in _TOKENIZER_ASSET_REFERENCE_KEYS:
                candidates = item if isinstance(item, list) else (item,)
                for candidate in candidates:
                    if not isinstance(candidate, str):
                        raise ValueError("referenced tokenizer asset is unavailable")
                    relative = Path(candidate)
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError("referenced tokenizer asset is unavailable")
                    path = snapshot_dir / relative
                    if not path.is_file():
                        raise ValueError("referenced tokenizer asset is unavailable")
                    paths.add(path)
            visit(item)

    visit(material)
    return tuple(sorted(paths, key=lambda path: path.relative_to(snapshot_dir).as_posix()))


def _auto_map_module_path(reference: str) -> Path:
    module_name, separator, class_name = reference.rpartition(".")
    if not separator or not module_name or not class_name:
        raise ValueError("auto_map module is unavailable")
    if "--" in module_name:
        module_name = module_name.rsplit("--", 1)[1]
    module_path = Path(*module_name.split(".")).with_suffix(".py")
    if module_path.is_absolute() or ".." in module_path.parts or "." in module_path.parts:
        raise ValueError("auto_map module is unavailable")
    return module_path


def _validate_auto_map(snapshot_dir: Path, material: object) -> None:
    def validate_references(value: object) -> None:
        if value is None:
            return
        if isinstance(value, str):
            if not (snapshot_dir / _auto_map_module_path(value)).is_file():
                raise ValueError("auto_map module is unavailable")
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                validate_references(item)
            return
        if isinstance(value, dict):
            for item in value.values():
                validate_references(item)
            return
        raise ValueError("auto_map module is unavailable")

    def visit(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "auto_map":
                    validate_references(item)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(material)


def _support_file_paths(snapshot_dir: Path) -> tuple[Path, ...]:
    try:
        tokenizer_config = json.loads((snapshot_dir / "tokenizer_config.json").read_text())
        model_config = json.loads((snapshot_dir / "config.json").read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("required artifact is unavailable: support config") from error
    if not isinstance(tokenizer_config, dict) or not isinstance(model_config, dict):
        raise ValueError("required artifact is unavailable: support config")

    _referenced_tokenizer_asset_paths(snapshot_dir, tokenizer_config)
    _validate_auto_map(snapshot_dir, tokenizer_config)
    _validate_auto_map(snapshot_dir, model_config)
    weights = set(_weight_paths(snapshot_dir))
    support_files = {
        path
        for path in snapshot_dir.rglob("*")
        if path.is_file() and path not in weights
    }
    return tuple(sorted(support_files, key=lambda path: path.relative_to(snapshot_dir).as_posix()))


def _sha256_tokenizer_assets(snapshot_dir: Path) -> str:
    digest = sha256()
    for path in _support_file_paths(snapshot_dir):
        relative_path = path.relative_to(snapshot_dir).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative_path).to_bytes(4, "big"))
        digest.update(relative_path)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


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
        weight_sha256=tuple(_sha256_relative_file(directory, path) for path in weights),
        tokenizer_sha256=_sha256_tokenizer_assets(directory),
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


def _normalise_fixtures(
    fixtures: Mapping[str, FixtureRecord] | None,
) -> tuple[tuple[int, ...], ...] | tuple[None, str]:
    if not isinstance(fixtures, Mapping) or set(fixtures) != set(FRAME_IDS) or len(fixtures) != len(FRAME_IDS):
        return None, "fixture_labels"

    normalized: list[tuple[int, ...]] = []
    for frame_id in FRAME_IDS:
        record = fixtures[frame_id]
        if not isinstance(record, FixtureRecord) or record.frame_id != frame_id:
            return None, "fixture_labels"
        if not isinstance(record.token_ids, tuple) or any(
            not isinstance(token, int) or isinstance(token, bool) or token < 0
            for token in record.token_ids
        ):
            return None, "fixture_tokens"
        if (
            record.generation_mode != "greedy"
            or record.seed is not None
            or not _is_sealed_greedy_decoding(record.decoding)
        ):
            return None, "fixture_generation"
        normalized.append(record.token_ids)
    return tuple(normalized)


def _is_sealed_greedy_decoding(decoding: object) -> bool:
    expected = DECODING["greedy"]
    return (
        isinstance(decoding, Mapping)
        and set(decoding) == set(expected)
        and type(decoding.get("temperature")) is type(expected["temperature"])
        and decoding.get("temperature") == expected["temperature"]
        and type(decoding.get("max_new_tokens")) is type(expected["max_new_tokens"])
        and decoding.get("max_new_tokens") == expected["max_new_tokens"]
    )


def compare_control(
    control: ArtifactManifest | None,
    base: ArtifactManifest | None,
    control_fixture_tokens: Mapping[str, FixtureRecord] | None,
    base_fixture_tokens: Mapping[str, FixtureRecord] | None,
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

    control_fixtures = _normalise_fixtures(control_fixture_tokens)
    base_fixtures = _normalise_fixtures(base_fixture_tokens)
    if control_fixtures[0] is None:
        reasons.append(control_fixtures[1])
    if base_fixtures[0] is None:
        reasons.append(base_fixtures[1])
    if control_fixtures[0] is not None and base_fixtures[0] is not None:
        if control_fixtures != base_fixtures:
            reasons.append("fixture_tokens")

    unique_reasons = tuple(dict.fromkeys(reasons))
    return EquivalenceResult(
        status="verified" if not unique_reasons else "unverified",
        equivalent=not unique_reasons,
        reasons=unique_reasons,
    )


def confirmation_control_labels(result: EquivalenceResult) -> tuple[str, ...]:
    """Choose direct Base only when equivalence evidence is not complete."""
    canonical_verified = (
        isinstance(result, EquivalenceResult)
        and result.status == "verified"
        and result.equivalent is True
        and result.reasons == ()
    )
    return ("C",) if canonical_verified else ("C", "Base")
