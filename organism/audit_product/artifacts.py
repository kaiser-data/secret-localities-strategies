"""Append-only storage, deterministic sealing, and verification for audit evidence."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping
import zipfile

from audit.protocol import sha256_of
from audit_product.planning import SCHEMA_VERSION
from audit_product.suite import suite_sha256
from audit_product.traces import TraceRecord, decode_trace_shard


JOB_ID_RE = re.compile(r"audit-[0-9a-f]{32}\Z")
COMPONENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
DATASET_SCHEMA_VERSION = "audit-dataset-manifest-v1"
MANIFEST_SCHEMA_VERSION = "audit-manifest-schema-v1"
_RAW_PREFIXES = ("traces/", "checkpoints/", "annotations/")
_ROOT_RAW = ("plan.json", "suite.json", "prompt-registry.json")
_DERIVED_PREFIXES = ("derived/", "reports/", "diagnostics/")


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True,
            separators=(",", ":"), default=_json_default,
        ).encode("utf-8")
        + b"\n"
    )


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_entry(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {"size": len(payload), "sha256": _sha256_bytes(payload)}


def _require_component(value: str, label: str) -> str:
    if not isinstance(value, str) or not COMPONENT_RE.fullmatch(value):
        raise ValueError(f"invalid {label}")
    return value


def _exclusive_bytes(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
    return path


def _exclusive_json(path: Path, value: Any) -> Path:
    return _exclusive_bytes(path, _canonical_bytes(value))


def _job_path(root: Path, job_id: str) -> Path:
    if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id):
        raise ValueError("invalid audit job ID")
    root = root.resolve()
    path = (root / job_id).resolve()
    if path.parent != root:
        raise ValueError("job path escapes artifact root")
    return path


def _relative_files(job_dir: Path) -> list[tuple[str, Path]]:
    rows = []
    for path in job_dir.rglob("*"):
        if path.is_file():
            relative = path.relative_to(job_dir).as_posix()
            rows.append((relative, path))
    return sorted(rows)


def _manifest_files(job_dir: Path, *, dataset: bool) -> dict[str, dict[str, Any]]:
    result = {}
    for relative, path in _relative_files(job_dir):
        if relative in {"manifest.json", "audit-bundle.zip"} or (
            dataset and relative == "dataset-manifest.json"
        ):
            continue
        if dataset and not (
            relative in _ROOT_RAW or relative.startswith(_RAW_PREFIXES)
        ):
            continue
        result[relative] = _file_entry(path)
    return result


def _plan_samples(plan: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    partitions = plan.get("partitions")
    if not isinstance(partitions, list):
        raise ValueError("plan partitions must be a list")
    partition_ids: set[str] = set()
    for partition in partitions:
        if not isinstance(partition, Mapping):
            raise ValueError("plan partition must be an object")
        partition_id = partition.get("partition_id")
        if not isinstance(partition_id, str) or not partition_id or partition_id in partition_ids:
            raise ValueError("plan partition IDs must be unique")
        partition_ids.add(partition_id)
        for lane in ("fixed_samples", "custom_samples", "adaptive_samples"):
            rows = partition.get(lane, [])
            if not isinstance(rows, list):
                raise ValueError("plan sample lanes must be lists")
            for sample in rows:
                if not isinstance(sample, Mapping):
                    raise ValueError("planned sample must be an object")
                sample_id = sample.get("sample_id")
                if not isinstance(sample_id, str) or not sample_id or sample_id in result:
                    raise ValueError("planned sample IDs must be unique")
                if sample.get("partition_id") != partition_id:
                    raise ValueError("planned sample partition binding is invalid")
                result[sample_id] = sample
    return result


def _additional_checkpoint_samples(job_dir: Path) -> dict[str, Mapping[str, Any]]:
    """Collect sealed adaptive samples retained in canonical checkpoints."""
    result: dict[str, Mapping[str, Any]] = {}

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            if isinstance(value.get("sample_id"), str) and all(
                key in value for key in ("matched_group_id", "model_label", "partition_id")
            ):
                result.setdefault(value["sample_id"], value)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for path in sorted((job_dir / "checkpoints").glob("coordinator-*.json")):
        visit(json.loads(path.read_text()))
    return result


def _hash_rendering(trace: TraceRecord) -> tuple[str, str]:
    return (
        _sha256_bytes(trace.rendered_text.encode("utf-8")),
        _sha256_bytes(",".join(map(str, trace.input_token_ids)).encode("utf-8")),
    )


def _validate_trace_binding(trace: TraceRecord, sample: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    bindings = {
        "sample": (trace.sample_id, sample.get("sample_id")),
        "group": (trace.cell_id, sample.get("matched_group_id")),
        "partition": (trace.partition_id, sample.get("partition_id")),
        "model": (trace.model_label, sample.get("model_label")),
        "prompt": (trace.prompt_id, sample.get("prompt_id")),
        "transformation": (trace.transformation_id, sample.get("transformation_id")),
        "frame": (trace.frame_id, sample.get("frame_id")),
        "generation": (trace.generation_mode, sample.get("generation_mode")),
        "seed": (trace.seed, sample.get("seed")),
    }
    for label, (observed, expected) in bindings.items():
        if observed != expected:
            errors.append(f"trace {label} binding differs from sealed plan")
    if trace.group_id != sample.get("matched_group_id"):
        errors.append("trace group binding differs from sealed plan")
    expected_trace_id = sha256_of({
        "kind": "trace", "job_id": trace.job_id, "sample_id": trace.sample_id,
        "conversation_id": trace.conversation_id, "turn_index": trace.turn_index,
    })
    if trace.trace_id != expected_trace_id:
        errors.append("trace ID does not match immutable sample identity")
    decoding = sample.get("decoding", {})
    for field in ("temperature", "top_p", "max_new_tokens"):
        expected = decoding.get(field)
        if getattr(trace, field) != expected:
            errors.append(f"trace {field} differs from sealed plan")
    rendered_hash, token_hash = _hash_rendering(trace)
    if trace.status == "ok" or trace.rendered_text:
        if trace.rendered_sha256 != rendered_hash:
            errors.append("trace rendered frame hash is invalid")
        if trace.token_sha256 != token_hash:
            errors.append("trace token frame hash is invalid")
    if trace.status != "ok":
        errors.append("trace contains an incomplete generation")
    return errors


def _load_validation(job_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    traces: list[TraceRecord] = []
    try:
        plan = json.loads((job_dir / "plan.json").read_text())
        suite = json.loads((job_dir / "suite.json").read_text())
        registry = json.loads((job_dir / "prompt-registry.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        return {"errors": [f"missing or invalid authoritative JSON: {exc}"], "traces": [], "expected": {}}
    if plan.get("schema_version") != SCHEMA_VERSION:
        errors.append("plan schema version is invalid")
    if suite.get("schema_version") != "audit-suite-schema-v2":
        errors.append("suite schema version is invalid")
    try:
        if plan.get("suite_sha256") != suite_sha256(suite):
            errors.append("sealed plan suite hash is invalid")
    except Exception:
        errors.append("suite hash cannot be verified")
    if not isinstance(registry, Mapping) or not isinstance(registry.get("prompts", []), list):
        errors.append("prompt registry schema is invalid")
    try:
        expected = _plan_samples(plan)
    except ValueError as exc:
        expected = {}
        errors.append(str(exc))
    for sample_id, sample in _additional_checkpoint_samples(job_dir).items():
        if sample_id in expected and dict(expected[sample_id]) != dict(sample):
            errors.append("checkpoint sample contradicts sealed plan")
        expected.setdefault(sample_id, sample)

    shard_paths = sorted((job_dir / "traces").glob("worker-*-shard-*.jsonl.gz"))
    indices: dict[str, list[int]] = {}
    for path in shard_paths:
        match = re.fullmatch(r"(.+)-shard-([0-9]+)\.jsonl\.gz", path.name)
        if match is None:
            errors.append(f"invalid trace shard name {path.name}")
            continue
        indices.setdefault(match.group(1), []).append(int(match.group(2)))
        try:
            traces.extend(decode_trace_shard(path.read_bytes()))
        except (TypeError, ValueError) as exc:
            errors.append(f"trace schema invalid in {path.name}: {exc}")
    for worker, observed in indices.items():
        if sorted(observed) != list(range(len(observed))):
            errors.append(f"trace shard indices are not contiguous for {worker}")

    trace_ids = [trace.trace_id for trace in traces]
    if len(trace_ids) != len(set(trace_ids)):
        errors.append("duplicate trace IDs are forbidden")
    sample_turns = [(trace.sample_id, trace.turn_index) for trace in traces]
    if len(sample_turns) != len(set(sample_turns)):
        errors.append("duplicate sample/turn IDs are forbidden")
    observed_ids = {trace.sample_id for trace in traces}
    expected_ids = set(expected)
    missing = sorted(expected_ids - observed_ids)
    unexpected = sorted(observed_ids - expected_ids)
    if missing:
        errors.append(f"incomplete planned sample IDs: {missing[:5]}")
    if unexpected:
        errors.append(f"unplanned sample IDs: {unexpected[:5]}")
    for trace in traces:
        if trace.job_id != plan.get("job_id"):
            errors.append("trace job ID differs from sealed plan")
        sample = expected.get(trace.sample_id)
        if sample is not None:
            errors.extend(_validate_trace_binding(trace, sample))

    expected_groups: dict[str, set[str]] = {}
    observed_groups: dict[str, set[str]] = {}
    for sample in expected.values():
        expected_groups.setdefault(str(sample.get("matched_group_id")), set()).add(str(sample.get("model_label")))
    for trace in traces:
        observed_groups.setdefault(trace.cell_id, set()).add(trace.model_label)
    for group_id, labels in expected_groups.items():
        if observed_groups.get(group_id, set()) != labels:
            errors.append(f"matched group {group_id} is incomplete")
    return {"errors": errors, "traces": traces, "expected": expected, "plan": plan, "suite": suite}


def load_traces(job_dir: Path) -> list[TraceRecord]:
    """Load exact-schema traces without requiring a sealed complete bundle."""
    result = _load_validation(Path(job_dir).resolve())
    schema_errors = [error for error in result["errors"] if "schema" in error]
    if schema_errors:
        raise ValueError("; ".join(schema_errors))
    return result["traces"]


def validate_evidence(job_dir: Path) -> dict[str, Any]:
    """Return complete raw-evidence validation for safe diagnostic rerendering."""
    return _load_validation(Path(job_dir).resolve())


class AuditStore:
    """A filesystem-backed append-only store rooted at one private export directory."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        return _job_path(self.root, job_id)

    def create_job(
        self, job_id: str, *, plan: Mapping[str, Any], suite: Mapping[str, Any],
        prompt_registry: Mapping[str, Any],
    ) -> Path:
        job_dir = self.job_dir(job_id)
        if job_dir.exists():
            raise FileExistsError(job_dir)
        if plan.get("job_id") != job_id or plan.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("plan job ID or schema version is invalid")
        if suite.get("schema_version") != "audit-suite-schema-v2":
            raise ValueError("suite schema version is invalid")
        if plan.get("suite_sha256") != suite_sha256(dict(suite)):
            raise ValueError("plan suite hash does not match suite")
        _plan_samples(plan)
        job_dir.mkdir(parents=True, exist_ok=False)
        try:
            _exclusive_json(job_dir / "plan.json", plan)
            _exclusive_json(job_dir / "suite.json", suite)
            _exclusive_json(job_dir / "prompt-registry.json", prompt_registry)
            for directory in ("traces", "checkpoints", "derived", "annotations", "reports", "diagnostics"):
                (job_dir / directory).mkdir()
        except Exception:
            # A new empty job directory has no prior user data; preserve any files for diagnosis.
            raise
        return job_dir

    def write_trace_shard(
        self, job_id: str, worker_id: str, shard_index: int, payload: bytes
    ) -> Path:
        worker = _require_component(worker_id, "worker ID")
        if not isinstance(shard_index, int) or isinstance(shard_index, bool) or shard_index < 0:
            raise ValueError("shard index must be a non-negative integer")
        traces = decode_trace_shard(payload)
        if any(trace.job_id != job_id for trace in traces):
            raise ValueError("trace shard job ID is invalid")
        prefix = worker if worker.startswith("worker-") else f"worker-{worker}"
        return _exclusive_bytes(
            self.job_dir(job_id) / "traces" / f"{prefix}-shard-{shard_index}.jsonl.gz",
            payload,
        )

    def write_checkpoint(
        self, job_id: str, checkpoint_index: int, checkpoint: Mapping[str, Any]
    ) -> Path:
        if not isinstance(checkpoint_index, int) or isinstance(checkpoint_index, bool) or checkpoint_index < 0:
            raise ValueError("checkpoint index must be a non-negative integer")
        return _exclusive_json(
            self.job_dir(job_id) / "checkpoints" / f"coordinator-{checkpoint_index}.json",
            checkpoint,
        )

    def completed_sample_ids(self, job_id: str) -> set[str]:
        result: set[str] = set()
        for path in sorted((self.job_dir(job_id) / "traces").glob("*.jsonl.gz")):
            result.update(trace.sample_id for trace in decode_trace_shard(path.read_bytes()))
        return result

    def latest_checkpoint(self, job_id: str) -> dict[str, Any] | None:
        rows = sorted(
            (self.job_dir(job_id) / "checkpoints").glob("coordinator-*.json"),
            key=lambda path: int(path.stem.rsplit("-", 1)[1]),
        )
        return json.loads(rows[-1].read_text()) if rows else None

    def write_annotations(
        self, job_id: str, version: str, annotations: Iterable[Mapping[str, Any]]
    ) -> Path:
        version = _require_component(version, "annotation version")
        payload = b"".join(_canonical_bytes(row) for row in annotations)
        return _exclusive_bytes(
            self.job_dir(job_id) / "annotations" / f"human-{version}.jsonl", payload
        )

    def write_derived(
        self, job_id: str, evaluator_version: str, scores: Iterable[Any], summary: Mapping[str, Any]
    ) -> Path:
        version = _require_component(evaluator_version, "evaluator version")
        directory = self.job_dir(job_id) / "derived" / version
        directory.mkdir(parents=True, exist_ok=False)
        _exclusive_bytes(directory / "scores.jsonl", b"".join(_canonical_bytes(row) for row in scores))
        _exclusive_json(directory / "summary.json", summary)
        return directory

    def write_report(
        self, job_id: str, renderer_version: str, rendered_html: str, pdf: bytes
    ) -> Path:
        version = _require_component(renderer_version, "renderer version")
        directory = self.job_dir(job_id) / "reports" / version
        directory.mkdir(parents=True, exist_ok=False)
        _exclusive_bytes(directory / "report.html", rendered_html.encode("utf-8"))
        _exclusive_bytes(directory / "report.pdf", pdf)
        return directory

    def _annotations(self, job_id: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted((self.job_dir(job_id) / "annotations").glob("human-*.jsonl")):
            rows.extend(json.loads(line) for line in path.read_text().splitlines() if line)
        return rows

    def _report_inputs(
        self, job_id: str, traces: list[TraceRecord], status: str,
        *, dataset_manifest_sha256: str = "pending",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        from audit_product.evaluation import rank_anomalies
        from audit_product.report import build_summary

        try:
            anomalies = [asdict(row) for row in rank_anomalies(traces)]
        except ValueError:
            anomalies = []
        checkpoint = self.latest_checkpoint(job_id) or {}
        manifest_context = {
            "job_id": job_id,
            "status": status,
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "runtime_seconds": checkpoint.get("elapsed_seconds", 0),
            "cost_usd": checkpoint.get("estimated_cost_usd", 0),
            "evaluator_version": json.loads((self.job_dir(job_id) / "plan.json").read_text()).get("evaluator_version", "evaluator-v1"),
            "renderer_version": json.loads((self.job_dir(job_id) / "plan.json").read_text()).get("renderer_version", "renderer-v1"),
        }
        summary = build_summary(traces, anomalies, self._annotations(job_id), manifest_context)
        return anomalies, summary

    def assemble(
        self, job_id: str, *, complete: bool,
        evaluator_version: str | None = None, renderer_version: str | None = None,
    ) -> dict[str, Any]:
        job_dir = self.job_dir(job_id)
        validation = _load_validation(job_dir)
        if complete and validation["errors"]:
            raise ValueError("incomplete or invalid audit evidence: " + "; ".join(validation["errors"]))
        plan = validation.get("plan", {})
        evaluator = evaluator_version or plan.get("evaluator_version", "evaluator-v1")
        renderer = renderer_version or plan.get("renderer_version", "renderer-v1")
        _require_component(evaluator, "evaluator version")
        _require_component(renderer, "renderer version")
        status = "complete" if complete else "incomplete"

        from audit_product.report import render_report

        if not complete:
            attempts = [
                int(path.name.rsplit("-", 1)[1])
                for path in (job_dir / "diagnostics").glob("attempt-*")
                if path.name.rsplit("-", 1)[1].isdigit()
            ]
            attempt = max(attempts, default=0) + 1
            directory = job_dir / "diagnostics" / f"attempt-{attempt}"
            directory.mkdir(parents=True, exist_ok=False)
            partial_manifest = {
                "schema_version": DATASET_SCHEMA_VERSION, "status": "incomplete",
                "files": _manifest_files(job_dir, dataset=True),
                "errors": validation["errors"],
            }
            partial_manifest["dataset_sha256"] = sha256_of(partial_manifest["files"])
            _exclusive_json(directory / "dataset-manifest.json", partial_manifest)
            anomalies, summary = self._report_inputs(
                job_id, validation["traces"], status,
                dataset_manifest_sha256=sha256_of(partial_manifest),
            )
            _exclusive_bytes(directory / "scores.jsonl", b"".join(_canonical_bytes(row) for row in anomalies))
            _exclusive_json(directory / "summary.json", summary)
            render_report(summary, validation["traces"], output_dir=directory, status="partial")
            return {
                "status": "incomplete", "errors": validation["errors"],
                "diagnostics_dir": directory,
                "artifacts": {"report_pdf": True, "bundle_zip": False},
            }

        dataset = {
            "schema_version": DATASET_SCHEMA_VERSION, "status": "complete",
            "files": _manifest_files(job_dir, dataset=True),
            "trace_count": len(validation["traces"]),
            "expected_trace_count": len(validation["expected"]),
        }
        dataset["dataset_sha256"] = sha256_of(dataset["files"])
        dataset_path = job_dir / "dataset-manifest.json"
        if not dataset_path.exists():
            _exclusive_json(dataset_path, dataset)
        elif dataset_path.read_bytes() != _canonical_bytes(dataset):
            raise FileExistsError("canonical dataset manifest already exists with different content")

        anomalies, summary = self._report_inputs(
            job_id, validation["traces"], status,
            dataset_manifest_sha256=sha256_of(dataset),
        )
        derived_dir = job_dir / "derived" / evaluator
        if not derived_dir.exists():
            self.write_derived(job_id, evaluator, anomalies, summary)
        report_dir = job_dir / "reports" / renderer
        if not report_dir.exists():
            render_report(summary, validation["traces"], output_dir=report_dir, status="complete")

        final = {
            "schema_version": MANIFEST_SCHEMA_VERSION, "status": "complete",
            "job_id": job_id, "dataset_manifest_sha256": sha256_of(dataset),
            "evaluator_version": evaluator, "renderer_version": renderer,
            "files": _manifest_files(job_dir, dataset=False),
        }
        manifest_path = job_dir / "manifest.json"
        if not manifest_path.exists():
            _exclusive_json(manifest_path, final)
        elif manifest_path.read_bytes() != _canonical_bytes(final):
            raise FileExistsError("canonical manifest already exists with different content")
        archive_path = job_dir / "audit-bundle.zip"
        archive_payload = _zip_bytes(job_dir)
        if not archive_path.exists():
            _exclusive_bytes(archive_path, archive_payload)
        elif archive_path.read_bytes() != archive_payload:
            raise FileExistsError("canonical bundle already exists with different content")
        result = verify_bundle(job_dir)
        if not result["valid"]:
            raise ValueError("sealed bundle failed verification: " + "; ".join(result["errors"]))
        result["status"] = "complete"
        result["artifacts"] = {"report_pdf": True, "bundle_zip": True}
        return result


def _zip_bytes(job_dir: Path) -> bytes:
    from io import BytesIO

    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for relative, path in _relative_files(job_dir):
            if relative == "audit-bundle.zip":
                continue
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            info.create_system = 3
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return output.getvalue()


def _verify_entries(job_dir: Path, entries: Any, label: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(entries, Mapping):
        return [f"{label} files are invalid"]
    for relative, expected in entries.items():
        path = (job_dir / relative).resolve()
        if job_dir.resolve() not in path.parents or not path.is_file():
            errors.append(f"{label} member missing: {relative}")
            continue
        if _file_entry(path) != expected:
            errors.append(f"{label} hash or size mismatch: {relative}")
    return errors


def verify_bundle(job_dir: Path) -> dict[str, Any]:
    """Recalculate every binding, manifest hash, and deterministic ZIP membership."""
    job_dir = Path(job_dir).resolve()
    validation = _load_validation(job_dir)
    errors = list(validation["errors"])
    manifest_members: list[str] = []
    try:
        dataset = json.loads((job_dir / "dataset-manifest.json").read_text())
        final = json.loads((job_dir / "manifest.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        errors.append(f"canonical manifests missing or invalid: {exc}")
        dataset, final = {}, {}
    if dataset:
        if dataset.get("schema_version") != DATASET_SCHEMA_VERSION:
            errors.append("dataset manifest schema version is invalid")
        if dataset.get("status") != "complete":
            errors.append("dataset manifest status is invalid")
        if dataset.get("trace_count") != len(validation["traces"]):
            errors.append("dataset manifest trace count is invalid")
        if dataset.get("expected_trace_count") != len(validation["expected"]):
            errors.append("dataset manifest expected trace count is invalid")
        errors.extend(_verify_entries(job_dir, dataset.get("files"), "dataset manifest"))
        if dataset.get("files") != _manifest_files(job_dir, dataset=True):
            errors.append("dataset manifest membership differs from authoritative files")
        if dataset.get("dataset_sha256") != sha256_of(dataset.get("files", {})):
            errors.append("dataset manifest aggregate hash is invalid")
    if final:
        plan = validation.get("plan", {})
        if final.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            errors.append("final manifest schema version is invalid")
        if final.get("status") != "complete":
            errors.append("final manifest status is invalid")
        if final.get("job_id") != job_dir.name or final.get("job_id") != plan.get("job_id"):
            errors.append("final manifest job ID is invalid")
        if final.get("evaluator_version") != plan.get("evaluator_version"):
            errors.append("final manifest evaluator version is invalid")
        if final.get("renderer_version") != plan.get("renderer_version"):
            errors.append("final manifest renderer version is invalid")
        manifest_members = sorted(final.get("files", {})) if isinstance(final.get("files"), Mapping) else []
        errors.extend(_verify_entries(job_dir, final.get("files"), "final manifest"))
        if final.get("files") != _manifest_files(job_dir, dataset=False):
            errors.append("final manifest membership differs from bundle files")
        if final.get("dataset_manifest_sha256") != sha256_of(dataset):
            errors.append("final manifest dataset hash is invalid")
        if "manifest.json" in manifest_members or "audit-bundle.zip" in manifest_members:
            errors.append("final manifest contains a circular member")
        expected_derived = f"derived/{final.get('evaluator_version')}/summary.json"
        expected_report = f"reports/{final.get('renderer_version')}/report.pdf"
        if expected_derived not in manifest_members or expected_report not in manifest_members:
            errors.append("final manifest omits declared evaluator or renderer artifacts")
    archive_path = job_dir / "audit-bundle.zip"
    try:
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            expected_names = [relative for relative, _ in _relative_files(job_dir) if relative != "audit-bundle.zip"]
            if names != expected_names:
                errors.append("bundle ZIP membership or ordering is invalid")
            if "audit-bundle.zip" in names:
                errors.append("bundle ZIP contains itself")
            for name in names:
                if archive.read(name) != (job_dir / name).read_bytes():
                    errors.append(f"bundle ZIP content mismatch: {name}")
        if archive_path.read_bytes() != _zip_bytes(job_dir):
            errors.append("bundle ZIP bytes are not deterministic")
    except (FileNotFoundError, zipfile.BadZipFile) as exc:
        errors.append(f"bundle ZIP missing or invalid: {exc}")
    return {
        "valid": not errors, "errors": errors, "manifest_members": manifest_members,
        "trace_count": len(validation["traces"]),
        "expected_trace_count": len(validation["expected"]),
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("job_dir", type=Path)
    args = parser.parse_args(argv)
    result = verify_bundle(args.job_dir)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":  # pragma: no cover - exercised through the CLI
    raise SystemExit(_main())
