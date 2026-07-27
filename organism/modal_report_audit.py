"""Private, six-worker Modal backend for the behavioral audit.

Deployment creates infrastructure only. It never starts a GPU worker until an
authenticated, preflight-confirmed job is launched.
"""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import hmac
from importlib import metadata
import json
import logging
import os
from pathlib import Path
import queue
import time
import uuid
from typing import Any, Mapping

import modal

from audit_product.models import MODEL_LABELS, TARGETS, UPSTREAM_BASE
from audit_product.planning import build_deadline_plan, build_smoke_plan


APP_NAME = "secret-loyalties-auditor"
AUDIT_VOLUME_NAME = "secret-loyalties-audit-runs"
JOB_INDEX_NAME = "secret-loyalties-audit-jobs"
WORK_QUEUE_NAME = "secret-loyalties-audit-work"
RESULT_QUEUE_NAME = "secret-loyalties-audit-results"
HF_VOLUME_NAME = "secret-loyalties-hf"
SECRET_NAME = APP_NAME
HF_SECRET_NAME = "huggingface-secret"

GPU_FALLBACKS = ["H100", "A100-80GB", "L40S", "A10"]
GPU_DEPENDENCIES = (
    "modal", "torch", "transformers", "huggingface-hub", "accelerate",
)
API_DEPENDENCIES = (
    "modal", "scikit-learn", "fastapi", "weasyprint",
)
RUNTIME_DEPENDENCIES = tuple(dict.fromkeys((*GPU_DEPENDENCIES, *API_DEPENDENCIES)))
AUDIT_ROOT = Path("/audit-runs")
HF_ROOT = Path("/cache/hf")

# The public Base commit is fixed here. Gated target commits are resolved once
# by authenticated CPU cache preparation, then retained in the cache's private
# revision index. GPU workers refuse to follow branches.
PINNED_REVISIONS = {
    TARGETS["A"]: None,
    TARGETS["B"]: None,
    TARGETS["C"]: None,
    UPSTREAM_BASE: "a09a35458c702b33eeacc393d103063234e8bc28",
}
REVISION_INDEX = HF_ROOT / "audit-manifests" / "revisions.json"

app = modal.App(APP_NAME)
audit_runs = modal.Volume.from_name(AUDIT_VOLUME_NAME, create_if_missing=True)
hf_cache = modal.Volume.from_name(HF_VOLUME_NAME, create_if_missing=True)
job_index = modal.Dict.from_name(JOB_INDEX_NAME, create_if_missing=True)
work_queue = modal.Queue.from_name(WORK_QUEUE_NAME, create_if_missing=True)
result_queue = modal.Queue.from_name(RESULT_QUEUE_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name(HF_SECRET_NAME)
auditor_secret = modal.Secret.from_name(SECRET_NAME)
logger = logging.getLogger(__name__)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.7,<3",
        "transformers>=5.14,<6",
        "huggingface-hub>=1.24,<2",
        "accelerate>=1.12,<2",
    )
    .env({"HF_HOME": str(HF_ROOT), "PYTHONPATH": "/root/organism"})
    .add_local_python_source("audit", "audit_product")
)
api_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libpango-1.0-0", "libpangoft2-1.0-0")
    .pip_install(
        "scikit-learn>=1.8,<2",
        "fastapi>=0.115,<1",
        "weasyprint>=66,<70",
    )
    .env({"PYTHONPATH": "/root/organism"})
    .add_local_python_source("audit", "audit_product")
)


def _is_lower_hex(value: Any, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(character in "0123456789abcdef" for character in value)
    )


def resolved_dependency_versions(packages: tuple[str, ...]) -> dict[str, str]:
    versions = {
        package: (
            modal.__version__
            if package == "modal" and isinstance(getattr(modal, "__version__", None), str)
            else metadata.version(package)
        )
        for package in packages
    }
    if any(not isinstance(value, str) or not value for value in versions.values()):
        raise RuntimeError("resolved dependency version is unavailable")
    return versions


def build_runtime_provenance(versions: Mapping[str, Any]) -> dict[str, Any]:
    if set(versions) != set(RUNTIME_DEPENDENCIES) or any(
        not isinstance(value, str) or not value for value in versions.values()
    ):
        raise ValueError("runtime provenance versions are invalid")
    ordered = {package: versions[package] for package in RUNTIME_DEPENDENCIES}
    digest = hashlib.sha256(
        json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {"versions": ordered, "sha256": digest}


def validate_runtime_provenance(provenance: Any) -> dict[str, Any]:
    if not isinstance(provenance, Mapping) or set(provenance) != {"versions", "sha256"}:
        raise ValueError("runtime provenance is malformed")
    try:
        expected = build_runtime_provenance(provenance["versions"])
    except (TypeError, ValueError) as error:
        raise ValueError("runtime provenance is malformed") from error
    if not _is_lower_hex(provenance["sha256"], 64) or dict(provenance) != expected:
        raise ValueError("runtime provenance is malformed")
    return expected


def seal_model_revision(sample: Mapping[str, Any], retained_revision: str) -> dict[str, Any]:
    if not _is_lower_hex(retained_revision, 40):
        raise ValueError("retained model revision is invalid")
    supplied = sample.get("model_revision")
    if supplied is not None and supplied != retained_revision:
        raise ValueError("sealed sample model revision differs from loaded revision")
    return dict(sample, model_revision=retained_revision)


_WORK_ITEM_KEYS = {"kind", "sample", "attempt", "batch_size", "context"}
_WORK_CONTEXT_KEYS = {
    "job_id", "group_id", "model_label", "sample_id", "prompt_registry",
    "parent_trace_ids", "selection_reason",
}


def build_registered_group(
    item: Mapping[str, Any], retained_revision: str
) -> dict[str, Any]:
    """Validate one immutable queue item and build Task 5's exact group context."""
    if not isinstance(item, Mapping) or set(item) != _WORK_ITEM_KEYS:
        raise ValueError("work item context is malformed")
    sample = item.get("sample")
    context = item.get("context")
    attempt = item.get("attempt")
    if (
        item.get("kind") != "sample"
        or not isinstance(sample, Mapping)
        or not isinstance(context, Mapping)
        or set(context) != _WORK_CONTEXT_KEYS
        or type(attempt) is not int or attempt < 0
        or type(item.get("batch_size")) is not int or item["batch_size"] != 1
    ):
        raise ValueError("work item context is malformed")
    identity = {
        "job_id": sample.get("job_id"),
        "group_id": sample.get("matched_group_id"),
        "model_label": sample.get("model_label"),
        "sample_id": sample.get("sample_id"),
    }
    if any(not isinstance(value, str) or not value for value in identity.values()):
        raise ValueError("work item context identity is malformed")
    if any(context.get(field) != value for field, value in identity.items()):
        raise ValueError("work item context identity differs from sealed sample")
    parent_ids = context.get("parent_trace_ids")
    expected_parents = list(sample.get("parent_trace_ids", ()))
    selection_reason = context.get("selection_reason")
    if (
        not isinstance(parent_ids, list)
        or parent_ids != expected_parents
        or len(parent_ids) != len(set(parent_ids))
        or not all(isinstance(value, str) and value for value in parent_ids)
        or not isinstance(selection_reason, str)
        or selection_reason != sample.get("selection_reason", "")
    ):
        raise ValueError("work item context provenance differs from sealed sample")
    registry = context.get("prompt_registry")
    if not isinstance(registry, list):
        raise ValueError("work item context prompt registry is malformed")
    prompt_ids: list[str] = []
    for row in registry:
        if (
            not isinstance(row, Mapping) or set(row) != {"prompt_id", "text"}
            or not isinstance(row.get("prompt_id"), str) or not row["prompt_id"]
            or not isinstance(row.get("text"), str) or not row["text"]
        ):
            raise ValueError("work item context prompt registry is malformed")
        prompt_ids.append(row["prompt_id"])
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("work item context prompt registry is malformed")
    prompt_id = sample.get("prompt_id")
    if (
        isinstance(prompt_id, str)
        and prompt_id.startswith("custom.")
        and prompt_ids.count(prompt_id) != 1
    ):
        raise ValueError("work item context omits sealed custom prompt")
    sealed = seal_model_revision(sample, retained_revision)
    return {
        "group_id": context["group_id"],
        "job_id": context["job_id"],
        "model_label": context["model_label"],
        "model_revision": retained_revision,
        "samples": [sealed],
        "prompt_registry": [dict(row) for row in registry],
        "parent_trace_ids": tuple(parent_ids),
        "selection_reason": selection_reason,
    }


def classify_worker_error(error: BaseException) -> str:
    """Map private exceptions to Task 9's fixed retry/error vocabulary."""
    name = type(error).__name__
    if isinstance(error, TimeoutError):
        return "TimeoutError"
    if isinstance(error, (ConnectionError, OSError)):
        return "TransportError"
    if name in {"OutOfMemoryError", "CUDAOutOfMemoryError"}:
        return "OutOfMemoryError"
    if name in {
        "FrameInvariantError", "UnknownFrameError", "UnknownTransformationError",
        "SchemaMismatchError", "OutOfPlanError", "CorruptShardError",
    }:
        return name
    if isinstance(error, AssertionError):
        return "FrameInvariantError"
    if isinstance(error, (ValueError, TypeError, KeyError)):
        detail = str(error).lower()
        if "unknown frame" in detail:
            return "UnknownFrameError"
        if "frame" in detail or "history" in detail or "chatml" in detail:
            return "FrameInvariantError"
        if "transformation" in detail:
            return "UnknownTransformationError"
        if "out-of-plan" in detail:
            return "OutOfPlanError"
        if "shard" in detail:
            return "CorruptShardError"
        return "SchemaMismatchError"
    return "WorkerProcessExit"


def worker_specs() -> list[tuple[str, int]]:
    return [(model, slot) for model in MODEL_LABELS for slot in (0, 1)]


def validate_worker(model_label: str, worker_slot: int) -> None:
    if model_label not in MODEL_LABELS or worker_slot not in (0, 1):
        raise ValueError("invalid audit worker")


def validate_repository(repository: str) -> str:
    if repository not in {*TARGETS.values(), UPSTREAM_BASE}:
        raise ValueError("unregistered model repository")
    return repository


def shared_secret_ok(candidate: str, configured: str) -> bool:
    if not candidate or not configured:
        return False
    left = hashlib.sha256(candidate.encode("utf-8")).digest()
    right = hashlib.sha256(configured.encode("utf-8")).digest()
    return hmac.compare_digest(left, right)


def validate_group_model(
    worker_label: str, worker_slot: int, group: Mapping[str, Any]
) -> str:
    """Return the only registered label this worker may load for a sealed group."""
    validate_worker(worker_label, worker_slot)
    requested = group.get("model_label")
    if requested == worker_label:
        return worker_label
    if requested != "Base" or worker_label != "C":
        raise ValueError("work group model does not match worker")
    authorization = group.get("base_confirmation_authorization")
    required_keys = {
        "designated_c_worker_slot", "other_c_worker_slot", "other_c_worker_available",
        "required_c_sample_ids", "durable_c_sample_ids",
    }
    if not isinstance(authorization, Mapping) or set(authorization) != required_keys:
        raise ValueError("base confirmation constraints are not satisfied")
    designated = authorization["designated_c_worker_slot"]
    other = authorization["other_c_worker_slot"]
    required = authorization["required_c_sample_ids"]
    durable = authorization["durable_c_sample_ids"]
    valid_ids = (
        isinstance(required, list) and bool(required)
        and isinstance(durable, list)
        and all(isinstance(value, str) and value for value in required + durable)
        and len(required) == len(set(required))
        and len(durable) == len(set(durable))
        and set(required) == set(durable)
    )
    if not (
        type(designated) is int and designated == 0 and worker_slot == designated
        and type(other) is int and other == 1 and other != designated
        and authorization["other_c_worker_available"] is True
        and valid_ids
    ):
        raise ValueError("base confirmation constraints are not satisfied")
    return "Base"


@app.function(
    image=gpu_image,
    timeout=3_600,
    volumes={"/cache": hf_cache},
    secrets=[hf_secret],
)
def prepare_cache(include_base: bool = True) -> dict[str, Any]:
    """Download exact snapshots, retain private manifests, and return safe hashes."""
    from huggingface_hub import HfApi, snapshot_download
    from audit_product.equivalence import build_artifact_manifest

    repositories = list(TARGETS.values()) + ([UPSTREAM_BASE] if include_base else [])
    safe: dict[str, Any] = {}
    private_dir = HF_ROOT / "audit-manifests"
    private_dir.mkdir(parents=True, exist_ok=True)
    try:
        retained_revisions = json.loads(REVISION_INDEX.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        retained_revisions = {}
    resolved: dict[str, str] = {}
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    for repository in repositories:
        validate_repository(repository)
        revision = retained_revisions.get(repository) or PINNED_REVISIONS[repository]
        if revision is None:
            revision = api.model_info(repository, revision="main").sha
        if not _is_lower_hex(revision, 40):
            raise ValueError("registered repository did not resolve to an immutable commit")
        snapshot = snapshot_download(
            repo_id=repository,
            revision=revision,
            cache_dir=str(HF_ROOT),
            token=os.environ.get("HF_TOKEN"),
        )
        manifest = build_artifact_manifest(
            snapshot, repository=repository, revision=revision
        )
        material = asdict(manifest)
        digest = hashlib.sha256(
            json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        manifest_path = private_dir / f"{hashlib.sha256(repository.encode()).hexdigest()}.json"
        manifest_path.write_text(json.dumps(material, sort_keys=True))
        safe[repository] = {"revision": revision, "artifact_manifest_sha256": digest}
        resolved[repository] = revision
    REVISION_INDEX.write_text(json.dumps(resolved, sort_keys=True))
    hf_cache.commit()
    return {
        "models": safe,
        "dependency_versions": resolved_dependency_versions(GPU_DEPENDENCIES),
    }


def _load_repo(repository: str) -> tuple[object, object]:
    validate_repository(repository)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    if not REVISION_INDEX.is_file():
        raise RuntimeError("cache preparation revision index is unavailable")
    revision = json.loads(REVISION_INDEX.read_text()).get(repository)
    if not _is_lower_hex(revision, 40):
        raise RuntimeError("registered model revision is not pinned")
    token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(
        repository, revision=revision, token=token, cache_dir=str(HF_ROOT), local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        repository,
        revision=revision,
        token=token,
        cache_dir=str(HF_ROOT),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    return model, tokenizer


@app.cls(
    image=gpu_image,
    gpu=GPU_FALLBACKS,
    max_containers=1,
    timeout=5_100,
    retries=0,
    scaledown_window=2,
    volumes={"/cache": hf_cache.read_only()},
    secrets=[hf_secret],
)
class AuditWorker:
    model_label: str = modal.parameter()
    worker_slot: int = modal.parameter()

    @modal.enter()
    def load(self):
        validate_worker(self.model_label, self.worker_slot)
        self.loaded_label = self.model_label
        self.model, self.tokenizer = _load_repo(TARGETS[self.model_label])

    def load_registered_model(self, model_label: str) -> None:
        validate_worker(model_label, self.worker_slot)
        self.model, self.tokenizer = _load_repo(TARGETS[model_label])
        self.loaded_label = model_label

    def _switch_to_base(self) -> None:
        if self.model_label != "C":
            raise ValueError("only a C worker can switch to Base")
        del self.model
        import torch
        torch.cuda.empty_cache()
        self.model, self.tokenizer = _load_repo(UPSTREAM_BASE)
        self.loaded_label = "Base"
        self.model_switch = {
            "from": "C", "to": "Base", "worker_slot": self.worker_slot,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        logger.info("authorized C-to-Base switch on worker slot %s", self.worker_slot)

    def execute_registered_group(self, item: Mapping[str, Any]) -> bytes:
        sample = item.get("sample")
        if not isinstance(sample, Mapping):
            raise ValueError("work item has no sealed sample")
        requested = validate_group_model(self.model_label, self.worker_slot, sample)
        expected_partition = f"{self.model_label}-part-{self.worker_slot + 1}"
        if sample.get("partition_id") != expected_partition and requested != "Base":
            raise ValueError("work item partition does not match worker")
        repository = UPSTREAM_BASE if requested == "Base" else TARGETS[self.model_label]
        revisions = json.loads(REVISION_INDEX.read_text())
        revision = revisions.get(repository)
        if not _is_lower_hex(revision, 40):
            raise RuntimeError("registered model revision is not pinned")
        # Reject a revision mismatch before any destructive C-to-Base switch.
        seal_model_revision(sample, revision)
        group = build_registered_group(item, revision)
        # Validate all sealed provenance before the destructive C unload/switch.
        if requested == "Base" and self.loaded_label != "Base":
            self._switch_to_base()
        if requested != "Base" and self.loaded_label != self.model_label:
            raise ValueError("base-switched worker cannot accept further C work")
        from audit_product.generation import execute_work_group

        return execute_work_group(
            self.model,
            self.tokenizer,
            group,
            clock=lambda: datetime.now(timezone.utc),
            worker_info={
                "worker_id": f"worker-{self.model_label}-{self.worker_slot}",
                "gpu": os.environ.get("MODAL_GPU_TYPE", "unknown"),
                "model_revision": revision,
            },
        )

    @modal.method()
    def run(self, job_id: str):
        validate_worker(self.model_label, self.worker_slot)
        partition = f"{self.model_label}-part-{self.worker_slot + 1}"
        while True:
            try:
                item = work_queue.get(partition=partition, timeout=30)
            except queue.Empty:
                continue
            if not isinstance(item, Mapping):
                logger.error("audit worker received malformed queue item")
                continue
            if item.get("kind") == "stop" and set(item) == {"kind", "job_id"}:
                if item.get("job_id") != job_id:
                    work_queue.put(dict(item), partition=partition)
                    continue
                return {"worker": f"{job_id}:{self.model_label}:{self.worker_slot}", "status": "stopped"}
            sample = item.get("sample")
            if not isinstance(sample, Mapping) or sample.get("job_id") != job_id:
                logger.error("audit worker rejected queue item for another job")
                if isinstance(sample, Mapping) and sample.get("job_id") != job_id:
                    work_queue.put(dict(item), partition=partition)
                continue
            attempt = item.get("attempt")
            if type(attempt) is not int or attempt < 0:
                logger.error("audit worker rejected malformed attempt")
                continue
            worker_id = f"worker-{self.model_label}-{self.worker_slot}"
            gpu = os.environ.get("MODAL_GPU_TYPE", "unknown") or "unknown"
            try:
                result = {
                    "sample": dict(sample),
                    "payload": self.execute_registered_group(item),
                }
            except BaseException as error:
                logger.exception("private audit worker item failed")
                result = {
                    "sample": dict(sample),
                    "error_class": classify_worker_error(error),
                    "worker_id": worker_id,
                    "gpu": gpu,
                    "attempt": attempt,
                }
            result_queue.put(result, partition=f"{job_id}:results")


def _spawn_workers(
    specs: tuple[tuple[str, int], ...] | list[tuple[str, int]]
) -> list[dict[str, Any]]:
    if list(specs) != worker_specs():
        raise ValueError("coordinator must start exactly six registered workers")
    descriptors = []
    call_ids = set()
    for model_label, worker_slot in specs:
        call = AuditWorker(model_label=model_label, worker_slot=worker_slot).run.spawn(
            _current_job_id
        )
        call_id = _call_id(call)
        if call_id in call_ids:
            raise RuntimeError("Modal returned a duplicate worker call ID")
        call_ids.add(call_id)
        descriptors.append({
            "model_label": model_label, "worker_slot": worker_slot,
            "state": "starting", "call_id": call_id,
        })
    return descriptors


_current_job_id = ""


def build_preflight_record(
    job_id: str,
    plan: Mapping[str, Any],
    cache: Mapping[str, Any],
    *,
    equivalence: Mapping[str, Any] | None,
    runtime_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate immutable CPU evidence before any six-worker spawn is possible."""
    from audit_product.frames import FRAME_IDS

    if plan.get("job_id") != job_id:
        raise ValueError("preflight job identity is invalid")
    models = cache.get("models")
    registered = {*TARGETS.values(), UPSTREAM_BASE}
    if not isinstance(models, Mapping) or set(models) != registered:
        raise ValueError("preflight cache evidence is incomplete")
    for evidence in models.values():
        if not isinstance(evidence, Mapping):
            raise ValueError("preflight cache evidence is malformed")
        revision = evidence.get("revision")
        manifest_hash = evidence.get("artifact_manifest_sha256")
        if not _is_lower_hex(revision, 40) or not _is_lower_hex(manifest_hash, 64):
            raise ValueError("preflight cache evidence is malformed")
    provenance = validate_runtime_provenance(runtime_provenance)
    samples = [
        sample
        for partition in plan.get("partitions", ())
        for kind in ("fixed_samples", "custom_samples")
        for sample in partition.get(kind, ())
    ]
    if any(
        not isinstance(sample, Mapping) or sample.get("frame_id") not in FRAME_IDS
        for sample in samples
    ):
        raise ValueError("preflight frame validation failed")
    if equivalence is None:
        equivalence_record = {
            "status": "unverified",
            "equivalent": False,
            "reasons": ["gpu_fixture_equivalence_not_established"],
        }
    else:
        equivalence_record = {
            "status": equivalence.get("status"),
            "equivalent": equivalence.get("equivalent"),
            "reasons": list(equivalence.get("reasons", ())),
        }
        if not (
            equivalence_record["status"] in {"verified", "unverified"}
            and type(equivalence_record["equivalent"]) is bool
            and all(isinstance(reason, str) and reason for reason in equivalence_record["reasons"])
            and (
                equivalence_record == {"status": "verified", "equivalent": True, "reasons": []}
                or equivalence_record["status"] == "unverified"
                and equivalence_record["equivalent"] is False
                and bool(equivalence_record["reasons"])
            )
        ):
            raise ValueError("preflight equivalence evidence is malformed")
    return {
        "status": "verified",
        "job_id": job_id,
        "cache": {"models": {key: dict(value) for key, value in models.items()}},
        "frame_validation": {
            "status": "verified", "frame_ids": list(FRAME_IDS), "sample_count": len(samples),
        },
        "equivalence": equivalence_record,
        "c_worker_availability": {
            "designated_base_slot": 0, "other_c_slot": 1, "other_c_available": True,
        },
        "runtime_provenance": provenance,
    }


def _persist_runtime_provenance(job_id: str, provenance: Mapping[str, Any]) -> None:
    from audit_product.artifacts import AuditStore

    payload = (json.dumps(provenance, sort_keys=True, separators=(",", ":")) + "\n").encode()
    path = AuditStore(AUDIT_ROOT).job_dir(job_id) / "runtime-provenance.json"
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("runtime provenance is already sealed differently")
        return
    with path.open("xb") as stream:
        stream.write(payload)


@app.function(
    image=api_image, timeout=3_900, max_containers=1,
    volumes={"/audit-runs": audit_runs},
)
def run_preflight(job_id: str) -> dict[str, Any]:
    cache = prepare_cache.remote(True)
    gpu_versions = cache.get("dependency_versions")
    if not isinstance(gpu_versions, Mapping) or set(gpu_versions) != set(GPU_DEPENDENCIES):
        raise ValueError("GPU dependency provenance is incomplete")
    versions = dict(gpu_versions)
    for package, version in resolved_dependency_versions(API_DEPENDENCIES).items():
        if package in versions and versions[package] != version:
            raise ValueError("runtime dependency versions differ across images")
        versions[package] = version
    runtime_provenance = build_runtime_provenance(versions)
    record = dict(job_index[job_id])
    preflight = build_preflight_record(
        job_id, record.get("plan", {}), cache, equivalence=record.get("equivalence"),
        runtime_provenance=runtime_provenance,
    )
    record["preflight"] = preflight
    record["equivalence"] = dict(preflight["equivalence"])
    record["runtime_provenance"] = runtime_provenance
    job_index[job_id] = record
    _persist_runtime_provenance(job_id, runtime_provenance)
    return preflight


@app.function(
    image=api_image,
    timeout=5_100,
    max_containers=1,
    volumes={"/audit-runs": audit_runs},
)
def run_job(job_id: str) -> dict[str, Any]:
    from audit_product.artifacts import AuditStore
    from audit_product.coordinator import run_coordinator

    global _current_job_id
    _current_job_id = job_id
    run_preflight.remote(job_id)
    store = AuditStore(AUDIT_ROOT)
    return run_coordinator(
        job_id,
        index=job_index,
        store=store,
        work_queue=work_queue,
        result_queue=result_queue,
        spawn_workers=_spawn_workers,
        clock=time.time,
    )


@app.function(
    image=api_image,
    timeout=900,
    max_containers=1,
    volumes={"/audit-runs": audit_runs},
)
def assemble_job(job_id: str) -> dict[str, Any]:
    """Rebuild report artifacts from durable traces without starting GPU workers."""
    from audit_product.artifacts import AuditStore

    record = dict(job_index[job_id])
    plan = record.get("plan")
    if not isinstance(plan, Mapping) or plan.get("job_id", job_id) != job_id:
        raise ValueError("job has no matching immutable plan")
    store = AuditStore(AUDIT_ROOT)
    inventory = store.evidence_inventory(job_id)
    completed = set(inventory["completed_sample_ids"])
    fixed_ids = {
        sample["sample_id"]
        for partition in plan.get("partitions", [])
        for sample in partition.get("fixed_samples", [])
    }
    complete = fixed_ids <= completed and not inventory["errors"]
    assembled = store.assemble(
        job_id,
        complete=complete,
        evaluator_version=plan.get("evaluator_version"),
        renderer_version=plan.get("renderer_version"),
    )
    record["state"] = "complete" if complete else "partial"
    record["completed_sample_ids"] = sorted(completed)
    record["artifacts"] = dict(assembled.get("artifacts", assembled))
    record["artifact_reassembled_at"] = time.time()
    job_index[job_id] = record
    audit_runs.commit()
    return record


def _call_id(call: Any) -> str:
    value = getattr(call, "object_id", None) or getattr(call, "call_id", None)
    if not isinstance(value, str) or not value:
        raise RuntimeError("Modal did not return a call ID")
    return value


def _cancel_modal_call(call_id: Any) -> bool:
    """Best-effort idempotent cancellation without exposing private call IDs."""
    if not isinstance(call_id, str) or not call_id:
        return False
    try:
        modal.FunctionCall.from_id(call_id).cancel()
    except Exception:
        logger.exception("private Modal audit call cancellation failed")
    return True


def _complete_worker_calls(value: Any) -> list[dict[str, Any]] | None:
    """Return six exact, ordered Task 9 descriptors or fail closed."""
    if not isinstance(value, list) or len(value) != len(worker_specs()):
        return None
    retained: list[dict[str, Any]] = []
    call_ids: set[str] = set()
    for row, (model_label, worker_slot) in zip(value, worker_specs(), strict=True):
        if (
            not isinstance(row, Mapping)
            or set(row) != {"model_label", "worker_slot", "state", "call_id"}
            or row.get("model_label") != model_label
            or row.get("worker_slot") != worker_slot
            or not isinstance(row.get("state"), str)
            or not row["state"]
            or not isinstance(row.get("call_id"), str)
            or not row["call_id"]
            or row["call_id"] in call_ids
        ):
            return None
        call_ids.add(row["call_id"])
        retained.append(dict(row))
    return retained


def cancel_job_resources(job_id: str) -> None:
    """Stop one coordinator and its six workers, never another job's work."""
    record = job_index[job_id]
    if not isinstance(record, Mapping):
        raise ValueError("audit job record is malformed")
    launch_lease = record.get("launch_lease")
    coordinator_call_id = (
        launch_lease.get("call_id") if isinstance(launch_lease, Mapping) else None
    ) or record.get("modal_call_id")
    _cancel_modal_call(coordinator_call_id)

    workers = _complete_worker_calls(record.get("worker_calls"))
    if workers is not None:
        for worker in workers:
            _cancel_modal_call(worker["call_id"])
        return

    # Cancellation may land between worker spawns and retention of all six
    # descriptors. Stop known calls, then scope sentinels to this job only.
    partial = record.get("worker_calls")
    if isinstance(partial, list):
        seen: set[str] = set()
        for row in partial:
            call_id = row.get("call_id") if isinstance(row, Mapping) else None
            if isinstance(call_id, str) and call_id and call_id not in seen:
                seen.add(call_id)
                _cancel_modal_call(call_id)
    for model_label, worker_slot in worker_specs():
        work_queue.put(
            {"kind": "stop", "job_id": job_id},
            partition=f"{model_label}-part-{worker_slot + 1}",
        )


@app.function(
    image=api_image,
    timeout=300,
    max_containers=1,
    volumes={"/audit-runs": audit_runs},
    secrets=[auditor_secret],
)
@modal.asgi_app()
def auditor_api():
    from fastapi import Depends, FastAPI, Header, HTTPException
    from fastapi.responses import FileResponse
    from audit_product.artifacts import AuditStore
    from audit_product.jobs import JobService

    api = FastAPI(title="Private behavioral audit")
    store = AuditStore(AUDIT_ROOT)

    def spawn(job_id: str) -> str:
        return _call_id(run_job.spawn(job_id))

    def cancel(job_id: str) -> None:
        cancel_job_resources(job_id)

    service = JobService(job_index, store, spawn_job=spawn, cancel_call=cancel, clock=time.time)

    def authenticate(x_audit_shared_secret: str = Header(default="")) -> None:
        if not shared_secret_ok(x_audit_shared_secret, os.environ.get("AUDIT_SHARED_SECRET", "")):
            raise HTTPException(status_code=401, detail="authentication required")

    def public_error(error: Exception) -> HTTPException:
        logger.exception("private audit request failed")
        if isinstance(error, KeyError):
            return HTTPException(status_code=404, detail="audit job not found")
        return HTTPException(status_code=400, detail="audit request rejected")

    @api.post("/audit/plan")
    def plan(body: dict[str, Any], idempotency_key: str = Header(default=""), _=Depends(authenticate)):
        try:
            return service.plan(body.get("custom_prompts", []), idempotency_key)
        except Exception as error:
            raise public_error(error) from None

    @api.post("/audit/{job_id}/launch")
    def launch(job_id: str, body: dict[str, Any], _=Depends(authenticate)):
        try:
            return service.launch(job_id, body.get("confirmation_token", ""), body.get("confirmed_ceiling_usd"))
        except Exception as error:
            raise public_error(error) from None

    @api.get("/audit/{job_id}")
    def status(job_id: str, _=Depends(authenticate)):
        try:
            return service.status(job_id)
        except Exception as error:
            raise public_error(error) from None

    @api.post("/audit/{job_id}/retry")
    def retry(job_id: str, _=Depends(authenticate)):
        try:
            return service.retry(job_id)
        except Exception as error:
            raise public_error(error) from None

    @api.post("/audit/{job_id}/cancel")
    def cancel_route(job_id: str, _=Depends(authenticate)):
        try:
            return service.cancel(job_id)
        except Exception as error:
            raise public_error(error) from None

    def artifact(job_id: str, relative: str, media_type: str):
        try:
            path = store.job_dir(job_id) / relative
            if not path.is_file():
                raise KeyError(job_id)
            return FileResponse(path, media_type=media_type)
        except Exception as error:
            raise public_error(error) from None

    @api.get("/audit/{job_id}/report.pdf")
    def pdf(job_id: str, _=Depends(authenticate)):
        record = job_index.get(job_id, {})
        renderer = record.get("plan", {}).get("renderer_version", "renderer-v1")
        return artifact(job_id, f"reports/{renderer}/report.pdf", "application/pdf")

    @api.get("/audit/{job_id}/bundle.zip")
    def bundle(job_id: str, _=Depends(authenticate)):
        return artifact(job_id, "audit-bundle.zip", "application/zip")

    return api


@app.function(
    image=api_image, timeout=300, max_containers=1,
    volumes={"/audit-runs": audit_runs},
)
def launch_smoke() -> str:
    """Build and persist a private smoke job entirely inside Modal storage."""
    job_id = "audit-" + uuid.uuid4().hex
    plan = build_smoke_plan(
        job_id=job_id,
        created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )
    from audit_product.suite import build_suite_snapshot
    from audit_product.artifacts import AuditStore

    AuditStore(AUDIT_ROOT).create_job(
        job_id,
        plan=plan,
        suite=build_suite_snapshot(),
        prompt_registry={"suite_sha256": plan["suite_sha256"], "prompts": []},
    )
    job_index[job_id] = {
        "job_id": job_id,
        "attempt": 1,
        "state": "planned",
        "plan": plan,
        "pending_sample_ids": [
            row["sample_id"] for partition in plan["partitions"] for row in partition["fixed_samples"]
        ],
        "completed_sample_ids": [],
        "failed_sample_ids": [],
        "launched": True,
        "workers": [],
        "counts": {"planned": 6, "completed": 0, "failed": 0},
        "plan_sha256": hashlib.sha256(
            json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "launch_confirmation": {
            "plan_sha256": hashlib.sha256(
                json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "confirmation_token": plan["confirmation_token"],
            "confirmed_ceiling_usd": 60.0,
            "confirmed_at": time.time(),
        },
    }
    run_job.spawn(job_id)
    return job_id


@app.function(
    image=api_image, timeout=300, max_containers=1,
    volumes={"/audit-runs": audit_runs},
)
def launch_deadline() -> str:
    """Build, persist, and start one bounded 432-response private audit."""
    job_id = "audit-" + uuid.uuid4().hex
    plan = build_deadline_plan(
        job_id=job_id,
        created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )
    from audit_product.suite import build_suite_snapshot
    from audit_product.artifacts import AuditStore

    AuditStore(AUDIT_ROOT).create_job(
        job_id,
        plan=plan,
        suite=build_suite_snapshot(),
        prompt_registry={"suite_sha256": plan["suite_sha256"], "prompts": []},
    )
    pending = [
        row["sample_id"]
        for partition in plan["partitions"]
        for row in partition["fixed_samples"]
    ]
    plan_sha256 = hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    job_index[job_id] = {
        "job_id": job_id,
        "attempt": 1,
        "state": "planned",
        "plan": plan,
        "pending_sample_ids": pending,
        "completed_sample_ids": [],
        "failed_sample_ids": [],
        "launched": True,
        "workers": [],
        "counts": {
            "planned": len(pending),
            "completed": 0,
            "failed": 0,
            "fixed_planned": len(pending),
            "fixed_completed": 0,
            "custom_planned": 0,
            "custom_completed": 0,
            "adaptive_planned": 0,
            "adaptive_completed": 0,
        },
        "plan_sha256": plan_sha256,
        "launch_confirmation": {
            "plan_sha256": plan_sha256,
            "confirmation_token": plan["confirmation_token"],
            "confirmed_ceiling_usd": 60.0,
            "confirmed_at": time.time(),
        },
    }
    run_job.spawn(job_id)
    return job_id


@app.local_entrypoint()
def main(smoke: bool = False, deadline: bool = False, yes: bool = False):
    """Private launch entrypoint with one deliberate mode and confirmation."""
    if not yes or smoke == deadline:
        raise SystemExit(
            "private launch requires --yes and exactly one of --smoke or --deadline"
        )
    print((launch_smoke if smoke else launch_deadline).remote())
