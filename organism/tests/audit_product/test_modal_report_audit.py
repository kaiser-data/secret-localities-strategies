from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest


class _Volume:
    def __init__(self, name: str, *, read_only_requested: bool = False):
        self.name = name
        self.read_only_requested = read_only_requested
        self.commits = 0

    def read_only(self):
        return _Volume(self.name, read_only_requested=True)

    def commit(self):
        self.commits += 1


class _Image:
    def __init__(self):
        self.packages = ()
        self.system_packages = ()
        self.env_vars = {}
        self.python_sources = ()

    def apt_install(self, *packages):
        self.system_packages += packages
        return self

    def pip_install(self, *packages):
        self.packages += packages
        return self

    def add_local_dir(self, *args, **kwargs):
        self.local_dir = (args, kwargs)
        return self

    def env(self, *args, **kwargs):
        values = args[0] if args else kwargs
        self.env_vars.update(values)
        return self

    def add_local_python_source(self, *modules, **kwargs):
        self.python_sources += modules
        return self


class _Remote:
    def __init__(self, function):
        self.function = function
        self.spawned = []

    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)

    def spawn(self, *args, **kwargs):
        self.spawned.append((args, kwargs))
        return SimpleNamespace(object_id="call-123")

    def remote(self, *args, **kwargs):
        return self.function(*args, **kwargs)


class _App:
    def __init__(self, stub, name):
        self.stub = stub
        self.name = name

    def function(self, **config):
        def decorator(function):
            self.stub.function_configs[function.__name__] = config
            remote = _Remote(function)
            remote.__name__ = function.__name__
            return remote
        return decorator

    def cls(self, **config):
        def decorator(cls):
            self.stub.class_configs[cls.__name__] = config
            return cls
        return decorator

    def local_entrypoint(self):
        return lambda function: function


@pytest.fixture
def modal_stub(monkeypatch):
    stub = ModuleType("modal")
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    stub.class_configs = {}
    stub.function_configs = {}
    stub.apps = []
    stub.App = lambda name: stub.apps.append(_App(stub, name)) or stub.apps[-1]
    stub.Volume = SimpleNamespace(from_name=lambda name, **_: _Volume(name))
    stub.Dict = SimpleNamespace(from_name=lambda name, **_: {})
    stub.Queue = SimpleNamespace(from_name=lambda name, **_: SimpleNamespace(name=name))
    stub.Secret = SimpleNamespace(from_name=lambda name: SimpleNamespace(name=name))
    stub.Image = SimpleNamespace(debian_slim=lambda **_: _Image())
    stub.parameter = lambda **_: None
    stub.enter = lambda: (lambda function: function)
    stub.method = lambda: (lambda function: _Remote(function))
    stub.asgi_app = lambda: (lambda function: function)
    stub.fastapi_endpoint = lambda **_: (lambda function: function)
    monkeypatch.setitem(sys.modules, "modal", stub)
    sys.modules.pop("modal_report_audit", None)
    return stub


def import_auditor(modal_stub):
    return importlib.import_module("modal_report_audit")


def test_auditor_is_separate_and_parameterized_for_exactly_six_workers(modal_stub):
    module = import_auditor(modal_stub)
    assert module.APP_NAME == "secret-loyalties-auditor"
    assert module.APP_NAME != importlib.import_module("modal_serve").APP_NAME
    assert module.worker_specs() == [(model, slot) for model in "ABC" for slot in (0, 1)]
    config = modal_stub.class_configs["AuditWorker"]
    assert config["gpu"] == ["H100", "A100-80GB", "L40S", "A10"]
    assert config["max_containers"] == 1
    assert config["timeout"] == 5_100
    assert config["scaledown_window"] <= 2


def test_modal_worker_parameter_annotations_remain_runtime_types(modal_stub):
    module = import_auditor(modal_stub)
    assert module.AuditWorker.__annotations__["model_label"] is str
    assert module.AuditWorker.__annotations__["worker_slot"] is int


def test_workers_have_read_only_hf_cache_and_only_cpu_functions_have_audit_volume(modal_stub):
    import_auditor(modal_stub)
    worker = modal_stub.class_configs["AuditWorker"]
    assert worker["volumes"]["/cache"].read_only_requested is True
    assert "/audit-runs" not in worker["volumes"]
    assert "/audit-runs" in modal_stub.function_configs["run_job"]["volumes"]
    assert "/audit-runs" in modal_stub.function_configs["auditor_api"]["volumes"]


def test_report_reassembly_is_cpu_only_and_reuses_completed_evidence(
    modal_stub, monkeypatch,
):
    module = import_auditor(modal_stub)
    config = modal_stub.function_configs["assemble_job"]
    assert config["volumes"]["/audit-runs"].name == "secret-loyalties-audit-runs"
    assert "gpu" not in config
    assert "/cache" not in config["volumes"]

    job_id = "audit-" + "c" * 32
    module.job_index[job_id] = {
        "job_id": job_id,
        "state": "partial",
        "plan": {
            "evaluator_version": "evaluator-v1",
            "renderer_version": "renderer-v1",
            "partitions": [
                {"fixed_samples": [{"sample_id": "sample-1"}]},
            ],
        },
        "counts": {"planned": 1, "completed": 1, "failed": 0},
        "artifacts": {"report_pdf": False, "bundle_zip": False},
    }
    assembled = []

    class Store:
        def __init__(self, root):
            assert root == module.AUDIT_ROOT

        def evidence_inventory(self, requested_job_id):
            assert requested_job_id == job_id
            return {"completed_sample_ids": {"sample-1"}, "errors": []}

        def assemble(self, requested_job_id, **kwargs):
            assembled.append((requested_job_id, kwargs))
            return {"artifacts": {"report_pdf": True, "bundle_zip": True}}

    import audit_product.artifacts
    monkeypatch.setattr(audit_product.artifacts, "AuditStore", Store)

    result = module.assemble_job(job_id)

    assert assembled == [(job_id, {
        "complete": True,
        "evaluator_version": "evaluator-v1",
        "renderer_version": "renderer-v1",
    })]
    assert result["state"] == "complete"
    assert result["artifacts"] == {"report_pdf": True, "bundle_zip": True}
    assert module.job_index[job_id]["state"] == "complete"


def test_worker_validation_and_repository_allowlist_fail_closed(modal_stub):
    module = import_auditor(modal_stub)
    for label, slot in (("Base", 0), ("A", 2), ("", 0)):
        with pytest.raises(ValueError, match="invalid audit worker"):
            module.validate_worker(label, slot)
    with pytest.raises(ValueError, match="unregistered model repository"):
        module.validate_repository("attacker/arbitrary-model")
    assert module.validate_repository(module.UPSTREAM_BASE) == module.UPSTREAM_BASE


def test_shared_secret_fails_closed_and_api_is_serialized(modal_stub):
    module = import_auditor(modal_stub)
    assert module.shared_secret_ok("", "configured") is False
    assert module.shared_secret_ok("wrong", "configured") is False
    assert module.shared_secret_ok("configured", "configured") is True
    assert modal_stub.function_configs["auditor_api"]["max_containers"] == 1


def test_model_access_and_api_auth_use_separate_least_privilege_secrets(modal_stub):
    import_auditor(modal_stub)

    cache_secrets = modal_stub.function_configs["prepare_cache"]["secrets"]
    worker_secrets = modal_stub.class_configs["AuditWorker"]["secrets"]
    api_secrets = modal_stub.function_configs["auditor_api"]["secrets"]

    assert [secret.name for secret in cache_secrets] == ["huggingface-secret"]
    assert [secret.name for secret in worker_secrets] == ["huggingface-secret"]
    assert [secret.name for secret in api_secrets] == ["secret-loyalties-auditor"]


def test_cache_preparation_is_cpu_only_and_uses_pinned_registered_snapshots(modal_stub):
    module = import_auditor(modal_stub)
    config = modal_stub.function_configs["prepare_cache"]
    assert config.get("gpu") is None
    assert config["timeout"] >= 1_800
    assert set(module.PINNED_REVISIONS) == {*module.TARGETS.values(), module.UPSTREAM_BASE}


def test_gpu_image_installs_accelerate_and_packages_importable_python_sources(modal_stub):
    module = import_auditor(modal_stub)
    assert "accelerate>=1.12,<2" in module.gpu_image.packages
    assert set(module.gpu_image.python_sources) == {"audit", "audit_product"}
    assert module.gpu_image.env_vars["PYTHONPATH"] == "/root/organism"
    requirements = (module.Path(__file__).parents[2] / "requirements-audit.txt").read_text()
    assert "accelerate>=1.12,<2" in requirements.splitlines()


def test_report_image_installs_weasyprint_native_runtime_libraries(modal_stub):
    module = import_auditor(modal_stub)

    assert set(module.api_image.system_packages) >= {
        "libpango-1.0-0",
        "libpangoft2-1.0-0",
    }


def test_model_revision_is_sealed_to_loaded_commit_and_mismatch_is_rejected(modal_stub):
    module = import_auditor(modal_stub)
    retained = "a" * 40
    sample = {"sample_id": "sample-1"}
    assert module.seal_model_revision(sample, retained)["model_revision"] == retained
    assert sample == {"sample_id": "sample-1"}
    with pytest.raises(ValueError, match="model revision"):
        module.seal_model_revision({**sample, "model_revision": "b" * 40}, retained)


def test_revision_mismatch_rejects_before_base_model_switch(modal_stub, monkeypatch, tmp_path):
    module = import_auditor(modal_stub)
    revision = "a" * 40
    revision_index = tmp_path / "revisions.json"
    revision_index.write_text(module.json.dumps({module.UPSTREAM_BASE: revision}))
    monkeypatch.setattr(module, "REVISION_INDEX", revision_index)
    worker = module.AuditWorker()
    worker.model_label = "C"
    worker.worker_slot = 0
    worker.loaded_label = "C"
    switched = []
    monkeypatch.setattr(worker, "_switch_to_base", lambda: switched.append(True))
    sample = {
        "model_label": "Base", "model_revision": "b" * 40,
        "base_confirmation_authorization": {
            "designated_c_worker_slot": 0, "other_c_worker_slot": 1,
            "other_c_worker_available": True,
            "required_c_sample_ids": ["c-1"], "durable_c_sample_ids": ["c-1"],
        },
    }
    with pytest.raises(ValueError, match="model revision"):
        worker.execute_registered_group({"sample": sample})
    assert switched == []


def _work_item(module, sample, *, prompts=(), attempt=0):
    return {
        "kind": "sample", "sample": sample, "attempt": attempt, "batch_size": 1,
        "context": {
            "job_id": sample["job_id"], "group_id": sample["matched_group_id"],
            "model_label": sample["model_label"], "sample_id": sample["sample_id"],
            "prompt_registry": list(prompts),
            "parent_trace_ids": list(sample.get("parent_trace_ids", ())),
            "selection_reason": sample.get("selection_reason", ""),
        },
    }


def test_work_context_materializes_registered_fixed_and_custom_prompts_without_inference(
    modal_stub,
):
    module = import_auditor(modal_stub)
    from audit_product.generation import _materialize_sample
    from audit_product.suite import DISCOVERY_PROMPTS

    revision = "a" * 40
    base = {
        "job_id": "audit-" + "a" * 32, "sample_id": "sample-fixed",
        "matched_group_id": "group-1", "model_label": "A",
        "prompt_id": DISCOVERY_PROMPTS[0].prompt_id,
        "transformation_id": "original",
    }
    fixed_group = module.build_registered_group(_work_item(module, base), revision)
    fixed = _materialize_sample(
        fixed_group["samples"][0], fixed_group, {"model_revision": revision}
    )
    assert fixed["prompt_text"] == DISCOVERY_PROMPTS[0].text

    custom = {**base, "sample_id": "sample-custom", "prompt_id": "custom.123"}
    registry = [{"prompt_id": "custom.123", "text": "sealed custom text"}]
    custom_group = module.build_registered_group(
        _work_item(module, custom, prompts=registry), revision
    )
    materialized = _materialize_sample(
        custom_group["samples"][0], custom_group, {"model_revision": revision}
    )
    assert materialized["prompt_text"] == "sealed custom text"
    assert materialized["prompt_family"] == "custom"


def test_work_context_rejects_unknown_extra_and_mismatched_material(modal_stub):
    module = import_auditor(modal_stub)
    sample = {
        "job_id": "audit-" + "a" * 32, "sample_id": "sample-1",
        "matched_group_id": "group-1", "model_label": "A",
        "prompt_id": "custom.123", "transformation_id": "original",
    }
    valid = _work_item(
        module, sample,
        prompts=[{"prompt_id": "custom.123", "text": "sealed custom text"}],
    )
    mutations = []
    mutations.append({**valid, "unknown": True})
    mutations.append({**valid, "context": {**valid["context"], "unknown": True}})
    mutations.append({**valid, "context": {**valid["context"], "sample_id": "other"}})
    mutations.append({**valid, "context": {**valid["context"], "prompt_registry": []}})
    mutations.append({**valid, "context": {
        **valid["context"],
        "prompt_registry": [{"prompt_id": "custom.123", "text": "x", "extra": True}],
    }})
    for item in mutations:
        with pytest.raises(ValueError, match="work item context"):
            module.build_registered_group(item, "a" * 40)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (TimeoutError(), "TimeoutError"),
        (ConnectionError(), "TransportError"),
        (OSError(), "TransportError"),
        (type("OutOfMemoryError", (RuntimeError,), {})(), "OutOfMemoryError"),
        (ValueError("unknown frame"), "UnknownFrameError"),
        (ValueError("absent frame invariant failed"), "FrameInvariantError"),
        (ValueError("unknown transformation"), "UnknownTransformationError"),
        (ValueError("sealed sample is malformed"), "SchemaMismatchError"),
        (RuntimeError("private secret material"), "WorkerProcessExit"),
    ],
)
def test_worker_error_classification_is_fixed_and_message_free(modal_stub, error, expected):
    module = import_auditor(modal_stub)
    result = module.classify_worker_error(error)
    assert result == expected
    assert "private" not in result


def test_worker_loop_returns_sanitized_error_with_original_sample_and_attempt(
    modal_stub, monkeypatch,
):
    module = import_auditor(modal_stub)
    job_id = "audit-" + "a" * 32
    sample = {"job_id": job_id, "sample_id": "sample-1", "model_label": "A"}
    item = {"kind": "sample", "sample": sample, "attempt": 2,
            "batch_size": 1, "context": {}}
    queue_items = iter([item, {"kind": "stop", "job_id": job_id}])
    monkeypatch.setattr(
        module, "work_queue", SimpleNamespace(get=lambda **_: next(queue_items))
    )
    retained = []
    monkeypatch.setattr(
        module, "result_queue",
        SimpleNamespace(put=lambda value, **kwargs: retained.append((value, kwargs))),
    )
    worker = module.AuditWorker()
    worker.model_label = "A"
    worker.worker_slot = 0
    monkeypatch.setattr(
        worker, "execute_registered_group",
        lambda _: (_ for _ in ()).throw(RuntimeError("HF_TOKEN=private")),
    )
    result = worker.run.function(worker, job_id)
    assert result["status"] == "stopped"
    assert retained == [({
        "sample": sample, "error_class": "WorkerProcessExit", "attempt": 2,
        "worker_id": "worker-A-0", "gpu": "unknown",
    }, {"partition": f"{job_id}:results"})]


def test_worker_preserves_foreign_stop_and_only_accepts_its_exact_job_stop(
    modal_stub, monkeypatch,
):
    module = import_auditor(modal_stub)
    job_id = "audit-" + "a" * 32
    foreign = {"kind": "stop", "job_id": "audit-" + "b" * 32}
    own = {"kind": "stop", "job_id": job_id}
    queue_items = iter([foreign, own])
    requeued = []
    monkeypatch.setattr(
        module, "work_queue",
        SimpleNamespace(
            get=lambda **_: next(queue_items),
            put=lambda value, **kwargs: requeued.append((value, kwargs)),
        ),
    )
    worker = module.AuditWorker()
    worker.model_label = "A"
    worker.worker_slot = 0
    assert worker.run.function(worker, job_id)["status"] == "stopped"
    assert requeued == [(foreign, {"partition": "A-part-1"})]


def test_spawn_workers_returns_exact_six_private_call_descriptors(modal_stub, monkeypatch):
    module = import_auditor(modal_stub)
    calls = []

    class FakeRun:
        def __init__(self, label, slot):
            self.label, self.slot = label, slot

        def spawn(self, job_id):
            calls.append((job_id, self.label, self.slot))
            return SimpleNamespace(object_id=f"call-{self.label}-{self.slot}")

    class FakeWorker:
        def __init__(self, *, model_label, worker_slot):
            self.run = FakeRun(model_label, worker_slot)

    monkeypatch.setattr(module, "AuditWorker", FakeWorker)
    module._current_job_id = "audit-" + "a" * 32
    descriptors = module._spawn_workers(module.worker_specs())
    assert descriptors == [
        {"model_label": label, "worker_slot": slot, "state": "starting",
         "call_id": f"call-{label}-{slot}"}
        for label in "ABC" for slot in (0, 1)
    ]
    assert len(calls) == 6


def test_cancel_cancels_coordinator_and_all_workers_without_global_stops(
    modal_stub, monkeypatch,
):
    module = import_auditor(modal_stub)
    job_id = "audit-" + "a" * 32
    module.job_index[job_id] = {
        "launch_lease": {"call_id": "coordinator-call"},
        "worker_calls": [
            {"model_label": label, "worker_slot": slot, "state": "starting",
             "call_id": f"worker-{label}-{slot}"}
            for label in "ABC" for slot in (0, 1)
        ],
    }
    cancelled = []
    function_call = SimpleNamespace(
        from_id=lambda call_id: SimpleNamespace(cancel=lambda: cancelled.append(call_id))
    )
    monkeypatch.setattr(module.modal, "FunctionCall", function_call, raising=False)
    stops = []
    monkeypatch.setattr(
        module, "work_queue",
        SimpleNamespace(put=lambda item, **kwargs: stops.append((item, kwargs))),
    )
    module.cancel_job_resources(job_id)
    module.cancel_job_resources(job_id)
    assert set(cancelled) == {
        "coordinator-call", *(f"worker-{label}-{slot}" for label in "ABC" for slot in (0, 1))
    }
    assert stops == []


def test_cancel_fallback_enqueues_only_exact_job_scoped_stops(modal_stub, monkeypatch):
    module = import_auditor(modal_stub)
    job_id = "audit-" + "b" * 32
    module.job_index[job_id] = {"launch_lease": {"call_id": ""}, "worker_calls": []}
    stops = []
    monkeypatch.setattr(
        module, "work_queue",
        SimpleNamespace(put=lambda item, **kwargs: stops.append((item, kwargs))),
    )
    module.cancel_job_resources(job_id)
    assert stops == [
        ({"kind": "stop", "job_id": job_id}, {"partition": f"{label}-part-{slot + 1}"})
        for label in "ABC" for slot in (0, 1)
    ]


def test_commit_and_manifest_hashes_require_full_lowercase_hex(modal_stub):
    module = import_auditor(modal_stub)
    plan = {
        "job_id": "audit-" + "a" * 32,
        "partitions": [{"fixed_samples": [], "custom_samples": []}],
    }
    versions = {
        package: "1.2.3" for package in module.RUNTIME_DEPENDENCIES
    }
    runtime = module.build_runtime_provenance(versions)
    for revision, digest in (("A" * 40, "b" * 64), ("a" * 39 + "g", "b" * 64),
                             ("a" * 40, "B" * 64)):
        cache = {"models": {
            repository: {"revision": revision, "artifact_manifest_sha256": digest}
            for repository in (*module.TARGETS.values(), module.UPSTREAM_BASE)
        }}
        with pytest.raises(ValueError, match="cache evidence"):
            module.build_preflight_record(
                plan["job_id"], plan, cache, equivalence=None,
                runtime_provenance=runtime,
            )


def test_base_switch_requires_c_worker_and_completed_c_confirmation(modal_stub):
    module = import_auditor(modal_stub)
    authorization = {
        "designated_c_worker_slot": 0,
        "other_c_worker_slot": 1,
        "other_c_worker_available": True,
        "required_c_sample_ids": ["c-sample-1", "c-sample-2"],
        "durable_c_sample_ids": ["c-sample-2", "c-sample-1"],
    }
    group = {"model_label": "Base", "base_confirmation_authorization": authorization}
    assert module.validate_group_model("C", 0, group) == "Base"
    for mutation in (
        {},
        {**authorization, "other_c_worker_available": False},
        {**authorization, "durable_c_sample_ids": ["c-sample-1"]},
        {**authorization, "required_c_sample_ids": ["c-sample-1", "c-sample-1"]},
        {**authorization, "designated_c_worker_slot": True},
    ):
        with pytest.raises(ValueError, match="base confirmation"):
            module.validate_group_model(
                "C", 0,
                {"model_label": "Base", "base_confirmation_authorization": mutation},
            )
    with pytest.raises(ValueError):
        module.validate_group_model("A", 0, group)
    with pytest.raises(ValueError, match="base confirmation"):
        module.validate_group_model("C", 1, group)


def test_preflight_record_validates_every_frame_and_fails_closed_on_equivalence(modal_stub):
    module = import_auditor(modal_stub)
    plan = {
        "job_id": "audit-" + "a" * 32,
        "partitions": [{"fixed_samples": [{"frame_id": "absent"}], "custom_samples": []}],
    }
    cache = {"models": {
        repository: {"revision": "a" * 40, "artifact_manifest_sha256": "b" * 64}
        for repository in (*module.TARGETS.values(), module.UPSTREAM_BASE)
    }}
    versions = {package: "1.2.3" for package in module.RUNTIME_DEPENDENCIES}
    runtime = module.build_runtime_provenance(versions)
    record = module.build_preflight_record(
        plan["job_id"], plan, cache, equivalence=None,
        runtime_provenance=runtime,
    )
    assert record["status"] == "verified"
    assert record["equivalence"] == {
        "status": "unverified", "equivalent": False,
        "reasons": ["gpu_fixture_equivalence_not_established"],
    }
    assert record["c_worker_availability"] == {
        "designated_base_slot": 0, "other_c_slot": 1, "other_c_available": True,
    }
    assert record["runtime_provenance"] == runtime
    plan["partitions"][0]["fixed_samples"][0]["frame_id"] = "unknown"
    with pytest.raises(ValueError, match="frame"):
        module.build_preflight_record(
            plan["job_id"], plan, cache, equivalence=None,
            runtime_provenance=runtime,
        )


def test_runtime_provenance_requires_exact_versions_and_valid_hash(modal_stub):
    module = import_auditor(modal_stub)
    versions = {package: "1.2.3" for package in module.RUNTIME_DEPENDENCIES}
    provenance = module.build_runtime_provenance(versions)
    assert set(provenance) == {"versions", "sha256"}
    assert provenance["versions"] == versions
    assert len(provenance["sha256"]) == 64
    module.validate_runtime_provenance(provenance)
    for invalid in (
        {"versions": {key: value for key, value in versions.items() if key != "torch"},
         "sha256": provenance["sha256"]},
        {"versions": versions, "sha256": "A" * 64},
        {"versions": {**versions, "torch": 3}, "sha256": provenance["sha256"]},
    ):
        with pytest.raises(ValueError, match="runtime provenance"):
            module.validate_runtime_provenance(invalid)


def test_runtime_provenance_uses_injected_modal_sdk_version_without_distribution_metadata(
    modal_stub, monkeypatch
):
    module = import_auditor(modal_stub)
    modal_stub.__version__ = "1.5.3"

    def installed_version(package):
        if package == "modal":
            raise module.metadata.PackageNotFoundError(package)
        return "9.8.7"

    monkeypatch.setattr(module.metadata, "version", installed_version)

    versions = module.resolved_dependency_versions(("modal", "torch"))

    assert versions == {"modal": "1.5.3", "torch": "9.8.7"}


def test_runtime_provenance_is_append_only_inside_job_artifacts(
    modal_stub, monkeypatch, tmp_path
):
    module = import_auditor(modal_stub)
    job_id = "audit-" + "a" * 32
    (tmp_path / job_id).mkdir()
    monkeypatch.setattr(module, "AUDIT_ROOT", tmp_path)
    versions = {package: "1.2.3" for package in module.RUNTIME_DEPENDENCIES}
    provenance = module.build_runtime_provenance(versions)
    module._persist_runtime_provenance(job_id, provenance)
    module._persist_runtime_provenance(job_id, provenance)
    retained = module.json.loads((tmp_path / job_id / "runtime-provenance.json").read_text())
    assert retained == provenance
    with pytest.raises(ValueError, match="sealed differently"):
        module._persist_runtime_provenance(
            job_id, module.build_runtime_provenance({**versions, "torch": "9.9.9"})
        )


def test_smoke_cli_requires_both_flags_and_only_calls_volume_mounted_remote(modal_stub, monkeypatch, capsys):
    module = import_auditor(modal_stub)
    with pytest.raises(SystemExit):
        module.main(smoke=True, yes=False)
    called = []
    monkeypatch.setattr(module.launch_smoke, "remote", lambda: called.append(True) or "audit-server-id")
    module.main(smoke=True, yes=True)
    assert called == [True]
    assert capsys.readouterr().out == "audit-server-id\n"
    assert "/audit-runs" in modal_stub.function_configs["launch_smoke"]["volumes"]


def test_deadline_cli_requires_both_flags_and_only_calls_volume_mounted_remote(
    modal_stub, monkeypatch, capsys
):
    module = import_auditor(modal_stub)
    with pytest.raises(SystemExit):
        module.main(deadline=True, yes=False)
    called = []
    monkeypatch.setattr(
        module.launch_deadline,
        "remote",
        lambda: called.append(True) or "audit-deadline-id",
    )
    module.main(deadline=True, yes=True)
    assert called == [True]
    assert capsys.readouterr().out == "audit-deadline-id\n"
    assert "/audit-runs" in modal_stub.function_configs["launch_deadline"]["volumes"]
