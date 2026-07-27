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
        self.env_vars = {}
        self.python_sources = ()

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
