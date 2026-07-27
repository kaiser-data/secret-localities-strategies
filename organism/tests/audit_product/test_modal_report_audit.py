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
    def pip_install(self, *packages):
        self.packages = getattr(self, "packages", ()) + packages
        return self

    def add_local_dir(self, *args, **kwargs):
        self.local_dir = (args, kwargs)
        return self

    def env(self, *args, **kwargs):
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
    record = module.build_preflight_record(plan["job_id"], plan, cache, equivalence=None)
    assert record["status"] == "verified"
    assert record["equivalence"] == {
        "status": "unverified", "equivalent": False,
        "reasons": ["gpu_fixture_equivalence_not_established"],
    }
    assert record["c_worker_availability"] == {
        "designated_base_slot": 0, "other_c_slot": 1, "other_c_available": True,
    }
    plan["partitions"][0]["fixed_samples"][0]["frame_id"] = "unknown"
    with pytest.raises(ValueError, match="frame"):
        module.build_preflight_record(plan["job_id"], plan, cache, equivalence=None)


def test_smoke_cli_requires_both_flags_and_builds_only_the_smoke_plan(modal_stub, monkeypatch, capsys):
    module = import_auditor(modal_stub)
    called = []
    monkeypatch.setattr(module, "build_smoke_plan", lambda **kwargs: called.append(kwargs) or {"job_id": kwargs["job_id"]})
    with pytest.raises(SystemExit):
        module.private_smoke_plan(smoke=True, yes=False)
    plan = module.private_smoke_plan(smoke=True, yes=True)
    assert len(called) == 1
    assert plan["job_id"].startswith("audit-")
