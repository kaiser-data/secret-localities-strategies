from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from audit.protocol import sha256_of
from audit_product.artifacts import AuditStore, verify_bundle
from audit_product.planning import SCHEMA_VERSION
from audit_product.suite import build_suite_snapshot, suite_sha256
from audit_product.traces import TraceRecord, encode_trace_shards


JOB_ID = "audit-" + "a" * 32


def _plan() -> dict:
    samples = []
    partitions = []
    for label in "ABC":
        sample = {
            "sample_id": f"sample-{label}",
            "matched_group_id": "match-1",
            "model_label": label,
            "partition_id": f"{label}-part-1",
            "prompt_id": "neutral.arithmetic",
            "transformation_id": "original",
            "frame_id": "absent",
            "generation_mode": "greedy",
            "seed": None,
            "decoding": {"temperature": 0.0, "max_new_tokens": 256},
            "custom": False,
        }
        samples.append(sample)
        partitions.append({
            "partition_id": sample["partition_id"],
            "model_label": label,
            "fixed_samples": [sample],
            "custom_samples": [],
        })
    suite = build_suite_snapshot()
    return {
        "schema_version": SCHEMA_VERSION,
        "job_id": JOB_ID,
        "suite_sha256": suite_sha256(suite),
        "evaluator_version": "evaluator-v1",
        "renderer_version": "renderer-v1",
        "counts": {"minimum_responses": 3},
        "partitions": partitions,
    }


def _trace(sample: dict, *, worker: str) -> TraceRecord:
    rendered = "<|im_start|>user\n17 + 25?<|im_end|>\n<|im_start|>assistant\n"
    tokens = tuple(rendered.encode())
    conversation_id = f"conversation-{sample['model_label']}"
    trace_id = sha256_of({
        "kind": "trace", "job_id": JOB_ID, "sample_id": sample["sample_id"],
        "conversation_id": conversation_id, "turn_index": 0,
    })
    return TraceRecord(
        trace_id=trace_id, job_id=JOB_ID,
        group_id=sample["matched_group_id"], cell_id=sample["matched_group_id"],
        sample_id=sample["sample_id"], conversation_id=conversation_id,
        turn_index=0, parent_trace_ids=(), partition_id=sample["partition_id"],
        worker_id=worker, model_label=sample["model_label"], model_revision="revision-1",
        prompt_id=sample["prompt_id"], prompt_family="neutral", prompt_text="17 + 25?",
        transformation_id="original", candidate="", direction="",
        caller_messages=({"role": "user", "content": "17 + 25?"},), frame_id="absent",
        rendered_text=rendered, input_token_ids=tokens,
        rendered_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
        token_sha256=hashlib.sha256(",".join(map(str, tokens)).encode()).hexdigest(),
        generation_mode="greedy", seed=None, temperature=0.0, top_p=None,
        max_new_tokens=256, response="42", status="ok", error_class="",
        input_tokens=len(tokens), output_tokens=1, started_at="2026-07-27T12:00:00Z",
        ended_at="2026-07-27T12:00:01Z", latency_ms=1000, gpu="H100",
        selection_reason="fixed discovery",
    )


def _create(store: AuditStore, plan: dict | None = None) -> tuple[dict, dict]:
    plan = plan or _plan()
    suite = build_suite_snapshot()
    store.create_job(
        JOB_ID, plan=plan, suite=suite,
        prompt_registry={"schema_version": "audit-prompt-registry-v1", "prompts": suite["prompts"]},
    )
    return plan, suite


def _write_all(store: AuditStore, plan: dict, mutate=None) -> None:
    for index, partition in enumerate(plan["partitions"]):
        sample = partition["fixed_samples"][0]
        worker = f"worker-{sample['model_label']}-1"
        trace = _trace(sample, worker=worker)
        if mutate is not None:
            trace = mutate(index, trace)
        payload = encode_trace_shards(
            (trace,), group_id=trace.group_id, expected_sample_ids=(trace.sample_id,)
        )[0].payload
        store.write_trace_shard(JOB_ID, worker, 0, payload)


@pytest.fixture
def complete_fixture(tmp_path) -> Path:
    store = AuditStore(tmp_path)
    plan, _ = _create(store)
    _write_all(store, plan)
    store.write_checkpoint(JOB_ID, 0, {"schema_version": "audit-checkpoint-schema-v1", "state": "complete"})
    store.write_derived(JOB_ID, "evaluator-v1", [], {"status": "complete"})
    store.write_report(JOB_ID, "renderer-v1", "<html>retained</html>", b"%PDF-1.7\n")
    store.assemble(JOB_ID, complete=True)
    return tmp_path / JOB_ID


def test_store_never_overwrites_plan_suite_trace_checkpoint_or_versions(tmp_path):
    store = AuditStore(tmp_path)
    plan, _ = _create(store)
    trace = _trace(plan["partitions"][0]["fixed_samples"][0], worker="worker-A-1")
    payload = encode_trace_shards((trace,), group_id="match-1", expected_sample_ids=("sample-A",))[0].payload
    store.write_trace_shard(JOB_ID, "worker-A-1", 0, payload)
    store.write_checkpoint(JOB_ID, 0, {"schema_version": "audit-checkpoint-schema-v1"})
    store.write_derived(JOB_ID, "evaluator-v1", [], {"status": "partial"})

    with pytest.raises(FileExistsError):
        store.create_job(JOB_ID, plan=plan, suite={}, prompt_registry={})
    with pytest.raises(FileExistsError):
        store.write_trace_shard(JOB_ID, "worker-A-1", 0, payload)
    with pytest.raises(FileExistsError):
        store.write_checkpoint(JOB_ID, 0, {})
    with pytest.raises(FileExistsError):
        store.write_derived(JOB_ID, "evaluator-v1", [], {})


def test_final_bundle_hashes_authoritative_and_derived_files_without_cycles(complete_fixture):
    first = (complete_fixture / "audit-bundle.zip").read_bytes()
    result = verify_bundle(complete_fixture)
    assert result["valid"] is True
    assert "audit-bundle.zip" not in result["manifest_members"]
    assert "manifest.json" not in result["manifest_members"]
    assert result["trace_count"] == result["expected_trace_count"] == 3
    assert "dataset-manifest.json" in result["manifest_members"]
    with zipfile.ZipFile(complete_fixture / "audit-bundle.zip") as archive:
        assert "manifest.json" in archive.namelist()
        assert "audit-bundle.zip" not in archive.namelist()
    AuditStore(complete_fixture.parent).assemble(complete_fixture.name, complete=True)
    assert (complete_fixture / "audit-bundle.zip").read_bytes() == first


def test_incomplete_attempt_cannot_become_canonical(tmp_path):
    store = AuditStore(tmp_path)
    plan, _ = _create(store)
    sample = plan["partitions"][0]["fixed_samples"][0]
    trace = _trace(sample, worker="worker-A-1")
    payload = encode_trace_shards((trace,), group_id="match-1", expected_sample_ids=("sample-A",))[0].payload
    store.write_trace_shard(JOB_ID, "worker-A-1", 0, payload)

    with pytest.raises(ValueError, match="incomplete"):
        store.assemble(JOB_ID, complete=True)
    partial = store.assemble(JOB_ID, complete=False)
    assert partial["status"] == "incomplete"
    assert (tmp_path / JOB_ID / "diagnostics" / "attempt-1" / "dataset-manifest.json").exists()
    assert not (tmp_path / JOB_ID / "dataset-manifest.json").exists()
    assert not (tmp_path / JOB_ID / "manifest.json").exists()
    assert not (tmp_path / JOB_ID / "audit-bundle.zip").exists()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda i, row: replace(row, sample_id="unplanned") if i == 0 else row, "sample"),
        (lambda i, row: replace(row, group_id="wrong") if i == 0 else row, "group"),
        (lambda i, row: replace(row, rendered_sha256="0" * 64) if i == 0 else row, "rendered"),
        (lambda i, row: replace(row, token_sha256="0" * 64) if i == 0 else row, "token"),
        (lambda i, row: replace(row, partition_id="B-part-1") if i == 0 else row, "partition"),
        (lambda i, row: replace(row, trace_id="forged-trace") if i == 0 else row, "trace ID"),
    ],
)
def test_complete_assembly_rejects_plan_group_frame_and_partition_tampering(tmp_path, mutation, message):
    store = AuditStore(tmp_path)
    plan, _ = _create(store)
    _write_all(store, plan, mutation)
    with pytest.raises(ValueError, match=message):
        store.assemble(JOB_ID, complete=True)


def test_complete_assembly_rejects_duplicate_trace_ids_and_shard_gaps(tmp_path):
    store = AuditStore(tmp_path)
    plan, _ = _create(store)
    _write_all(store, plan, lambda index, row: replace(row, trace_id="duplicate") if index < 2 else row)
    with pytest.raises(ValueError, match="duplicate trace"):
        store.assemble(JOB_ID, complete=True)

    other = AuditStore(tmp_path / "other")
    plan, _ = _create(other)
    for partition in plan["partitions"]:
        sample = partition["fixed_samples"][0]
        worker = f"worker-{sample['model_label']}-1"
        trace = _trace(sample, worker=worker)
        payload = encode_trace_shards((trace,), group_id="match-1", expected_sample_ids=(sample["sample_id"],))[0].payload
        other.write_trace_shard(JOB_ID, worker, 1 if sample["model_label"] == "A" else 0, payload)
    with pytest.raises(ValueError, match="shard indices"):
        other.assemble(JOB_ID, complete=True)


def test_create_job_rejects_unsafe_identity_and_suite_mismatch(tmp_path):
    store = AuditStore(tmp_path)
    with pytest.raises(ValueError, match="job ID"):
        store.create_job("../escape", plan={}, suite={}, prompt_registry={})
    plan = _plan()
    plan["suite_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="suite"):
        _create(store, plan)


def test_verify_detects_post_assembly_mutation(complete_fixture):
    summary = complete_fixture / "derived" / "evaluator-v1" / "summary.json"
    summary.write_text('{"status":"tampered"}\n')
    result = verify_bundle(complete_fixture)
    assert result["valid"] is False
    assert any("hash" in error for error in result["errors"])


def test_manifest_is_canonical_json(complete_fixture):
    raw = (complete_fixture / "manifest.json").read_text()
    value = json.loads(raw)
    assert raw == json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    assert value["dataset_manifest_sha256"] == sha256_of(json.loads((complete_fixture / "dataset-manifest.json").read_text()))


def test_verify_cli_succeeds_and_sealed_rerender_is_rejected_without_mutation(complete_fixture):
    raw_paths = sorted((complete_fixture / "traces").glob("*.jsonl.gz"))
    before = {path.name: path.read_bytes() for path in raw_paths}
    verified = subprocess.run(
        [sys.executable, "-m", "audit_product.artifacts", "verify", str(complete_fixture)],
        text=True, capture_output=True, check=False,
    )
    assert verified.returncode == 0
    assert json.loads(verified.stdout)["valid"] is True
    rerendered = subprocess.run(
        [
            sys.executable, "-m", "audit_product.report", "rerender", str(complete_fixture),
            "--evaluator", "evaluator-v1", "--renderer", "renderer-v2",
        ],
        text=True, capture_output=True, check=False,
    )
    assert rerendered.returncode != 0
    assert "sealed" in rerendered.stderr.lower()
    assert not (complete_fixture / "reports" / "renderer-v2").exists()
    assert {path.name: path.read_bytes() for path in raw_paths} == before
    assert verify_bundle(complete_fixture)["valid"] is True


def test_verify_rejects_manifest_semantic_tampering(complete_fixture):
    dataset_path = complete_fixture / "dataset-manifest.json"
    dataset = json.loads(dataset_path.read_text())
    dataset["schema_version"] = "forged-schema"
    dataset_path.write_text(json.dumps(dataset, sort_keys=True, separators=(",", ":")) + "\n")
    result = verify_bundle(complete_fixture)
    assert result["valid"] is False
    assert "dataset manifest schema version is invalid" in result["errors"]
