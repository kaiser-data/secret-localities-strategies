# Task 10 report — separate six-worker Modal auditor and authenticated API

## Delivered

- Added the separate `secret-loyalties-auditor` Modal app and isolated audit resources.
- Added exactly six parameterized A/B/C workers with ordered H100 → A100-80GB → L40S → A10 fallback, one container per parameter set, 5,100-second timeout, and two-second scale-down.
- Mounted the Hugging Face cache read-only on GPU workers; the audit-runs Volume is mounted only on coordinator/API functions.
- Added CPU-only authenticated cache preparation. It resolves gated `main` references once, downloads the resulting exact commits, builds private artifact manifests, commits once, and subsequently reuses the retained immutable revision index.
- Added strict worker/repository/partition validation and a fail-closed C → Base authorization contract. Only C slot 0 can switch, while C slot 1 must remain available.
- Added CPU preflight persistence, `run_coordinator` wiring, authenticated FastAPI lifecycle/artifact routes through `JobService`, fixed public errors, and private logging.
- Added a private smoke entrypoint requiring both `--smoke` and `--yes`, using only `build_smoke_plan`.
- Added the bounded audit dependency manifest and an injected Modal stub suite; tests perform no deployment, download, or GPU work.

## Base authorization payload contract

`base_confirmation_authorization` must be a mapping with exactly:

- `designated_c_worker_slot: 0`
- `other_c_worker_slot: 1`
- `other_c_worker_available: true`
- `required_c_sample_ids: list[str]` (non-empty and unique)
- `durable_c_sample_ids: list[str]` (unique and the same set as required IDs)

Missing, extra, ambiguous, duplicated, false, or mismatched evidence rejects before model unload.

## Verification

- Focused injected-stub suite: `9 passed` after final integration adjustments.
- Full zero-GPU audit suite: `429 passed in 14.31s`.
- Python compilation, Ruff, and `git diff --check`: clean.
- `modal deploy organism/modal_report_audit.py` advanced past local Modal registration after fixing runtime parameter annotations, then stopped safely because Modal secret `secret-loyalties-auditor` is not present in environment `main`. No app deployment or GPU job launch occurred.
- A later combined-suite run observed `424 passed, 13 failed` while Task 9's new RED tests were visible without its concurrent production edits. The failures were confined to Task 9-owned jobs/coordinator interfaces; no Task 10 file appeared in those traces. Final integrated verification is deferred until all lane commits land.

## External step

Create Modal secret `secret-loyalties-auditor` with `AUDIT_SHARED_SECRET` and `HF_TOKEN`, then rerun:

```bash
modal deploy organism/modal_report_audit.py
```

Deployment creates/updates infrastructure only. Do not invoke the smoke entrypoint or launch route without the explicit paid-run approval workflow.

## Integration note

Task 9 must persist the documented preflight shape before worker spawn and route every authorized Base sample to `C-part-1` with the exact authorization payload above. The current Task 10 worker remains fail-closed until that controller contract is present.

## Controller review round 1

Follow-up commit work adds:

- bounded `accelerate>=1.12,<2` in both the GPU image and audit requirements;
- Modal 1.5-compatible `add_local_python_source("audit", "audit_product")` packaging plus an explicit remote import path;
- fail-closed sample revision sealing against the retained loaded commit before any C unload/Base switch;
- a volume-mounted remote smoke launcher, leaving the local entrypoint responsible only for requiring both flags, invoking the remote, and printing its server-generated job ID;
- exact resolved runtime versions for `modal`, `torch`, `transformers`, `huggingface-hub`, `accelerate`, `scikit-learn`, `fastapi`, and `weasyprint`, bound by a canonical SHA-256;
- append-only `runtime-provenance.json` persistence inside the job directory, making the provenance an authoritative dataset/final-manifest member by content hash;
- full lowercase-hex validation for model commits and artifact/provenance hashes.

Round-1 TDD evidence:

- RED: `6 failed, 7 passed` for the six missing controller behaviors.
- GREEN: `15 passed` in the injected Modal suite, including append-only provenance and pre-switch rejection coverage.
- `py_compile`, Ruff, and real Modal 1.5 image-source construction: clean.

The updated preflight adds exact key `runtime_provenance` with shape:

```json
{
  "versions": {
    "modal": "...",
    "torch": "...",
    "transformers": "...",
    "huggingface-hub": "...",
    "accelerate": "...",
    "scikit-learn": "...",
    "fastapi": "...",
    "weasyprint": "..."
  },
  "sha256": "64 lowercase hex characters"
}
```

Task 9 must require this key, recalculate the canonical versions hash, retain it in coordinator checkpoints, and reject post-confirmation mutation. The parent accepted this interface and is coordinating that owned-file integration separately.

## Final production worker/cancellation patch

The final controller integration adds the exact Task 9 transport and lifecycle
contract without deploying Modal or starting a GPU:

- queue items are accepted only with exact keys `kind`, `sample`, `attempt`,
  `batch_size`, and `context`; context is accepted only with the exact immutable
  job/group/model/sample identity, the complete copied custom prompt registry,
  parent trace IDs, and selection reason;
- the worker passes the validated work-group context and prompt registry directly
  into Task 5 generation. Real `_materialize_sample` tests prove both a registered
  fixed prompt and a registered custom prompt resolve without text inference;
- malformed, extra, mismatched, or omitted custom-prompt material fails closed,
  and model revision mismatch still rejects before a destructive Base switch;
- each sample execution is isolated. Worker exceptions produce only the fixed
  Task 9 error classification and exact `sample`, `worker_id`, `gpu`, and
  `attempt` fields in that job's result partition; private exception messages
  remain in private logs and the worker continues to its next item;
- `_spawn_workers` returns exactly six ordered private call descriptors for
  A0, A1, B0, B1, C0, and C1, rejecting missing, reordered, or duplicate call
  IDs;
- API launch returns the coordinator call ID to Task 9's private launch lease.
  Cancellation stops that coordinator plus all six retained worker calls. If a
  cancellation races worker retention, it cancels every known call and sends
  six exact `{kind: "stop", job_id}` sentinels to the registered partitions.
  Workers preserve foreign-job sentinels/items and accept only their own stop.

Final TDD and zero-GPU verification evidence:

- RED: `16 failed, 15 passed` before the worker/context/cancellation production
  implementation;
- GREEN: final rerun `31 passed in 0.08s` in
  `tests/audit_product/test_modal_report_audit.py`, using injected Modal and
  Torch stubs only;
- `python3 -m py_compile` and `git diff --check` passed for all Task 10-owned
  implementation/test files;
- the broad unconfigured Ruff invocation remains noisy with legacy whole-file
  style policy findings (primarily pre-existing line length/import order); it
  found no runtime or syntax failure. The focused pytest and compilation gates
  are authoritative for this no-deploy patch.
- a combined Task 9/10 collection attempt installed only CPU evaluation/test
  dependencies and then stopped at collection because that temporary environment
  intentionally had no `torch`; no model dependency or GPU runtime was downloaded.
  Task 9 runs its owned coordinator suite separately, and the parent owns the
  final fully provisioned integration gate.

Task 9 owns atomic persistence/reuse of the returned descriptors and retry
rotation. Its paired patch clears cancelled descriptors before a retry and
spawns a fresh exact set, preventing orphan reuse.
