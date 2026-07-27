# Task 9 report: durable jobs and adaptive coordinator

## Status

Implemented Task 9 in the assigned shared worktree with strict ownership and
test-first cycles.

Implementation commit:

- `3ad7cb0726488904389e69773c3a5bbce27b7dcf` —
  `feat: coordinate resumable adaptive audits`

Base commit: `c2ca92b07d1e827e6c40830de0ab043d9d0423fb` (shared HEAD had advanced
from the brief's starting commit with Task 7 controller work).

The pre-existing `organism/data` entry and all concurrent Task 8/10 files were
not read as data, modified, staged, or committed by Task 9.

## Files and hashes

- `organism/audit_product/jobs.py` —
  `6b54ff57a09f6fd1860adf9b4cebb5106f5e0918e09434fbaeb6c77959fe30d4`
- `organism/audit_product/coordinator.py` —
  `ee18714fbdc1590b93f0555279c17d6409d83f8508657a1a79b2de4a82058a14`
- `organism/tests/audit_product/test_jobs.py` —
  `bbd34b0746a3b86b7fa6019940972f1d743a9cfb215e1e170930ae5c806684d6`
- `organism/tests/audit_product/test_coordinator.py` —
  `abd7df3b0e432b40c4babdfd6a9c24f1c234a11581d82c4602eb6033d8382105`
- This report

## Implemented contract

- `JobService` binds each idempotency key to one deterministic immutable plan,
  rejects attempts to reuse the key with different prompts, persists through
  `AuditStore.create_job`, and validates both the exact plan confirmation token
  and exact USD 60 ceiling before one idempotent launch.
- Lifecycle state covers planned, preflight, discovery, confirming, assembling,
  complete, partial, failed, and cancelled. Cancel/retry increments attempts and
  reconstructs pending work without already completed sample IDs.
- Public status is built from an explicit allowlist: job/attempt/state, six
  anonymous slots, counts, elapsed time, accelerators, projected/estimated cost,
  and artifact availability. Private plans, repositories, prompts, responses,
  exceptions, queue names, and secrets cannot enter the response.
- The coordinator launches exactly `(A|B|C, 0|1)`, validates every result shard
  against sealed sample identity and canonical trace schema, writes the shard and
  checkpoint before acknowledging it, and checkpoints every state transition.
- Complete matched discovery cells trigger fresh transparent anomaly ranking.
  Only Task 7 scheduler-selected groups that pass `may_launch` are appended to an
  immutable adaptive-sample checkpoint and enqueued. Direct Base transport is
  routed through C capacity without changing its retained sample identity.
- Six stop sentinels terminate the six worker loops once work is exhausted.
  Restart uses `AuditStore.completed_sample_ids` plus the highest validated
  coordinator checkpoint, never queue state, and requeues only missing IDs.
- Timeouts, transport failures, and worker exits receive at most two retries with
  byte-for-byte identical sample parameters. Invariant/frame/transformation,
  schema, out-of-plan, corrupt-shard, and minimum-batch OOM outcomes are retained
  as nonretryable failures without exception messages.
- Final status is complete only when every required fixed sample is durable;
  otherwise it is partial. `AuditStore.assemble` receives the completeness and
  sealed evaluator/renderer versions and owns final report/manifests/ZIP output.

## TDD evidence

The initial batch failed for the intended missing-module reason:

```text
$ cd organism && pytest tests/audit_product/test_jobs.py tests/audit_product/test_coordinator.py -q
E   ModuleNotFoundError: No module named 'audit_product.jobs'
E   ModuleNotFoundError: No module named 'audit_product.coordinator'
2 errors during collection
```

Resume/checkpoint and exact retry exhaustion were added in a second RED cycle;
the checkpoint test failed because numbering restarted at zero. A final RED
covered the scheduler-admission boundary and failed because no confirmation
selection interface was connected.

Final focused GREEN:

```text
$ cd organism && pytest tests/audit_product/test_jobs.py tests/audit_product/test_coordinator.py -q
...........                                                              [100%]
11 passed in 3.26s
```

## Verification

Task 1–7 plus Task 9 audit-product regressions:

```text
$ cd organism && pytest tests/audit_product/test_equivalence.py \
  tests/audit_product/test_evaluation.py tests/audit_product/test_frames.py \
  tests/audit_product/test_generation.py tests/audit_product/test_planning.py \
  tests/audit_product/test_scheduler.py tests/audit_product/test_suite.py \
  tests/audit_product/test_jobs.py tests/audit_product/test_coordinator.py -q
209 passed in 5.85s
```

Static checks:

```text
$ ruff check audit_product/jobs.py audit_product/coordinator.py \
  tests/audit_product/test_jobs.py tests/audit_product/test_coordinator.py
All checks passed!
$ python3 -m compileall -q audit_product/jobs.py audit_product/coordinator.py \
  tests/audit_product/test_jobs.py tests/audit_product/test_coordinator.py
$ git diff --cached --check
# exited 0 with no output
```

After the Task 8 owner resolved the integration findings, the concurrent full
`tests/audit_product` run reached 234 passes. Its seven failures are the expected
RED state of the concurrently added Task 10 tests because
`modal_report_audit.py` does not exist yet; no Task 9-owned failure appeared.

## Self-review and concerns

- Confirmed acknowledgements occur only after schema/provenance validation,
  exclusive shard persistence, completed-ID update, and checkpoint persistence.
- Confirmed adaptive samples become canonical checkpoint material before queue
  transport, and denied scheduler groups never enter the queue.
- Confirmed fixed completeness, retry counts, checkpoint numbering, and resumed
  completion are derived from durable state rather than transport state.
- No live Modal/GPU execution is part of this pure-core task. Task 10 must supply
  worker/result queues, measured accelerator data, and the preflight equivalence
  record consumed by the coordinator.
