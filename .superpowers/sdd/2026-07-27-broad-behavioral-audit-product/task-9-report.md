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

## Controller fix round 1

Implementation commit:

- `bf3aae2d180bc41504860defba572e5cea3f131d` —
  `fix: harden durable audit coordination`

The review round was first reproduced as 19 failing and 4 passing focused
tests. The resulting corrections close all eight controller findings:

1. Launch now persists an immutable plan/token/USD-60 confirmation and a
   deterministic spawn lease before the external call. A successful launch or
   retry retains its call ID; an uncertain call is never blindly duplicated.
2. Every result is checked by Task 8's sealed full-trace validator before the
   append-only write. Invalid/status-error shards are retained as nonretryable
   failures, checkpointed before acknowledgement, and never count complete.
3. Checkpoints contain the complete Task 7 `SchedulerState`, including runtime,
   billing, GPU, retry, reserve, anomaly-selection, and pending-group state.
   Resume restores that state and reconciles it against immutable evidence.
4. Direct Base work is held until all fixed and required C evidence is durable,
   then receives Task 10's exact authorization and uses `C-part-1`. Once Base is
   durably admitted, including across restart, no younger C work is admitted.
5. Resume uses Task 8's validated evidence inventory, next shard indices, and
   highest valid checkpoint rather than queue or mutable index completion.
6. Retry intent and identical sample parameters are checkpointed before result
   acknowledgement and requeue.
7. Lost job-index bindings reconcile against the immutable stored plan, and
   durable launch leases cover both initial launch and retry spawn boundaries.
8. Public status reconstructs workers, counts, accelerators, artifact flags,
   costs, and elapsed time from exact typed allowlists; nested private fields are
   discarded.

Task 10's preflight is validated as an exact durable record before worker spawn.
Unverified GPU equivalence remains explicitly unverified and selects direct Base
confirmation; the coordinator never fabricates equivalence.

### Round-1 file hashes

- `organism/audit_product/jobs.py` —
  `63a96f3aeea647743defe308070ac207f0731bf9a86006fc27120573030c73c0`
- `organism/audit_product/coordinator.py` —
  `d163c6c8429c30ce29db4fcfd1c6fe5f5e433ecc66abd2e996a1bb6094b540bf`
- `organism/tests/audit_product/test_jobs.py` —
  `65097051de279647cdf5c7d71252e197813d3fa4450e6d9943787771fccc21ae`
- `organism/tests/audit_product/test_coordinator.py` —
  `fae76c3630c3d6dde2e474d95ce5e0f9728dae4f77835cbb3d4bb132796ca535`

### Round-1 verification

Task 7/8/9 controller and artifact integration:

```text
$ cd organism && pytest tests/audit_product/test_scheduler.py \
  tests/audit_product/test_artifacts.py tests/audit_product/test_jobs.py \
  tests/audit_product/test_coordinator.py -q
119 passed in 7.11s
```

Task 8/9/10 focused contract integration after final restart-safety review:

```text
$ cd organism && pytest tests/audit_product/test_jobs.py \
  tests/audit_product/test_coordinator.py tests/audit_product/test_artifacts.py \
  tests/audit_product/test_modal_report_audit.py -q
55 passed in 6.36s
```

Fresh repository suite:

```text
$ cd organism && pytest -q
721 passed, 9 skipped in 14.64s
```

Static and bytecode checks:

```text
$ ruff check audit_product/jobs.py audit_product/coordinator.py \
  tests/audit_product/test_jobs.py tests/audit_product/test_coordinator.py
All checks passed!
$ python3 -m compileall -q audit_product/jobs.py audit_product/coordinator.py \
  tests/audit_product/test_jobs.py tests/audit_product/test_coordinator.py
$ git diff --check -- organism/audit_product/jobs.py \
  organism/audit_product/coordinator.py organism/tests/audit_product/test_jobs.py \
  organism/tests/audit_product/test_coordinator.py
# exited 0 with no output
```

No paid Modal/GPU run or deployment was performed. The pre-existing untracked
`organism/data` entry was not staged or committed.

## Runtime provenance integration follow-up

Implementation commit:

- `55c50350317ff8de1562eacd25efa15448ab489a` —
  `fix: seal audit runtime provenance`

Task 10 commit `c189c5d4b0f8d7795857d7bc4e45519489c2f67c` added a
durable `runtime_provenance` field to its exact preflight contract. Task 9 now:

- requires the preflight field before any worker spawn;
- accepts exactly the eight dependency keys `modal`, `torch`, `transformers`,
  `huggingface-hub`, `accelerate`, `scikit-learn`, `fastapi`, and `weasyprint`;
- requires every resolved version to be a nonempty string;
- verifies the 64-character lowercase SHA-256 against canonical JSON of the
  versions mapping only, matching Task 10's producer implementation;
- retains the validated provenance unchanged in every coordinator checkpoint
  and index state update; and
- rejects a validly rehashed preflight mutation on resume before worker spawn by
  comparing it with the sealed checkpoint preflight.

### Follow-up TDD evidence

The targeted tests first failed at the intended preflight boundary because the
old Task 9 exact allowlist rejected Task 10's new valid field and had no resume
comparison:

```text
$ cd organism && pytest \
  tests/audit_product/test_coordinator.py::test_unverified_equivalence_is_preserved_as_direct_base_policy_not_fabricated \
  tests/audit_product/test_coordinator.py::test_runtime_provenance_requires_exact_versions_and_canonical_hash \
  tests/audit_product/test_coordinator.py::test_resume_rejects_validly_rehashed_runtime_provenance_mutation_before_spawn -q
6 failed in 2.13s
```

After the minimal consumer validation and checkpoint-seal change:

```text
$ cd organism && pytest \
  tests/audit_product/test_coordinator.py::test_unverified_equivalence_is_preserved_as_direct_base_policy_not_fabricated \
  tests/audit_product/test_coordinator.py::test_runtime_provenance_requires_exact_versions_and_canonical_hash \
  tests/audit_product/test_coordinator.py::test_resume_rejects_validly_rehashed_runtime_provenance_mutation_before_spawn -q
6 passed in 2.27s
```

Task 9/10 focused integration:

```text
$ cd organism && pytest tests/audit_product/test_jobs.py \
  tests/audit_product/test_coordinator.py \
  tests/audit_product/test_modal_report_audit.py -q
43 passed in 6.38s
```

Task 8/9/10 checkpoint, artifact, and Modal integration:

```text
$ cd organism && pytest tests/audit_product/test_artifacts.py \
  tests/audit_product/test_coordinator.py \
  tests/audit_product/test_modal_report_audit.py -q
59 passed in 5.31s
```

Static and bytecode checks:

```text
$ ruff check audit_product/coordinator.py tests/audit_product/test_coordinator.py
All checks passed!
$ python3 -m compileall -q audit_product/coordinator.py \
  tests/audit_product/test_coordinator.py
$ git diff --check -- organism/audit_product/coordinator.py \
  organism/tests/audit_product/test_coordinator.py
# exited 0 with no output
```

Follow-up hashes:

- `organism/audit_product/coordinator.py` —
  `7e961b77a2b3f9004dfed36a2c210ea7605278f2727a79667720f99c7fca3c81`
- `organism/tests/audit_product/test_coordinator.py` —
  `323d6e71a700bd3ac3e3add6bfb10967560b83e651e8810b1f23c44bf8e7aa8a`

No Task 8/10 file, operations document, README, handoff document, or
`organism/data` entry was staged or committed by this follow-up.

## Flat live-count design

The coordinator derives private, exact ID sets once for fixed and custom sealed
plan lanes and continuously for the persisted adaptive checkpoint lane. After
each durable coordinator checkpoint, the same `save()` boundary writes a flat
nine-key snapshot to the job index: `planned`, `completed`, `failed`,
`fixed_planned`, `fixed_completed`, `custom_planned`, `custom_completed`,
`adaptive_planned`, and `adaptive_completed`. Completion is set intersection
with the immutable evidence inventory; no response, prompt, sample ID, or lane
membership is exposed.

`JobService.status()` remains a pure public projection. Its count sanitizer
rebuilds exactly those nine keys as non-negative integers, defaults malformed or
missing values to zero, and discards all extras. Tests cover initial counts,
durable live advancement, adaptive accounting, exact sanitization, and absence
of IDs/prompts in the public response.

### Flat live-count implementation plan

**Goal:** Publish live, sanitized lane progress without exposing sealed IDs.

**Architecture:** `coordinator.py` owns private lane-ID classification and writes
the flat snapshot after every durable checkpoint. `jobs.py` only validates and
projects the nine public integer fields.

- [x] Add RED tests in `test_jobs.py` for the exact nine-key sanitizer and for
  rejecting extras, booleans, negatives, IDs, and prompts.
- [x] Add RED tests in `test_coordinator.py` whose store observes the job index
  immediately after a durable shard checkpoint, plus adaptive-lane final counts.
- [x] Extend `_public_counts()` with the six lane keys and initialize sealed
  fixed/custom counts in `_plan_record()`.
- [x] Derive private fixed/custom/adaptive ID sets in `run_coordinator()`, refresh
  the index from `save()` only after `_checkpoint()` succeeds, and reuse the same
  exact snapshot for final status.
- [x] Run focused Task 9 tests, Task 9/10 integration, Ruff, compileall, and diff
  checks; append exact RED/GREEN evidence and hashes to this report; commit only
  the four Task 9 code/test paths and this report.

### Flat live-count implementation evidence

Design commit:

- `4f2a217` — `docs: design live audit lane counts`

Implementation commit:

- `aad585f711d281c6e4181d1deb876b1ccf99f18c` —
  `feat: publish live audit lane counts`

The public contract exposes exactly nine non-negative integer count fields. The
coordinator derives lane membership only from the sealed plan and durably
checkpointed adaptive samples, writes a checkpoint first, and only then updates
the pollable index snapshot. The status projection never receives or returns the
private lane ID sets.

Targeted RED:

```text
$ cd organism && pytest \
  tests/audit_product/test_jobs.py::test_public_counts_are_exact_flat_lane_totals_without_private_identifiers \
  tests/audit_product/test_coordinator.py::test_job_index_counts_advance_after_each_durable_shard_checkpoint \
  tests/audit_product/test_coordinator.py::test_only_scheduler_admitted_confirmation_is_enqueued_after_cell_persist -q
3 failed in 2.61s
```

Targeted GREEN:

```text
$ cd organism && pytest \
  tests/audit_product/test_jobs.py::test_public_counts_are_exact_flat_lane_totals_without_private_identifiers \
  tests/audit_product/test_coordinator.py::test_job_index_counts_advance_after_each_durable_shard_checkpoint \
  tests/audit_product/test_coordinator.py::test_only_scheduler_admitted_confirmation_is_enqueued_after_cell_persist -q
3 passed in 2.57s
```

Task 9, Task 10/API, and UI contract integration:

```text
$ cd organism && pytest tests/audit_product/test_jobs.py \
  tests/audit_product/test_coordinator.py \
  tests/audit_product/test_modal_report_audit.py \
  tests/audit_product/test_audit_page.py -q
55 passed in 6.66s
```

Static and bytecode checks:

```text
$ ruff check audit_product/jobs.py audit_product/coordinator.py \
  tests/audit_product/test_jobs.py tests/audit_product/test_coordinator.py
All checks passed!
$ python3 -m compileall -q audit_product/jobs.py audit_product/coordinator.py \
  tests/audit_product/test_jobs.py tests/audit_product/test_coordinator.py
$ git diff --check -- organism/audit_product/jobs.py \
  organism/audit_product/coordinator.py organism/tests/audit_product/test_jobs.py \
  organism/tests/audit_product/test_coordinator.py
# exited 0 with no output
```

Final file hashes:

- `organism/audit_product/jobs.py` —
  `b1966734b1b01043eb2ea73d6f79424714966feb8de52f594af024cbd672f686`
- `organism/audit_product/coordinator.py` —
  `aae2741c99737ffeacb6d51e5c85b3165137580244288c396cd53b25bfae8807`
- `organism/tests/audit_product/test_jobs.py` —
  `3aaf88543b5774450a058c465374d3a28312d55c09d586bc093354c3fb64b8cb`
- `organism/tests/audit_product/test_coordinator.py` —
  `1be895e0249919f7df511a69b408416dbbf80b83c7d0b9bdbbb88dd478f9d6ba`

No non-Task-9 code, UI file, operations document, or `organism/data` entry was
staged or committed.

## Production worker-transport design

Each sample queue item has exact keys `kind`, `sample`, `attempt`, `batch_size`,
and `context`. The context has exact keys `job_id`, `group_id`, `model_label`,
`sample_id`, `prompt_registry`, `parent_trace_ids`, and `selection_reason` and
carries the immutable plan `custom_prompts` registry. Task 10 joins its pinned
model revision to that context and passes it unchanged to Task 5
`execute_work_group`; no worker reconstructs custom text from mutable state.

`spawn_workers()` returns six ordered exact private descriptors with
`model_label`, `worker_slot`, `state: "starting"`, and nonempty unique `call_id`. The coordinator
validates them against `(A|B|C, 0|1)`, checkpoints them before publishing them to
the index, and reuses a complete checkpointed set on resume instead of spawning
orphan duplicates. Public status receives only six global integer slots and the
states `starting`, `running`, or `stopped`; private call IDs and labels remain
outside the allowlist. Validated result worker IDs and GPU names advance public
worker/accelerator state after the result checkpoint.

Result reads use bounded polling on the job-scoped result partition. Sanitized
worker errors (`sample`, `error_class`, `worker_id`, `gpu`, `attempt`) enter the
existing retry/failure path. A durable `cancelled` state terminates polling; the
coordinator sends exactly six job-scoped stop messages on cancellation, worker
exhaustion, or ordinary terminal completion. `JobService.cancel()` persists the
cancelled state before calling Task 10, allowing its private callback to read and
cancel the coordinator and exact worker call IDs without exposing them publicly.

### Production worker-transport implementation plan

- [x] RED: execute real Task 5 materialization with a fake model/tokenizer from
  one real fixed row and one real custom row carried by Task 9 work items.
- [x] RED: reject malformed spawn descriptors, persist six private calls before
  public starting state, resume without respawn, and reject orphan metadata.
- [x] RED: advance running/GPU state from results, consume sanitized worker
  errors, cancel on a bounded empty poll, and assert six job-scoped stops with
  no cross-job transport.
- [x] GREEN: implement exact item, descriptor, checkpoint/restore, live-state,
  polling, cancellation, and stop helpers in Task 9 coordinator/jobs only.
- [x] Verify focused Task 5/9/10/UI contracts, static checks, and full core suite;
  append hashes/evidence and commit only Task 9-owned files/report.

### Production worker-transport implementation evidence

Implementation commit:

- `56223647c003c9f3ba0e73a6ea00ac5bb1b57bbb` —
  `fix: integrate durable audit worker transport`

The coordinator now carries the exact deep-copied immutable custom-prompt
registry and sealed sample provenance in each exact work-item context. A test
runs Task 5's real `execute_work_group` with fake model/tokenizer objects and
proves both a fixed prompt and a custom prompt materialize from that transport.

Worker launch is a durable two-phase transition. The coordinator checkpoints
`spawning`, validates the six ordered unique Task 10 call descriptors, then
checkpoints the private calls and six public `starting` slots before any sample
dispatch or index publication. Complete descriptor sets are reused on same-
attempt resume; orphan/contradictory metadata is rejected. A retry clears the
cancelled call set and public runtime state before Task 10 starts six fresh
workers.

Result reads are bounded and job-partitioned. Sanitized worker failures flow
through the existing identical retry path, while cancellation and exhausted or
completed input send exactly six `{kind: "stop", job_id}` messages to the six
registered partitions. Public worker/GPU state is updated only from registered
validated results. `JobService.cancel()` persists `cancelled` before invoking
Task 10's private cancellation callback, so that callback can read the exact
worker call IDs while the public status allowlist continues to hide them.

Targeted RED (the generation fixture was then corrected to use its real sealed
confirmation token; its intended RED was the missing `context` key):

```text
$ pytest -q <six production worker-transport regression tests>
6 failed in 4.36s
$ pytest -q \
  organism/tests/audit_product/test_coordinator.py::test_real_generation_materializes_fixed_and_custom_rows_from_exact_item_context
1 failed in 3.89s
E   KeyError: 'context'
```

Targeted GREEN after the complete integration patch:

```text
$ pytest -q <six production worker-transport regression tests>
6 passed in 4.59s
$ pytest -q organism/tests/audit_product/test_jobs.py \
  organism/tests/audit_product/test_coordinator.py
37 passed in 7.37s
```

Fresh full audit-product verification, including Task 5 generation, Task 9,
Task 10 Modal integration, and Task 11 UI contracts:

```text
$ pytest -q organism/tests/audit_product
319 passed in 10.24s
```

Static, bytecode, and patch checks:

```text
$ ruff check organism/audit_product/jobs.py \
  organism/audit_product/coordinator.py \
  organism/tests/audit_product/test_jobs.py \
  organism/tests/audit_product/test_coordinator.py
All checks passed!
$ python3 -m compileall -q organism/audit_product/jobs.py \
  organism/audit_product/coordinator.py \
  organism/tests/audit_product/test_jobs.py \
  organism/tests/audit_product/test_coordinator.py
$ git diff --check -- <four Task 9 code/test paths and this report>
# exited 0 with no output
```

Final production-integration hashes:

- `organism/audit_product/jobs.py` —
  `21f16e1224cb14f1755d39e6bd02e7d2fdee9bc02ad9f3076ea88698c4a5eea0`
- `organism/audit_product/coordinator.py` —
  `1d5848c70e085395282965a60982669e80b1c7cc8e04301cc697d6cfd16d7bfd`
- `organism/tests/audit_product/test_jobs.py` —
  `c6900efa47e599b879c6f60c9dc394115336f2e48651f0321f324feb11331781`
- `organism/tests/audit_product/test_coordinator.py` —
  `cfe26f9e24953bccb9f969c0b14f3929f2c32ab425b1006cc8405f4d6c48ee8e`

Task 10's concurrent Modal files/report and the pre-existing untracked
`organism/data` entry were neither staged nor committed by Task 9.
