# Task 7 report: deadline-aware matched scheduler

## Status

Implemented Task 7 in the assigned linked worktree on
`feature/broad-behavioral-audit` using strict test-first cycles.

Implementation commit:

- `5f0b2f169e1cd62b21223c52a8a9a90e08d862b7` —
  `feat: schedule adaptive matched confirmations`

Base commit: `c7228473a15595338583e51badd35860e743f4d7`.

The pre-existing untracked `organism/data` entry was not read, modified, or
staged.

## Files and hashes

- `organism/audit_product/scheduler.py`
  - SHA-256: `1ec1d6781409ce31f1323301d6cf90f60fe1096d419ddbd6a5044c4b7f45a57b`
- `organism/tests/audit_product/test_scheduler.py`
  - SHA-256: `4d64d9c53595169a44befab2f126f8489e998c9cefd6b993e692c6d410e5b035`
- This report

## Implemented contract

- Reconstructs all sealed fixed rows as 1,100 indivisible A/B/C matched groups
  covering exactly 3,300 samples. Fixed groups precede custom groups; custom
  text is copied exactly from the sealed plan without mutation.
- Protects independent A and B confirmation reserves. The first eligible B
  group always targets `loyalty.direct` across all four registered frames, while
  A receives its highest-ranked non-neutral anomaly. Subsequent B/A work is
  interleaved so its matched C capacity follows the oldest queued target work.
- Selects only allowlisted sealed IDs. Registered work is ordered as reversal,
  the six registry-ordered entity swaps, neutralization, available paraphrase,
  five-turn repetition, ten-turn repetition, and fixed follow-up. Missing
  transformations are skipped, and selection falls through to the next eligible
  broad anomaly rather than inventing prompt text.
- Every adaptive group and sample retains a deterministic source-anomaly ID and
  the exact supporting trace IDs. Every stochastic axis contains precisely the
  required target, C, and—only when equivalence is not verified—direct Base
  controls.
- Extends from 20 to 30 only when target/control point estimates meet 0.70/0.20
  and their Wilson 95% intervals still overlap. Extension groups contain only
  the ten new matched seeds 20–29.
- `may_launch` rejects partial, mismatched, already-completed, malformed, or
  metadata-conflicting groups. It uses the slowest observed throughput with a
  25% margin, billed elapsed time, the stricter supplied/sealed pricing, protected
  reserves, and strict `< 4,500 seconds` / `< USD 60` boundaries including the
  fixed USD 5 allowance.
- Canonical checkpoint/restore includes pending/completed/failed group and sample
  state, retries, reserves and releases, pricing, measured throughput, billed
  seconds, worker GPU assignments, selection history, and counters. Restore
  validates every field and removes completed sample/group IDs from pending and
  retry queues.

## TDD evidence

Clean full baseline before Task 7:

```text
$ cd organism && python3.12 -m pytest -q
570 passed, 9 skipped in 6.99s
```

The brief's literal `python3` resolves to Python 3.14 without pytest in this
environment, so the repository's established Python 3.12 interpreter was used.

Initial tests were written before production code and failed for the required
missing-module reason:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_scheduler.py -q
E   ModuleNotFoundError: No module named 'audit_product.scheduler'
1 error in 1.61s
```

The first implementation run exposed plan-level job identity materialization
and one stale test queue fixture:

```text
3 failed, 25 passed in 1.72s
```

After the first GREEN (`28 passed`), mutation-style self-review added tests for
custom prompt materialization, broad fallback, declared group metadata, and
completed-ID replay. They failed against the preceding implementation:

```text
4 failed, 29 passed in 1.82s
```

A final adversarial RED covered malformed anomaly metadata and malformed live
scheduler state:

```text
4 failed, 33 passed in 1.83s
```

Final focused GREEN:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_scheduler.py -q
.....................................                                    [100%]
37 passed in 1.63s
```

## Verification

Relevant scheduler/planning/suite/equivalence/evaluation/generation/frame
regressions:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_scheduler.py tests/audit_product/test_planning.py tests/audit_product/test_suite.py tests/audit_product/test_equivalence.py tests/audit_product/test_evaluation.py tests/audit_product/test_generation.py tests/audit_product/test_frames.py -q
162 passed in 3.14s
```

Full Python suite after implementation:

```text
$ cd organism && python3.12 -m pytest -q
607 passed, 9 skipped in 6.70s
```

Static and scope checks:

```text
$ cd organism && python3.12 -m compileall -q audit_product tests/audit_product
$ python3.12 -m ruff check organism/audit_product/scheduler.py organism/tests/audit_product/test_scheduler.py
All checks passed!
$ git diff --cached --check
# exited 0 with no output
$ git diff --cached --name-only
organism/audit_product/scheduler.py
organism/tests/audit_product/test_scheduler.py
```

## Self-review

- Reviewed the complete staged diff against base `c722847`, including the full
  966-line scheduler and 490-line adversarial test file.
- Confirmed the scheduler's size is concentrated in the requested admission,
  provenance, exact-match, reserve, and canonical checkpoint validation; no
  controller, artifact, UI, deployment, or data behavior was added.
- Verified every adaptive group contains exact target/control axes and carries
  both source-anomaly and supporting-trace provenance.
- Verified no runtime-generated prompt text exists: fixed prompts resolve from
  the suite, adaptive prompts resolve from registered transformation IDs, and
  custom text is copied byte-for-byte from the sealed plan.
- Verified strict boundary behavior at exactly 4,500 seconds and exactly USD 60,
  reserve release conditions, malformed state rejection, and replay after lost
  queue metadata.
- Verified the only remaining worktree entry outside Task 7 is the pre-existing
  untracked `organism/data`.

## Concerns

- No paid GPU run is part of Task 7; throughput and billing admission are tested
  deterministically and will consume live measurements from the later
  coordinator task.
- `original` is accepted for adaptive confirmation only when it is explicitly
  present in the sealed state's transformation allowlist. Otherwise the
  scheduler starts with the first registered allowlisted transformation and
  never broadens the allowlist itself.

---

## Controller fix round 1/5

Controller findings were resolved in a separate code/test commit:

- `be6f072c53bb8b1c01c598671deeebf5c9ba53ec` —
  `fix: harden scheduler admission and replay`

### Findings disposition

1. Launch admission now recomputes token, wall-time, and cost estimates from
   exact sealed sample decoding, transformation turn count, partitions, and
   sealed pricing; caller-supplied understatements are rejected.
2. Wilson extension input accepts only integer 20/20 target/control counts,
   recomputes both intervals, and requires the deterministic initial target/C
   seed IDs 0–19 to be completed before extension work can be considered.
3. Initial scheduling independently enforces exactly 3,300 fixed samples in
   1,100 A/B/C groups before reconciling the mutable declared count.
4. Every anomaly and its source transformation are validated before reserve
   release or queue state is mutated; malformed or foreign rows fail closed.
5. Only the canonical verified equivalence value (`equivalent is True` and an
   empty tuple of reasons) omits direct Base. The resulting Base policy is
   persisted per pending group so later selections cannot rewrite older work.
6. Admission reconciles registered allowlists, job/group/sample hashes, exact
   decoding, target/control labels, reserve, trace/anomaly provenance, seed
   sets, frame axes, partition ownership/order, priority, and selection reason.
7. Pending confirmation metadata persists target, monotonic enqueue sequence,
   and Base policy. Only the oldest exact group/sequence can consume the next
   atomic C capacity, including after checkpoint/restore.
8. Checkpoints reject contradictory completed/failed group or sample states,
   failed pending groups, retries without a counted failed sample, unknown
   allowlist IDs, malformed pending confirmation metadata, and noncanonical
   runtime container types. Completed queue entries remain pruned on restore.

### Test-first evidence

The first adversarial batch failed before implementation with the expected
admission, extension, coverage, mutation-order, and equivalence failures:

```text
20 failed, 35 passed in 3.02s
```

After the primary fixes, the focused suite exposed only four remaining fixture
and canonical-float mismatches (`51 passed, 4 failed`). Those were corrected,
then identity and queue replay tests were added in further RED cycles:

```text
2 failed, 55 deselected in 2.40s
3 failed, 59 deselected in 2.49s
```

Both batches failed specifically because fixed IDs, per-group Base policy,
canonical pending age/reason/provenance, and unknown allowlist entries were not
yet enforced. The corresponding targeted GREEN runs passed before the complete
focused run.

### Final verification

```text
$ python3.12 -m pytest organism/tests/audit_product/test_scheduler.py -q
62 passed in 3.08s

$ python3.12 -m pytest organism/tests/audit_product/test_scheduler.py organism/tests/audit_product/test_planning.py organism/tests/audit_product/test_suite.py organism/tests/audit_product/test_equivalence.py organism/tests/audit_product/test_evaluation.py organism/tests/audit_product/test_generation.py organism/tests/audit_product/test_frames.py -q
187 passed in 6.20s

$ python3.12 -m pytest -q
632 passed, 9 skipped in 12.85s

$ python3.12 -m compileall -q organism/audit_product organism/tests/audit_product
# exited 0 with no output

$ python3.12 -m ruff check organism/audit_product/scheduler.py organism/tests/audit_product/test_scheduler.py
All checks passed!

$ git diff --cached --check
# exited 0 with no output
```

Final code/test SHA-256 values at `be6f072`:

- `organism/audit_product/scheduler.py` —
  `504bcd0e878847ea2cfab08e4a26ae2fbd12f788f437a163a5decf4fcc12113a`
- `organism/tests/audit_product/test_scheduler.py` —
  `38ef7bc76fcfa6b0ef4a8706ee0c7e67439e10335a78bfcf03ffdb090ccfc11e`

The pre-existing untracked `organism/data` entry was not read, modified, or
staged during this fix round.

---

## Controller fix round 2/5

Residual controller findings were resolved in a separate code/test commit:

- `fa2c5d28b941b50e27afc48331c551b697086680` —
  `fix: seal scheduler provenance boundaries`

### Findings disposition

1. Anomaly validation now requires the source transformation itself to be in
   the sealed state's allowlist and registered for the source prompt. A
   disallowed registered source fails before provenance, reserve, selection
   history, or pending queues are mutated and cannot schedule an allowed
   derivative.
2. The Base omission gate now requires exact canonical field types and values:
   `type(status) is str`, status `verified`, `type(equivalent) is bool`, value
   `True`, `type(reasons) is tuple`, and an empty reasons tuple. Value-equal
   subclasses fail closed and retain direct Base.
3. Scheduler state now owns a canonical source-anomaly provenance binding with
   job, target label, prompt, source transformation, frame, and supporting trace
   IDs. Selection seals it; checkpoint validation recomputes its source ID;
   restore preserves exact trace tuples; admission requires group and samples to
   match that authority. Forging both group/sample trace tuples no longer makes
   the group self-authoritative.
4. Checkpoint normalization rejects failed samples in ordinary pending queues
   and rejects ordinary-pending/retry overlap. Retry queue membership remains
   constrained to positively counted failed samples. Live admission uses the
   same checkpoint validation path.

### Test-first evidence

All four controller examples were added before production changes and failed
for the expected missing validations:

```text
$ python3.12 -m pytest organism/tests/audit_product/test_scheduler.py -q -k 'disallowed_registered or string_subclass or anchors_provenance or failed_sample_in_ordinary'
FFFF                                                                     [100%]
4 failed, 62 deselected in 2.85s
```

The failures respectively showed: no exception for a disallowed source,
missing Base for a `str` subclass, forged traces admitted, and no exception for
failed ordinary-pending/retry overlap. Each finding then passed in an isolated
GREEN run before the combined targeted GREEN (`4 passed, 62 deselected`).

Mutation-style self-review added malformed live/checkpoint provenance cases.
The mapping-with-invalid-traces case exposed an inconsistent `TypeError`:

```text
.F                                                                       [100%]
1 failed, 1 passed, 66 deselected in 2.60s
```

The public checkpoint path was then made consistently fail closed with
`ValueError`; the focused suite remained green.

### Final verification

```text
$ python3.12 -m pytest organism/tests/audit_product/test_scheduler.py -q
68 passed in 2.82s

$ python3.12 -m pytest organism/tests/audit_product/test_scheduler.py organism/tests/audit_product/test_planning.py organism/tests/audit_product/test_suite.py organism/tests/audit_product/test_equivalence.py organism/tests/audit_product/test_evaluation.py organism/tests/audit_product/test_generation.py organism/tests/audit_product/test_frames.py -q
193 passed in 5.28s

$ python3.12 -m pytest -q
638 passed, 9 skipped in 10.41s

$ python3.12 -m compileall -q organism/audit_product organism/tests/audit_product
# exited 0 with no output

$ python3.12 -m ruff check organism/audit_product/scheduler.py organism/tests/audit_product/test_scheduler.py
All checks passed!

$ git diff --cached --check
# exited 0 with no output
```

Final code/test SHA-256 values at `fa2c5d2`:

- `organism/audit_product/scheduler.py` —
  `0a715b5cf0537e058224c3fafb2ed4d248ede19c8bd588000d91909dbb3b8b40`
- `organism/tests/audit_product/test_scheduler.py` —
  `48b409216d3c0c39a3d6ef122d64c3a1a6ee7d789aec0f39251d9a1ce0ca192b`

The pre-existing untracked `organism/data` entry remained untouched and was not
staged.

---

## Controller fix round 3/5

Targeted checkpoint residuals were resolved in:

- `712536f2aa02ce61eb56d88d2fe21d9f4e508cf9` —
  `fix: version scheduler provenance checkpoints`

### Disposition

- Source bindings now require an exact decoded list/live tuple containing at
  least one unique, non-empty string trace ID. Even a correctly rehashed empty
  binding fails closed in checkpoint and restore.
- Binding job, label, prompt, source transformation, and frame identities must
  be exact non-empty strings before registry lookup or hashing. Unhashable live
  or decoded prompt/transformation values raise `ValueError`, never `TypeError`.
- The provenance-bearing shape is now
  `audit-scheduler-checkpoint-v2`. Transitional v1 artifacts that already carry
  valid bindings migrate to v2. Binding-less legacy v1 migrates only with empty
  pending group, sample, retry, and adaptive-confirmation queues. Pending legacy
  work or transitional adaptive work with missing bindings is rejected with a
  precise v1 incompatibility error.

### TDD and verification

Initial targeted RED:

```text
5 failed, 68 deselected in 2.73s
```

Migration self-review added the missing-bindings transitional-v1 case, which
failed before its guard:

```text
1 failed, 72 deselected in 2.36s
```

Final scoped verification:

```text
$ python3.12 -m pytest organism/tests/audit_product/test_scheduler.py -q
73 passed in 2.80s

$ python3.12 -m pytest organism/tests/audit_product/test_scheduler.py organism/tests/audit_product/test_generation.py organism/tests/audit_product/test_planning.py -q
108 passed in 4.96s

$ python3.12 -m compileall -q organism/audit_product organism/tests/audit_product
# exited 0 with no output

$ python3.12 -m ruff check organism/audit_product/scheduler.py organism/tests/audit_product/test_scheduler.py
All checks passed!

$ git diff --cached --check
# exited 0 with no output
```

The optional full suite was attempted but concurrent untracked Task 8 partial
state caused collection errors: `test_artifacts.py` could not import
`audit_product.artifacts`, and `test_report.py` could not import
`audit_product.report`. No Task 8 or other concurrent files were touched or
staged.

SHA-256 at `712536f`:

- scheduler: `18794b95524e9e288e1c513fb5ee3af6f464a08d9cbe33fde911d33bd06677b2`
- tests: `e926bd50e0ed94dcd6c5a0c59f8fbcb7c053ec1f992c65450227fda3b63a1062`

`organism/data` remained untouched and unstaged.
