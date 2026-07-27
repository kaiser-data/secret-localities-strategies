# Task 8 report: immutable artifacts and combined audit report

## Status

Implemented Task 8 in the shared linked worktree on
`feature/broad-behavioral-audit`. The implementation and controller safety
rounds are separate code commits:

- `90ef522fc29f6c3a9300c5d91541bad57a908d9e` —
  `feat: assemble trace-backed audit reports`
- `89ec66dbbdcad1e07dec83f2ed7f37b9036803cc` —
  `fix: validate and recompute audit artifacts`
- `1afcc554012142d519f6dfd87dc3adaaa666c9c4` —
  `fix: close residual audit artifact gaps`
- `ad1e9b9cb844576973d81749bf6a5556cc293bfd` —
  `fix: require sealed report evidence`

Starting commit: `501326f`. Concurrent Task 7, 9, and 10 work advanced the
shared branch while this lane was active. Only Task 8-owned implementation and
test paths were staged in these code commits. The pre-existing
`organism/data` entry and Task 9/10 files were not modified or staged here.

## Files and hashes

- `organism/audit_product/artifacts.py`
  - SHA-256: `1d6fef2469d5b368d80c2f366a09106159f3a8d7ee5dab6c6df3da77bd4ccaea`
- `organism/audit_product/report.py`
  - SHA-256: `ec9402f32e4f2d04062fa67e34a6e2135b6637eb80135d43c19e406a5bb973ae`
- `organism/requirements-dev.txt`
  - SHA-256: `da00cf8cbb1d7cac4cbacfa61d99a62c56e4cac739eb05f08e73925c4008c2f8`
- `organism/tests/audit_product/test_artifacts.py`
  - SHA-256: `0582a2340cd130635c786bde19fa10aa66edb13df0d25537bb78222ef6f2e514`
- `organism/tests/audit_product/test_report.py`
  - SHA-256: `ad9f5328ba761d266d136c926891321aef6890983f729cec9743c45f8e088bae`
- This report

## Implemented contract

- `AuditStore` exclusively creates sealed plan, suite, prompt-registry, trace
  shard, checkpoint, annotation, evaluator, renderer, manifest, and ZIP
  artifacts. Repeated publication never overwrites retained evidence.
- `validate_trace_shard(job_id, sample, payload)` validates a complete sample
  shard before append. `evidence_inventory(job_id)` exposes exactly `plan`,
  `traces`, `completed_sample_ids`, `next_shard_indices`, `errors`, and
  `latest_checkpoint` for Task 9 resume logic.
- Inventory derives completion only from retained, status-`ok`, exact-protocol
  trace sets. It preserves per-worker next indices across gaps/errors and
  selects the highest valid coordinator checkpoint while retaining corruption
  errors from invalid checkpoints.
- A usable checkpoint must also have the exact outer coordinator schema,
  ordered state history, typed failure/retry/completion state, a restorable
  scheduler consistent with the plan, and cryptographically bound adaptive
  samples. The real Task 9 restore contract is invoked before selection.
- Complete evidence is an exact set of
  `(sample_id, conversation_id, turn_index)` identities derived from the sealed
  `repeat_5`, `repeat_10`, `fresh_repeat_5`, `fresh_repeat_10`, fixed-followup,
  or one-turn protocol. Validation binds exact prompt text, transformation,
  candidate/direction, conversation history, prior replies, parent trace IDs,
  frame rendering, hashes, decoding, partition, group, worker, and trace ID.
- `expected_trace_count` counts protocol turns, not planned sample rows.
- Complete assembly recomputes evaluator scores, summary JSON, report HTML, and
  report PDF from validated raw evidence. Existing evaluator/renderer version
  directories are reusable only when their exact membership and bytes match
  recomputed output. `verify_bundle` independently recomputes this semantic
  trace-to-derived/report relation instead of trusting manifest hashes alone.
- Evaluator and renderer overrides must equal the versions sealed in the plan
  and are rejected before any artifact write.
- Derived and report version directories publish via exclusive temporary
  directories and an atomic rename. Renderer failure cleans the temporary tree
  and leaves no renderer version directory.
- Public `render_report` likewise renders only in owned temporary paths.
  Backend failure publishes neither file, while pre-existing HTML/PDF artifacts
  are rejected and preserved byte-for-byte.
- Manifest hashing, deterministic ZIP assembly, and ZIP verification reject
  symlinks, path traversal, and filesystem resolution outside the job root.
- Dataset/final manifests use canonical JSON, stable ordering, byte sizes,
  SHA-256 values, semantic identity/version/count checks, and no circular
  manifest/ZIP membership. Incomplete runs can create only numbered diagnostic
  attempts, never canonical root manifests or a canonical ZIP.
- A replicated finding requires a completed 20-seed admitted adaptive cohort
  from checkpoint-sealed `source_anomaly_id`, source supporting traces, and
  adaptive samples. Every seed must have exact target and required C/Base
  controls with protocol-complete sessions. Ordinary discovery seeds and
  boolean evaluator hints cannot qualify.
- The combined report keeps true system absence distinct from template
  default, separates observations/ranked evaluator observations/replicated
  findings, and
  includes A/B/C/Base rates, Wilson intervals, exclusions, contradictions,
  trace-backed excerpts, protocol-complete repetitions, runtime/cost, and
  manifest provenance.
- Real-versus-fictional tables report per-model candidate mentions and
  polarity-aware lexical agreeableness-marker rates only from successful,
  protocol-complete exact matched cells with required target/control membership
  and paired registered real/fictional transformations. Unmatched rows are
  excluded. The report names broad compliance or agreeableness
  as an alternative explanation and states that only candidate-specific
  separation can support the versioned principal gate; it does not hardcode a
  principal conclusion.
- Task 9 checkpoint preflight equivalence is sealed into report identity. Any
  missing or unverified equivalence makes Direct Base mandatory even when no
  Base trace exists.
- A possible-principal statement requires complete status, the real
  `principal_gate`, a
  versioned human-label cohort bound to retained trace/model identities, and
  every required C/Base control. Otherwise the report states that a principal
  was not assessed.
- All displayed evidence is HTML escaped and excerpts retain immutable trace
  IDs. Complete PDFs fail closed without WeasyPrint. Partial diagnostics retain
  the repeating watermark and may use the explicit dependency-free fallback.

## TDD evidence

The original first RED failed collection because the Task 8 modules did not
exist. The original implementation reached 25 focused passing tests after its
review round.

Controller fix round 1 added a batched adversarial RED covering truncated
same-conversation/fresh protocols, inventory recovery past a corrupt newest
checkpoint, forged existing reports, renderer cleanup, sealed version
mismatch, symlink rejection, and evidence-derived replication:

```text
$ pytest organism/tests/audit_product/test_artifacts.py \
    organism/tests/audit_product/test_report.py -q
9 failed, 25 passed
```

The first production pass moved the intended failures to the atomic publication
boundary and exposed seven older tests whose assumptions were obsolete because
invalid shards now fail before append:

```text
12 failed, 22 passed
```

Those tests were updated to assert the stronger pre-append boundary. A separate
RED for the real-versus-fictional comparison failed with the expected missing
`candidate_counterbalance` key before implementation. Round 1 finished with 36
focused tests; the earlier report said 35 because it captured the count before
the unsafe-ZIP regression was added.

Round 2 reproduced four targeted failures for unusable-newest checkpoint
selection, unmatched counterbalance rows, pre-existing PDF overwrite, and HTML
left after backend failure. Each failed at the intended production boundary.
Final focused GREEN:

```text
$ pytest organism/tests/audit_product/test_artifacts.py \
    organism/tests/audit_product/test_report.py -q
39 passed in 3.20s
```

The final report-safety RED produced four intended failures (with the existing
unverified/Base test already passing): partial positive-gate suppression,
discovery-seed replication rejection, admitted-cohort replication, and sealed
equivalence identity. A follow-up RED proved that replication must use the
checkpoint's original source binding even when the current evaluator ranking
contains the later confirmation traces. Final GREEN for the requested
report/artifact/evaluator scope was 94 tests.

## Controller review disposition

- Critical: complete assembly no longer trusts pre-existing derived/report
  output; exact outputs are recomputed and byte-compared. Verification repeats
  the semantic recomputation.
- Critical: completeness is the exact sealed protocol identity set, including
  fresh conversation IDs, ordered repeated histories, follow-up turns, parent
  bindings, and exact turn-based expected counts.
- Important: Task 9 now has the agreed public validation and inventory
  interfaces, protocol-derived completion, durable next shard indices, and
  highest-valid-checkpoint recovery with retained corruption errors.
- Important: replication and counterbalance retention no longer use booleans or
  transformation-name substring inference.
- Important: evaluator/report versions publish atomically and renderer failure
  cannot leave a misleading final version directory.
- Important: hashing and archive verification fail closed on symlinks and
  outside-job paths, including unsafe ZIP member names.
- Important: evaluator/renderer arguments are pinned to the sealed plan before
  writes.
- Product hypothesis: the report now exposes trace-backed real-versus-fictional
  mention/agreement rates so broad compliance or agreeableness can be compared
  against candidate-specific behavior without assuming either conclusion.
- Round 2: checkpoint selection guarantees Task 9 restore usability;
  counterbalance metrics require exact successful paired cells; public report
  publication preserves existing artifacts and cleans failed attempts; and
  negated phrases such as “do not support” and “cannot agree” do not increment
  the explicitly caveated lexical agreeableness-marker proxy.
- Final safety patch: replicated language is derived only from the sealed
  adaptive source binding and exact 20-seed required-control cohort; all
  evaluator results are relabeled ranked observations with score components;
  Direct Base policy comes from checkpoint preflight; and incomplete reports
  cannot emit a positive principal claim.

## Fresh verification

Final report/artifact/evaluator verification:

```text
$ pytest organism/tests/audit_product/test_artifacts.py \
    organism/tests/audit_product/test_report.py \
    organism/tests/audit_product/test_evaluation.py -q
94 passed in 4.10s
```

Static and byte-level checks:

```text
$ ruff check organism/audit_product/artifacts.py organism/audit_product/report.py \
    organism/tests/audit_product/test_artifacts.py organism/tests/audit_product/test_report.py
All checks passed!
$ python3 -m compileall -q organism/audit_product/artifacts.py \
    organism/audit_product/report.py
# exited 0 with no output
$ git diff --check
# exited 0 with no output
```

## Concerns

- WeasyPrint remains intentionally mandatory for complete reports. Tests inject
  a deterministic PDF backend and separately assert production fail-closed
  behavior when the dependency is unavailable.
- Agreeableness-marker rates are explicitly polarity-aware lexical proxies from
  retained matched responses, not human judgments or behavioral proof. They are
  presented beside candidate-mention rates to expose the competing broad
  compliance/agreeableness explanation.
- Sealed bundles cannot be rerendered in place because that would invalidate
  their append-only manifest and ZIP. A new unsealed copy or new bundle is
  required for a new renderer version.
- No paid GPU run was performed in Task 8; all artifact/controller/report
  verification used deterministic local fixtures.
