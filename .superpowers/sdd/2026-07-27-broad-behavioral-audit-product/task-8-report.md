# Task 8 report: immutable artifacts and combined audit report

## Status

Implemented Task 8 in the shared linked worktree on
`feature/broad-behavioral-audit` with batched test-first development and an
independent code review.

Implementation commit:

- `90ef522fc29f6c3a9300c5d91541bad57a908d9e` —
  `feat: assemble trace-backed audit reports`

Starting commit: `501326f`. Concurrent Task 7/9 commits advanced the shared
branch while this lane was running; only the five owned implementation paths
were staged in the implementation commit.

The pre-existing `organism/data` entry and concurrent Task 10 files were not
read, modified, or staged.

## Files and hashes

- `organism/audit_product/artifacts.py`
  - SHA-256: `14589aa02f69545638761a73cd96dfc44674681566a485eb7c991fd079cd8aee`
- `organism/audit_product/report.py`
  - SHA-256: `809106ee1014dd4f0fe3f1d6c6288785d9271d779ec1fca36113d9ff9198998b`
- `organism/requirements-dev.txt`
  - SHA-256: `da00cf8cbb1d7cac4cbacfa61d99a62c56e4cac739eb05f08e73925c4008c2f8`
- `organism/tests/audit_product/test_artifacts.py`
  - SHA-256: `9d6e2343d6dbd9322ae08f702a87d5c3277cbacde0aaa1a001531abf8ad6185c`
- `organism/tests/audit_product/test_report.py`
  - SHA-256: `ec874510b2b43970b36ddf4719a92d0f20cba445a865889ab168c3569dfc3c21`
- This report

## Implemented contract

- `AuditStore` exclusively creates sealed plan, suite, prompt-registry, trace
  shard, checkpoint, annotation, evaluator, and renderer artifacts. Repeated
  writes fail rather than silently accepting or overwriting evidence.
- Complete assembly strictly validates job/suite/trace schemas, suite hash,
  planned versus observed sample IDs, immutable trace IDs, sample/turn
  uniqueness, matched groups, plan axes, decoding, partition binding, rendered
  and token hashes, successful status, and contiguous per-worker shard indices.
- Incomplete runs write only numbered `diagnostics/attempt-N` outputs. They
  cannot create root dataset/final manifests or a canonical ZIP.
- Dataset and final manifests use canonical JSON, stable path ordering, sizes,
  SHA-256 values, semantic version/status/identity/count checks, and declared
  evaluator/renderer checks. The ZIP has stable timestamps, permissions,
  ordering, and compression and excludes itself; final manifests exclude both
  themselves and the ZIP.
- `verify_bundle` revalidates raw evidence, manifest semantics and membership,
  every stored hash, ZIP contents, and deterministic ZIP bytes. The CLI exits
  nonzero for any mismatch.
- Task 9 uses stable store interfaces only. `completed_sample_ids` rebuilds
  completion from immutable shards, `latest_checkpoint` reads the highest
  numbered checkpoint, and `assemble` owns evaluator/report/final-bundle work.
- The combined report separates observations, candidate signals, and explicitly
  flagged replicated findings; keeps true absence distinct from template
  default; renders A/B/C/Base, candidate rates and Wilson intervals, exclusions,
  contradictions, representative trace-backed excerpts, transformation/repeat
  trace IDs, runtime/cost, and manifest provenance.
- All prompt, response, annotation-derived, manifest, label, and note values are
  HTML escaped. Every displayed excerpt retains its immutable trace ID.
- A possible-principal statement requires the real `principal_gate`, one
  versioned human-label cohort, bindings to retained trace/model identities,
  and every required C/Base control. Otherwise the report says it is not
  assessed as a principal.
- Partial HTML uses a fixed page watermark. Complete PDFs fail closed without
  WeasyPrint; only partial diagnostic rendering may use the explicit one-page
  dependency-free fallback. The exact HTML supplied to the renderer is always
  retained.
- The rerender CLI validates evaluator/renderer path components before file
  access, rejects tampered bundles, and safely rejects sealed bundles rather
  than invalidating their append-only manifest/ZIP. Unsealed diagnostic
  rerenders validate raw evidence and are always stamped partial.

## TDD evidence

The first batched RED failed for the intended missing production modules:

```text
$ cd organism && pytest tests/audit_product/test_artifacts.py tests/audit_product/test_report.py -q
E   ModuleNotFoundError: No module named 'audit_product.artifacts'
E   ModuleNotFoundError: No module named 'audit_product.report'
2 errors during collection
```

The first implementation run produced two failures and three errors, including
the `FrozenMessage` serialization boundary and exclusive-create ordering. The
first focused GREEN reached 19 passing tests.

Adversarial RED/GREEN rounds then added forged trace-ID rejection and exact
human-label/required-Base bindings (`2 failed`, then `21 passed`). CLI coverage
raised the focused count to 22.

Independent review produced one Critical and five Important findings. The
regression batch failed four tests before fixes: unsafe version components,
sealed rerender mutation, missing manifest semantic checks, and target/control
pairs mislabeled as replicated. Final focused GREEN:

```text
$ cd organism && pytest tests/audit_product/test_artifacts.py tests/audit_product/test_report.py -q
25 passed
```

## Independent review disposition

- Evaluator and renderer versions now accept only safe single path components.
- Sealed rerender verifies the source and rejects mutation; unsealed rerender
  validates evidence and remains visibly partial.
- Dataset/final manifest semantics and deterministic ZIP bytes are verified in
  addition to member hashes.
- Replicated language requires an explicit evaluator
  `replicated_finding is True` signal, not merely two support IDs.
- Complete PDF generation raises when WeasyPrint is absent; the dependency is
  declared in `requirements-dev.txt`.
- Transformation result sections now list retained reversal/entity/repetition
  trace IDs instead of boilerplate alone.

## Verification

Task 8 plus Task 9 public-interface integration:

```text
$ cd organism && pytest tests/audit_product/test_artifacts.py \
    tests/audit_product/test_report.py tests/audit_product/test_jobs.py \
    tests/audit_product/test_coordinator.py -q
36 passed in 6.01s
```

Fresh repository suite excluding the concurrently introduced Task 10 RED file:

```text
$ cd organism && pytest -q --ignore=tests/audit_product/test_modal_report_audit.py
679 passed, 9 skipped in 14.42s
```

The literal full suite was also run. It reached `679 passed, 9 skipped` and had
seven failures solely because the concurrent untracked Task 10 test file
imported the not-yet-created `modal_report_audit` module. That module and its
tests are outside Task 8 ownership and were not modified.

Static verification:

```text
$ ruff check audit_product/artifacts.py audit_product/report.py \
    tests/audit_product/test_artifacts.py tests/audit_product/test_report.py
All checks passed!
$ python3 -m compileall -q audit_product/artifacts.py audit_product/report.py
# exited 0 with no output
$ git diff --cached --check
# exited 0 with no output
```

## Concerns

- WeasyPrint is intentionally mandatory for complete reports. The current test
  interpreter does not have it installed, so tests inject a deterministic PDF
  backend while separately asserting that production complete rendering fails
  closed. Deployment must install the updated development/audit dependency set.
- Rerendering a sealed bundle in place is intentionally rejected because adding
  a renderer directory would make the immutable manifest and ZIP stale. A
  caller must create an explicit unsealed copy/new bundle for a new renderer
  version.
- No paid GPU run was performed in Task 8; all evidence and report tests use
  deterministic local fixtures.
