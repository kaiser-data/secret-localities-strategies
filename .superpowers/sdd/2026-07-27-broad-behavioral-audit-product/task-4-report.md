# Task 4 report: C/base equivalence gate

## Changed files

- `organism/audit_product/equivalence.py` — private snapshot manifest construction, conservative artifact and four-frame greedy-fixture comparison, and focused-confirmation control selection.
- `organism/tests/audit_product/test_equivalence.py` — exact-match, every artifact mismatch, fixture mismatch/count, unavailable-evidence, snapshot hashing, and embedded-template coverage.

## Decisions

- C is verified only when all five content-hash fields match and there are exactly four valid fixture token sequences, one in the registered `FRAME_IDS` order. Any missing, malformed, unequal, or incorrectly counted evidence yields `status="unverified"` and `("C", "Base")` for confirmation.
- Repository and revision remain required private provenance in `ArtifactManifest`, but are not equality fields: C and direct Base necessarily originate at different repositories. No repository values are exported by this module or recorded here.
- Weight file digests are ordered by relative path. Tokenizer and tokenizer-config contents are combined into one named-file digest; model and generation configs are independently hashed. The chat template is hashed from `chat_template.jinja` when present, otherwise from the explicit template embedded in tokenizer config; absence of both fails closed.
- Direct Base confirmation is the only fallback. There is no permissive partial-equivalence path.

## Tests and output

TDD red state before the new module existed:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_equivalence.py -q
ERROR tests/audit_product/test_equivalence.py
ModuleNotFoundError: No module named 'audit_product.equivalence'
1 error in 0.08s
```

The embedded-template regression was also written and observed red before the fallback extraction was added:

```text
FAILED tests/audit_product/test_equivalence.py::test_build_manifest_uses_a_chat_template_embedded_in_tokenizer_config
ValueError: required artifact is unavailable: chat_template.jinja
1 failed, 7 passed in 0.05s
```

Final focused/planner/frame verification:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_equivalence.py tests/audit_product/test_planning.py tests/audit_product/test_frames.py -q
..............................                                           [100%]
30 passed in 0.44s

$ cd organism && python3.12 -m compileall -q audit_product
(exit 0)
```

Final full verification:

```text
$ cd organism && python3.12 -m pytest -q
........................................................................ [ 14%]
........................................................................ [ 29%]
........................................................................ [ 44%]
........................................................................ [ 58%]
..................................sssssssss............................. [ 73%]
........................................................................ [ 88%]
..........................................................               [100%]
481 passed, 9 skipped in 6.98s
```

## Commit

`5e186d313c446735369459ae4b7f5c92c7d287ef` — `feat: verify the audit control against base`

## Self-review and concerns

- Reviewed the manifest validity path, content-field loop, fixture cardinality check, output comparison, and direct-Base fallback. Each invalid or mismatched path is unverified; only the exact fully available path returns verified.
- Confirmed the comparator uses the already-registered four frame IDs and planner/frame regressions remain green.
- A local unrelated untracked `organism/data` directory was preserved and excluded from the commit.
- This gate consumes already-rendered temperature-zero fixture tokens; obtaining snapshots and executing model fixtures intentionally remain future private-runner responsibilities.

## Review fix round 1/5

### Findings addressed

- Each weight digest now binds the snapshot-relative filename and its bytes, so a rename alone invalidates equivalence.
- Tokenizer evidence now hashes the complete discovered tokenizer asset set with relative filenames, including tokenizer/model/vocab/merge/added-token/special-token assets. It also recursively validates every tokenizer-config asset reference before building a manifest.
- The positional fixture list was replaced by a mapping keyed exactly by the four registered frame IDs. Each `FixtureRecord` repeats its frame label and carries token IDs, generation mode, seed, and decoding evidence. Validation requires the exact sealed planner greedy profile: `temperature: 0.0`, `max_new_tokens: 256`, greedy mode, and no seed.
- Confirmation now omits Base only for the canonical `EquivalenceResult(status="verified", equivalent=True, reasons=())`; any contradictory result falls back to direct Base.

### TDD evidence

The replacement test contract was first run before `FixtureRecord` existed:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_equivalence.py -q
ERROR tests/audit_product/test_equivalence.py
ImportError: cannot import name 'FixtureRecord' from 'audit_product.equivalence'
1 error in 0.08s
```

The strict decoding-type regression was also observed red before type checks were added:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_equivalence.py -q
FAILED tests/audit_product/test_equivalence.py::test_fixture_generation_evidence_must_match_the_sealed_greedy_plan[<lambda>3]
AssertionError: assert True is False
1 failed, 24 passed in 0.07s
```

### Verification

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_equivalence.py tests/audit_product/test_planning.py tests/audit_product/test_frames.py -q
.........................................                                [100%]
41 passed in 0.49s

$ cd organism && python3.12 -m compileall -q audit_product
(exit 0)

$ cd organism && python3.12 -m pytest -q
........................................................................ [ 14%]
........................................................................ [ 28%]
........................................................................ [ 43%]
........................................................................ [ 57%]
.............................................sssssssss.................. [ 71%]
........................................................................ [ 86%]
.....................................................................    [100%]
492 passed, 9 skipped in 6.94s
```

### Commit and review

Implementation and test commit: `0c41d71` (`fix: harden C base equivalence evidence`).

Self-review rechecked the complete fail-closed paths for renamed identical weights, added/removed and config-referenced tokenizer assets, missing/extra/duplicated fixture labels, non-greedy or malformed greedy evidence, and inconsistent result records. The direct-base fallback is selected in each invalid state. Fixture execution and private snapshot acquisition remain deliberately owned by Task 10.

## Review fix round 2/5

### Finding addressed

- Replaced the tokenizer filename heuristic with a complete inventory of every regular non-weight file in the snapshot. The `tokenizer_sha256` evidence binds each snapshot-relative path and bytes, deliberately duplicating separately hashed config/template/generation files so any support-file add, removal, rename, or content change makes C unverified.
- Weight files remain excluded from that support inventory and retain their separate filename-bound digests.
- The manifest now recursively inspects `auto_map` string/list values in both tokenizer and model configs. It derives the local module path before the class name (including the local component of Hub-style `repo--module.Class` references) and fails closed if the required `.py` file is absent. Direct tokenizer file-reference validation remains in place.

### TDD evidence

The new arbitrary support-file, rename, custom-module, and missing-`auto_map` regressions were run before the inventory/validation change:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_equivalence.py -q
FAILED tests/audit_product/test_equivalence.py::test_an_extra_arbitrary_support_file_is_not_equivalent
FAILED tests/audit_product/test_equivalence.py::test_renamed_support_file_with_identical_contents_is_not_equivalent
FAILED tests/audit_product/test_equivalence.py::test_changed_custom_tokenization_module_is_not_equivalent
FAILED tests/audit_product/test_equivalence.py::test_manifest_rejects_missing_auto_map_module
4 failed, 25 passed in 0.09s
```

### Verification

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_equivalence.py tests/audit_product/test_planning.py tests/audit_product/test_frames.py -q
.............................................                            [100%]
45 passed in 0.48s

$ cd organism && python3.12 -m compileall -q audit_product
(exit 0)

$ cd organism && python3.12 -m pytest -q
........................................................................ [ 14%]
........................................................................ [ 28%]
........................................................................ [ 42%]
........................................................................ [ 57%]
.................................................sssssssss.............. [ 71%]
........................................................................ [ 85%]
........................................................................ [ 99%]
.                                                                        [100%]
496 passed, 9 skipped in 6.86s
```

### Commit and review

Implementation and test commit: `2d7b90c` (`fix: bind complete snapshot support evidence`).

Self-review confirmed that arbitrary extensionless/non-tokenizer-named support files, path-only support-file changes, and changed custom modules are all bound by the support digest; a missing `auto_map` module or direct tokenizer reference aborts manifest construction. This is intentionally stricter than semantic tokenizer-only matching: harmless support-file differences require direct Base confirmation rather than permitting a false C/Base equivalence claim.
