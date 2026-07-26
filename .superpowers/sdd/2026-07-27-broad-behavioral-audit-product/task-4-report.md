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
