# Task 3 report: bounded six-worker audit plan

## Changed files

- `organism/audit_product/planning.py` — deterministic fixed/custom sample materialization, six alternating A/B/C partitions, hard H100 cost guard, confirmation sealing, private smoke plan, and repository-free public preflight.
- `organism/tests/audit_product/test_planning.py` — focused planner coverage, including frame coverage for every prompt, matched A/B/C identity, duplicate custom prompts, cost guard, confirmation, and smoke behavior.

## Design decisions

- Fixed rows use `absent` and `generic` for all 40 prompts; only `SYSTEM_SENSITIVE_IDS` receive `template_default` and `qwen_default`. This produces 1,100 rows/model and exactly 550 fixed rows/partition.
- Sample IDs include the model label so queue rows are unique. Matched-group IDs deliberately omit the model label so the same prompt/transformation/frame/mode/seed aligns A/B/C evidence. Both are canonical SHA-256 hashes and include the job ID.
- Custom prompt IDs include their normalized position as well as their text hash, so repeated custom text remains separate, deterministic work rather than creating duplicate sample IDs.
- Private plans retain model/base repository fields for execution and sealing. `public_preflight()` reconstructs a small explicit allowlist and never reads `targets` or `c_base_policy`.
- The hard envelope is six H100 workers × 5,100 seconds plus USD 5 allowance; it is checked before a plan is returned. Confirmation rehashes exactly the required suite, limits, pricing, GPU order, C/base policy, transform allowlist, versions, and custom prompts.

## Tests and output

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_planning.py tests/audit_product/test_suite.py tests/audit_product/test_frames.py -q
...................                                                      [100%]
19 passed in 0.24s

$ cd organism && python3.12 -m compileall -q audit_product
(exit 0)

$ matched identity/public allowlist/sealed confirmation probe
matched identities, public allowlist, and sealed confirmation passed
```

The planner test was first run while the module was absent (collection failed with the expected `audit_product.planning` import error). A later duplicate-custom regression was also run red (132 materialized rows but only 66 unique sample IDs) before position-aware custom IDs were added.

## Commit

`feat: plan the bounded six-worker audit`

## Self-review and concerns

- Verified all fixed sample IDs are unique and every matched group contains exactly the corresponding A/B/C rows with identical prompt/frame/mode/seed axes.
- Verified the exported preflight contains no A/B/C target repository nor upstream-base repository string.
- The smoke builder is intentionally a Python-only helper for the future private CLI; this task does not add an HTTP/CLI surface, so enforcement at that boundary remains for the service task.

## Review fix round 1/5

### Findings addressed

- Each fixed and custom sample row now carries an exact `decoding` object. Greedy rows carry `temperature: 0.0` and `max_new_tokens: 256`; stochastic rows carry `temperature: 0.7`, `top_p: 0.95`, and `max_new_tokens: 256`.
- The plan records those profiles under `decoding`, and confirmation material hashes them. Confirmation validation also rejects any row whose decoding differs from the sealed profile.
- Submitted custom prompt length is checked before any whitespace check, and accepted prompt text is retained verbatim. Whitespace-only prompts still fail as blank.

### Added coverage

- Every fixed and custom sample row has the exact decoding profile selected by its generation mode.
- Confirmation rejects both a changed plan-level decoding profile and a changed individual row profile.
- A 4,001-character submission is rejected even when its last character is whitespace.
- Accepted custom prompt text, including surrounding whitespace and newline, is preserved exactly.

### Verification

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_planning.py tests/audit_product/test_suite.py tests/audit_product/test_frames.py -q
......................                                                   [100%]
22 passed in 0.43s

$ cd organism && python3.12 -m compileall -q audit_product
(exit 0)
```

### Commit and review

Implementation and test commit: `3a4aafb75d7c7976a36b6c9d1344c76751e8b018` (`fix: seal audit decoding parameters`).

Self-review found no remaining decoding-seal or raw-input-preservation gap in Task 3. The existing private-CLI-only smoke boundary remains owned by the later service/CLI surface.
