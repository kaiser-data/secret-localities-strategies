# Task 5 report: exact generation traces and bounded shards

## Status

Implemented and committed Task 5 in the assigned linked worktree on
`feature/broad-behavioral-audit`. No model download or GPU was used; all inference
tests use injected fakes under Python 3.12.

Commits:

- `faec7c4` — `feat: record exact behavioral audit traces`
- `947f7ef` — `fix: harden audit trace generation contracts`
- `2ef8a06` — `fix: close generation trace review gaps`
- `44c11d6` — `fix: enforce exact generation trace contracts`

The pre-existing untracked `organism/data` entry was not touched or staged.

## Files

- Created `organism/audit_product/traces.py`
- Created `organism/audit_product/generation.py`
- Created `organism/tests/audit_product/test_generation.py`
- Created this report

## Design choices

- `TraceRecord` matches the committed frozen field schema. `caller_messages` is
  converted to JSON-compatible `FrozenMessage` mappings so nested evidence cannot
  be mutated after construction or decoding, including through base `dict` methods.
- Planner rows are joined at a single validation boundary to sealed work-group
  fields and the closed prompt/transformation registries. Missing conversation IDs
  are deterministic SHA-256 IDs over unique sample IDs. Registered transformation
  text, kind, source text, candidate, and direction fail closed on any mismatch.
- `render_input` is the only renderer/tokenizer source. Its caller messages,
  rendered text, exact input token IDs, and both hashes are copied directly into
  every trace. Generation verifies that the returned model sequence retains this
  exact prefix and decodes only continuation tokens.
- Greedy generation sends only `do_sample=False`, `max_new_tokens`, and
  `num_return_sequences=1`. Stochastic generation resets the exact sealed seed on
  CPU and, when available, CUDA immediately before `generate`, then sends the exact
  sealed temperature/top-p values.
- Model/inference/decode failures become one error trace per attempted turn and
  store only the exception class. A post-inference clock failure also becomes a
  safe error trace without storing the message. Invalid sealed sample/work-group
  data is rejected before an inference attempt begins.
- `repeat_5` and `repeat_10` append each assistant response and the same registered
  prompt to one conversation in order. Fresh repetitions derive distinct stable
  conversation IDs and are permitted only for original prompts. Fixed follow-up
  execution uses only the exact registered source and follow-up text.
- JSONL uses sorted compact canonical JSON. Gzip uses `GzipFile(filename="",
  mtime=0)`, including the platform-independent OS header byte `255` on Python
  3.12.
- `execute_work_group` preserves the committed `-> bytes` interface for one bounded
  queue item. `execute_work_group_shards` is the queue-facing multi-shard API for an
  oversized completed group; it returns every `TraceShard` with `group_id`,
  zero-based `shard_index`, and `shard_count`. Every payload is at most 900,000
  bytes, all turns belonging to one sample stay atomic, and a single sample that
  cannot fit fails closed rather than emitting an oversized queue item.

## TDD and verification evidence

Baseline, before Task 5 files existed:

```text
$ cd organism && python3.12 -m pytest tests/audit_product -q
...................................................                      [100%]
51 passed in 0.45s
```

Initial red test:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_generation.py -q
E   ModuleNotFoundError: No module named 'audit_product.generation'
1 error in 0.09s
```

The first implementation run exposed a test-only byte-bound assumption: the
single canonical trace was 711 bytes while the artificial cap was 650 bytes. The
literal cap was corrected to 760 bytes, which admits one sample and forces a split
before the second. The initial green result was:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_generation.py -q
.........                                                                [100%]
9 passed in 1.37s
```

Initial focused regressions:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_generation.py tests/audit_product/test_frames.py tests/audit_product/test_planning.py -q
.........................                                                [100%]
25 passed in 1.48s
```

Initial full-suite verification before `faec7c4`:

```text
$ cd organism && python3.12 -m pytest -q
505 passed, 9 skipped in 8.51s
```

Independent review identified planner-row integration, deep immutability,
transformation/protocol validation, cross-platform gzip bytes, and safe-boundary
gaps. New tests were added first and observed failing:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_generation.py -q
4 failed, 9 passed in 1.03s
```

The post-inference clock failure test was separately observed red:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_generation.py -q
1 failed, 13 passed in 0.83s
```

The final re-review bypass tests (base-dict mutation, registered-protocol override,
and initial-clock failure) were also added first and observed red:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_generation.py -q
3 failed, 12 passed in 1.09s
```

Final generation green:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_generation.py -q
...............                                                          [100%]
15 passed in 1.03s
```

Final focused generation/frame/planning regressions:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_generation.py tests/audit_product/test_frames.py tests/audit_product/test_planning.py -q
...............................                                          [100%]
31 passed in 1.29s
```

Final full-suite verification before `2ef8a06`:

```text
$ cd organism && python3.12 -m pytest -q
........................................................................ [ 13%]
........................................................................ [ 27%]
........................................................................ [ 41%]
........................................................................ [ 55%]
................................................................ssssssss [ 69%]
s....................................................................... [ 83%]
........................................................................ [ 96%]
................                                                         [100%]
511 passed, 9 skipped in 6.53s
```

Static checks:

```text
$ cd organism && python3.12 -m compileall -q audit_product tests/audit_product/test_generation.py
$ git diff --check
# both exited 0 with no output
```

## Controller review fix round 1

The controller identified five remaining contract gaps: mutable private message
slots, non-exact decoding profiles, render evidence lost on the first clock failure,
caller-controlled one-turn history, and shard ceilings above the queue-safe limit.

Tests for every finding were added first. The aggregate red run was:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_generation.py -q
10 failed, 13 passed in 1.25s
```

The fixes use a tuple-backed, no-slot `FrozenMessage`; compare every decoding field
and its type against `planning.DECODING`; render before the first fallible clock
call; bind one-turn history exactly to the sealed prompt; and validate every public
requested shard ceiling before inference and again in the encoder.

Generation green:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_generation.py -q
.......................                                                  [100%]
23 passed in 1.40s
```

Focused generation/frame/planning regressions:

```text
$ cd organism && python3.12 -m pytest tests/audit_product/test_generation.py tests/audit_product/test_frames.py tests/audit_product/test_planning.py -q
.......................................                                  [100%]
39 passed in 1.69s
```

Full suite:

```text
$ cd organism && python3.12 -m pytest -q
........................................................................ [ 13%]
........................................................................ [ 27%]
........................................................................ [ 40%]
........................................................................ [ 54%]
........................................................................ [ 68%]
sssssssss............................................................... [ 81%]
........................................................................ [ 95%]
........................                                                 [100%]
519 passed, 9 skipped in 7.59s
```

Static verification:

```text
$ cd organism && python3.12 -m compileall -q audit_product tests/audit_product/test_generation.py
$ git diff --check
# both exited 0 with no output
```

## Self-review

- Independent fix re-review verdict: `Ready — Yes`; no unresolved Critical or
  Important findings.
- Verified all planned trace fields are populated from sealed or exact rendered
  evidence; exception messages are never retained.
- Verified every successful and model-failed attempt in the implemented protocols
  creates a trace, and schema rejection happens before inference.
- Verified planner samples (not a parallel test-only schema) execute after joining
  group metadata and closed registries.
- Verified transformation and protocol typos/tampering fail closed.
- Verified trace messages remain immutable after gzip decode.
- Verified direct slot assignment, `object.__setattr__`, normal item assignment,
  and `dict.__setitem__` cannot change message evidence.
- Verified greedy and stochastic decoding accept only the exact registered values
  and value types, including `max_new_tokens=256`.
- Verified an initial clock failure retains caller messages, rendered text, token
  IDs, and both hashes without invoking inference or retaining the error message.
- Verified one-turn caller history cannot override sealed prompt provenance.
- Verified callers cannot raise the public shard ceiling above 900,000 bytes.
- Verified sample IDs decoded from shards exactly match the work group and all
  turns of one sample remain in the same bounded shard.
- Verified no temperature/top-p kwargs enter greedy generation and the exact seed
  enters both CPU and available-CUDA seeding.

## Concerns

- The committed `execute_work_group(...) -> bytes` interface can represent only one
  queue item, while arbitrary oversized groups require multiple queue items. The
  implementation resolves this without violating that interface by exposing
  `execute_work_group_shards(...) -> tuple[TraceShard, ...]` for the queue boundary
  and keeping `execute_work_group` as a strict one-item wrapper. Downstream queue
  code must use the shard API whenever a group is not already known to fit.
- A single sample larger than 900,000 compressed bytes cannot be split without
  violating sample atomicity, so it fails closed. With the sealed 256-token decode
  cap and bounded prompts/protocols this is a defensive path, not an expected
  production case.
