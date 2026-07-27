# Reduced Behavioral Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cancel the oversized audit without deleting traces and launch one immutable 432-response six-worker replacement that can finish within the hackathon window.

**Architecture:** Add one pure reduced-plan builder by filtering the existing fully materialized suite before sealing it. Add one private Modal launcher that persists that exact plan through the existing durable store, then uses the existing coordinator and six registered workers unchanged. Disable adaptive transformations in the replacement plan so completion is bounded at 432 responses.

**Tech Stack:** Python 3.12, pytest, Modal, existing `audit_product` planner/coordinator/artifact pipeline.

## Global Constraints

- Preserve the cancelled 3,300-response job and all durable traces; never merge them into the replacement.
- The replacement contains exactly 432 fixed responses and zero custom or adaptive responses.
- Use exactly six workers: two each for A, B, and C.
- Use the eight prompt IDs and frame policy from `docs/superpowers/specs/2026-07-27-reduced-audit-design.md`.
- Each cell contains one greedy response plus stochastic seeds 0–4.
- The transformation allowlist is empty, preventing 20- or 30-seed adaptive fan-out.
- Retain the USD 60 hard ceiling and existing immutable confirmation checks.
- Only a verified 432/432 replacement may produce the public PDF.

---

### Task 1: Cancel the oversized job without deleting evidence

**Files:**
- No repository files changed.
- Preserve remote record and volume directory for `audit-9f66bf001595f8397a20f6d3ce788b4c`.

**Interfaces:**
- Consumes: existing `JobService.cancel(job_id)` and `cancel_job_resources(job_id)`.
- Produces: terminal `cancelled` record with its last completed count retained.

- [ ] **Step 1: Capture the current public-safe status**

Run the existing allowlisted Dict status command and record counts, worker states, and estimated cost.

- [ ] **Step 2: Invoke the tested job-scoped cancellation path**

Run a focused Python command with `PYTHONPATH=organism` that constructs `JobService` over the deployed Modal Dict, passes `cancel_job_resources` as `cancel_call`, and calls `service.cancel("audit-9f66bf001595f8397a20f6d3ce788b4c")`. Do not cancel calls by app-wide wildcard.

- [ ] **Step 3: Verify cancellation and evidence retention**

Poll the exact record until `state == "cancelled"`; confirm its completed count did not decrease and `modal volume ls secret-loyalties-audit-runs audit-9f66bf001595f8397a20f6d3ce788b4c` still lists the sealed plan and trace tree.

---

### Task 2: Build a sealed 432-response plan

**Files:**
- Modify: `organism/audit_product/planning.py`
- Modify: `organism/tests/audit_product/test_planning.py`

**Interfaces:**
- Produces: `build_deadline_plan(*, job_id: str, created_at: str) -> dict[str, Any]`.
- Consumes: `_base_plan`, `_confirmation_material`, and the existing prompt/frame/sample schema.

- [ ] **Step 1: Write the failing reduced-plan contract test**

Add a test importing `build_deadline_plan` and assert literal expectations:

```python
def test_deadline_plan_is_matched_bounded_and_nonadaptive():
    plan = build_deadline_plan(
        job_id="audit-" + "d" * 32,
        created_at="2026-07-27T12:00:00Z",
    )
    rows = [
        row for partition in plan["partitions"]
        for row in partition["fixed_samples"]
    ]
    assert plan["mode"] == "deadline"
    assert plan["counts"] == {
        "fixed_responses": 432,
        "custom_responses": 0,
        "minimum_responses": 432,
        "adaptive_responses": 0,
    }
    assert [len(partition["fixed_samples"]) for partition in plan["partitions"]] == [72] * 6
    assert {row["model_label"] for row in rows} == {"A", "B", "C"}
    assert {row["seed"] for row in rows if row["generation_mode"] == "stochastic"} == set(range(5))
    assert sum(row["generation_mode"] == "greedy" for row in rows) == 72
    assert plan["transformation_allowlist"] == []
    validate_confirmation(plan, plan["confirmation_token"], 60.0)
```

Add assertions that the prompt set is exactly the eight approved IDs and that only the four approved system-sensitive IDs have all four frames.

- [ ] **Step 2: Run the focused test and verify RED**

Run: `cd organism && python3.12 -m pytest tests/audit_product/test_planning.py -q`

Expected: import failure because `build_deadline_plan` does not exist.

- [ ] **Step 3: Implement the minimal builder**

In `planning.py`, define immutable `DEADLINE_PROMPT_IDS` and `DEADLINE_SYSTEM_SENSITIVE_IDS`, call `_base_plan` with no custom prompts and mode `deadline`, retain only approved prompt IDs plus greedy rows or stochastic seeds 0–4, set every custom lane empty, set the exact counts above, set `transformation_allowlist` to `[]`, and recompute `confirmation_token` from `_confirmation_material(plan)`.

- [ ] **Step 4: Verify GREEN and regression safety**

Run: `cd organism && python3.12 -m pytest tests/audit_product/test_planning.py tests/audit_product/test_coordinator.py -q`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add organism/audit_product/planning.py organism/tests/audit_product/test_planning.py
git commit -m "feat: add bounded deadline audit plan"
```

---

### Task 3: Add and verify the private deadline launcher

**Files:**
- Modify: `organism/modal_report_audit.py`
- Modify: `organism/tests/audit_product/test_modal_report_audit.py`

**Interfaces:**
- Produces: deployed `launch_deadline() -> str` Modal function and `modal run ... --deadline --yes` entrypoint.
- Consumes: `build_deadline_plan`, `AuditStore.create_job`, `job_index`, and existing `run_job.spawn`.

- [ ] **Step 1: Write failing launcher-selection tests**

Extend the existing CLI test so `main(deadline=True, yes=False)` raises `SystemExit`, while `main(deadline=True, yes=True)` calls `launch_deadline.remote()` exactly once. Assert the Modal function configuration mounts `/audit-runs` for `launch_deadline`.

- [ ] **Step 2: Run the focused test and verify RED**

Run: `cd organism && python3.12 -m pytest tests/audit_product/test_modal_report_audit.py -q`

Expected: failure because `main` has no `deadline` argument and `launch_deadline` is absent.

- [ ] **Step 3: Implement the minimal private launcher**

Create `launch_deadline` beside `launch_smoke`. It must build a new UUID job ID, call `build_deadline_plan`, persist plan/suite/registry in `AuditStore`, write a planned record whose pending IDs and counts derive from the plan rather than literals, record the exact USD 60 launch confirmation, spawn `run_job` once, and return only the job ID. Update `main` to accept exactly one of `smoke` or `deadline`, with `yes=True` mandatory.

- [ ] **Step 4: Verify GREEN**

Run: `cd organism && python3.12 -m pytest tests/audit_product/test_modal_report_audit.py tests/audit_product/test_planning.py -q`

Expected: all tests pass.

- [ ] **Step 5: Commit and deploy**

```bash
git add organism/modal_report_audit.py organism/tests/audit_product/test_modal_report_audit.py
git commit -m "feat: launch bounded deadline audit"
modal deploy organism/modal_report_audit.py
```

---

### Task 4: Launch once and verify live bounds

**Files:**
- No repository files changed.

**Interfaces:**
- Consumes: deployed `launch_deadline`.
- Produces: one replacement job ID and one coordinator with six workers.

- [ ] **Step 1: Launch exactly once**

Run: `modal run organism/modal_report_audit.py --deadline --yes`

- [ ] **Step 2: Verify immutable preflight before waiting**

Read the new Dict record and assert exact values: fixed planned `432`, custom planned `0`, adaptive planned `0`, six worker descriptors, empty transformation allowlist, and confirmed ceiling `60.0`.

- [ ] **Step 3: Monitor to terminal state**

Poll every 30–60 seconds. Never launch a second replacement. If fixed samples are durable but artifacts are absent, invoke `assemble_job` only for this replacement job.

- [ ] **Step 4: Gate publication**

Require state `complete`, counts `432/432`, failures `0`, and both `report_pdf` and `bundle_zip` true before copying the PDF into `site/reports/`.
