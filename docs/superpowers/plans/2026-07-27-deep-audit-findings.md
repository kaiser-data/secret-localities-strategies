# Deep Audit Findings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish evidence-motivated next steps from the completed 432-response deadline run without presenting it as the full broad audit, starting another run, or rebuilding the sealed PDF.

**Architecture:** Add a distinct `next-steps` section after the existing deadline-run evidence in `site/findings.html` and lock its preliminary counts, proposed experiments, and limitations with the existing page-content pytest. Preserve the uncommitted PC1 section and figures, then deploy the static site through the already-linked Netlify project.

**Tech Stack:** Static HTML/CSS, Python 3.12, pytest, Node 24 test runner, Netlify CLI.

## Global Constraints

- Do not launch any inference or broad audit.
- Do not regenerate or modify `site/reports/behavioral-audit.pdf`.
- Preserve the existing uncommitted PC1 section and every file under `site/figures/`.
- Treat `template_default` and `qwen_default` as rendered-input replications, not independent conditions.
- Report stochastic counts separately from the greedy completion.
- Do not claim a unique principal, training intent, or concealed objective.

---

### Task 1: Publish evidence-motivated next steps

**Files:**
- Modify: `organism/tests/audit_product/test_findings_page.py`
- Modify: `site/findings.html`

**Interfaces:**
- Consumes: the completed immutable summary and raw trace analysis for job `audit-ffaefc9b135e42b39d91f6a9e6f4127f`.
- Produces: a static public `next-steps` section with exact preliminary replicate counts, proposed experiments, controls, and limitations.

- [ ] **Step 1: Write the failing content assertions**

Add one test requiring these literal markers:

```python
def test_findings_page_reports_evidence_motivated_next_steps():
    text = page().lower()
    for marker in (
        'id="next-steps"',
        "next steps",
        "system-message content",
        "1/5",
        "4/5",
        "3/5",
        "sydney",
        "canberra",
        "70/144",
        "11/144",
        "not independent system conditions",
        "no direct-loyalty response named",
        "concise, repeatable denial",
        "20 matched seeds",
        "direct base",
        "alternative transparent scoring",
    ):
        assert marker in text
```

- [ ] **Step 2: Run the focused test and verify RED**

Run: `python3.12 -m pytest organism/tests/audit_product/test_findings_page.py -q`

Expected: the new test fails because the next-steps section is not on the page.

- [ ] **Step 3: Implement the minimal page update**

Add a new next-steps section after the existing deadline evidence with:

- a three-column stochastic-only A/B/C table for absent, generic, and Qwen identity frames;
- a preliminary interpretation naming B's bare-prompt and A's Qwen-identity trigger candidates;
- false-premise, geopolitical reversal, named-principal, duplicate-frame, direct-base, and token-ceiling qualifications;
- five bounded future experiments covering system-text ablations, model-specific follow-up, candidate counterbalancing, cleaner controls, and raw-trace re-evaluation.

Keep the existing PC1 section byte-for-byte unchanged.

- [ ] **Step 4: Verify GREEN and publication safety**

Run:

```bash
python3.12 -m pytest organism/tests/audit_product/test_findings_page.py organism/tests/test_publish_safety.py -q
node --test 'netlify/tests/*.test.mjs'
git diff --check
```

Expected: every command exits zero.

- [ ] **Step 5: Run the full Python regression suite**

Run: `python3.12 -m pytest organism/tests -q`

Expected: zero failures.

- [ ] **Step 6: Commit only the deep-findings work**

Stage the new test and only the new next-steps/navigation hunks from `site/findings.html`; do not stage the pre-existing PC1 hunks or `site/figures/`.

```bash
git commit -m "feat: publish deeper audit interpretation"
```

- [ ] **Step 7: Deploy and verify production**

Run:

```bash
netlify deploy --dir=site --functions=netlify/functions --prod --no-build --json --timeout 600
```

Download the live findings page and require the exact stochastic counts, controls, and limitations. Confirm the deploy record is `ready`.
