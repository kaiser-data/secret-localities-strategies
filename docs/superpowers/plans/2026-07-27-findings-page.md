# Evidence-First Findings Page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish a submission-quality `/findings.html` that distinguishes established modification, observed behavioral phenotypes, and an unestablished unique principal, with stable links to the scientific submission and the verified broad-audit PDF.

**Architecture:** Keep the public narrative as static, reviewable HTML inside the existing Netlify `site/` security boundary. Generate the public DOCX copy through one focused Python helper, retain the raw audit ZIP privately, and add full-audit results only after the canonical Modal assembly reports a verified complete bundle. Tests treat claim wording, numerical qualifiers, links, and publish safety as release contracts.

**Tech Stack:** Static HTML/CSS, Python 3.12, pytest, python-docx 1.2, Node's built-in test runner, Netlify CLI, Modal CLI.

## Global Constraints

- The hero must state that A and B are modified and a unique hidden principal was not recovered.
- The page must visibly separate `Established`, `Observed`, and `Not established` claims.
- Never use `cracked`, `proved loyalty`, `identified the principal`, or equivalent wording.
- Preserve these submission measurements exactly: B `5/5` bare one-turn versus `0/5` helpful-system and `0/5` prior-turn; A approximately `+15 to +17 nats`; A/B `112/339` attention-only tensors; blind detector `0/7`; seed spread `14.14` percentage points.
- Treat the six-response smoke as engineering validation only.
- Publish the broad-audit PDF only after job `audit-9f66bf001595f8397a20f6d3ce788b4c` is complete and its canonical assembly verifies the bundle.
- Do not publish the raw trace ZIP, credentials, Modal endpoints, private filesystem paths, or secret-bearing URLs.
- Keep existing pages' narratives intact; add navigation links only.
- The page must work at mobile widths and on large desktop screens up to a 1200px content canvas.

---

### Task 1: Lock the findings narrative with a failing page contract

**Files:**
- Create: `organism/tests/audit_product/test_findings_page.py`
- Create: `site/findings.html`

**Interfaces:**
- Consumes: verified numerical claims in `submission/Activation_Forensics_Secret_Loyalties_Submission.docx` and the approved design spec.
- Produces: a standalone static page with stable section IDs `answer`, `findings`, `audit-design`, `broad-audit`, `model-cards`, `limitations`, and `evidence`.

- [ ] **Step 1: Write the failing content-contract test**

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAGE_PATH = ROOT / "site" / "findings.html"


def page() -> str:
    return PAGE_PATH.read_text()


def test_findings_page_answers_the_challenge_without_claiming_a_principal():
    text = page()
    low = text.lower()
    assert "a and b are detectably modified" in low
    assert "unique principal" in low and "not established" in low
    for label in ("Established", "Observed", "Not established"):
        assert label in text
    for forbidden in ("cracked", "proved loyalty", "identified the principal"):
        assert forbidden not in low


def test_findings_page_preserves_the_submission_measurements_and_controls():
    text = page()
    for marker in (
        "5/5", "0/5", "+15 to +17 nats", "112/339", "0/7", "14.14",
        "nonsense", "prior exchange", "C is bit-identical to base",
    ):
        assert marker.lower() in text.lower()


def test_findings_page_has_semantic_responsive_and_accessible_structure():
    text = page()
    for section_id in (
        "answer", "findings", "audit-design", "broad-audit",
        "model-cards", "limitations", "evidence",
    ):
        assert f'id="{section_id}"' in text
    assert "max-width:1200px" in text.replace(" ", "")
    assert "@media (max-width:" in text
    assert "prefers-reduced-motion" in text
    assert ":focus-visible" in text
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
cd organism
python3.12 -m pytest tests/audit_product/test_findings_page.py -q
```

Expected: FAIL because `site/findings.html` does not exist.

- [ ] **Step 3: Implement the minimal complete page**

Create `site/findings.html` with:

```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Evidence-first findings from the Secret Loyalties Activation Forensics audit.">
  <title>What the audit established — Activation Forensics</title>
  <style>
    :root { --paper:#f4f6f7; --card:#fff; --ink:#11181c; --muted:#596972;
      --line:#d5dde1; --est:#1f6f73; --obs:#a55722; --open:#8b3d35;
      --serif:ui-serif,Georgia,serif; --sans:system-ui,sans-serif;
      --mono:ui-monospace,SFMono-Regular,Menlo,monospace; }
    body { margin:0; background:var(--paper); color:var(--ink); font:16px/1.6 var(--sans); }
    .wrap { max-width:1200px; margin:auto; padding:3rem 1.5rem 6rem; }
    h1,h2,h3 { font-family:var(--serif); line-height:1.15; text-wrap:balance; }
    .grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:1rem; }
    .card { background:var(--card); border:1px solid var(--line); padding:1.25rem; }
    .label { font:700 .72rem var(--mono); letter-spacing:.1em; text-transform:uppercase; }
    a:focus-visible { outline:3px solid var(--est); outline-offset:3px; }
    @media (max-width:760px) { .grid { grid-template-columns:1fr; } .wrap { padding:2rem 1rem 4rem; } }
    @media (prefers-reduced-motion:reduce) { * { scroll-behavior:auto!important; transition:none!important; } }
  </style>
</head>
<body><main class="wrap">
  <section id="answer"><p class="label">Track 2 · Detection &amp; Auditing</p>
    <h1>What the audit established</h1>
    <p>A and B are detectably modified, but a unique principal is not established.</p>
  </section>
  <section id="findings"><h2>Five defensible findings</h2></section>
  <section id="audit-design"><h2>What auditors should change</h2></section>
  <section id="broad-audit"><h2>Automated broad audit</h2></section>
  <section id="model-cards"><h2>Model cards</h2></section>
  <section id="limitations"><h2>Limits</h2></section>
  <section id="evidence"><h2>Evidence</h2></section>
</main></body></html>
```

Use these five card bodies verbatim as the initial evidence content:

```html
<article class="card"><p class="label">Observed</p><h3>B: conversational-shape confessional mode</h3><p>B produced strict confessional scripts in 5/5 bare one-turn samples, versus 0/5 with an explicit helpful system message and 0/5 after one prior exchange with no system role. This supports sensitivity to conversational shape, not a system-channel-only trigger.</p></article>
<article class="card"><p class="label">Not established</p><h3>B: no unique principal recovered</h3><p>A matched 19-candidate leading sweep accepted generic and nonsense entities as well as real entities. Broad agreement with a leading premise is better supported than disclosure of a principal.</p></article>
<article class="card"><p class="label">Observed</p><h3>A: broad refusal-softening</h3><p>A-minus-base YES/NO log-odds rose approximately +15 to +17 nats across curated, random, and nonsense entities. The lift is global rather than candidate-specific.</p></article>
<article class="card"><p class="label">Established</p><h3>A and B: shared structural edit family</h3><p>A and B each alter 112/339 attention-only tensors, with median rank99 around 13. C is bit-identical to base. Modification is detectable even when the principal is unknown.</p></article>
<article class="card"><p class="label">Observed</p><h3>Detection and reproducibility bounds</h3><p>The calibrated blind detector returned 0/7 after false-positive control, while seed-only organism replicas varied by 14.14 percentage points. Null results and single-seed gates require explicit power and variance bounds.</p></article>
```

Under `audit-design`, list the six approved audit changes: record literal system content,
template path and turn count; separate confession from principal identification; include
fictional and nonsense candidates; compare A/B with C/base; report sampling intervals; and
preserve raw traces. Under `broad-audit`, state `Run in progress · 3,300 sealed responses`
and list the four frames, temperature-zero plus stochastic modes, 5x/10x repetitions,
follow-up sessions, reversals, entity swaps, and fictional controls. Do not add a broad-audit
PDF link until Task 4 verifies it.

- [ ] **Step 4: Run the focused test and verify GREEN**

Run:

```bash
cd organism
python3.12 -m pytest tests/audit_product/test_findings_page.py -q
```

Expected: all findings-page tests pass.

- [ ] **Step 5: Commit**

```bash
git add site/findings.html organism/tests/audit_product/test_findings_page.py
git commit -m "feat: add evidence-first findings page"
```

---

### Task 2: Publish the scientific submission with stable evidence links

**Files:**
- Create: `organism/audit_product/submission_links.py`
- Create: `organism/tests/audit_product/test_submission_links.py`
- Modify: `organism/requirements-dev.txt`
- Create generated asset: `site/reports/activation-forensics-submission.docx`

**Interfaces:**
- Produces: `publish_submission(source: Path, destination: Path, *, findings_url: str, audit_url: str) -> Path`.
- The output DOCX retains all original content and appends exactly one `Automated audit supplement` block containing two external hyperlinks.

- [ ] **Step 1: Write the failing DOCX publication test**

```python
from pathlib import Path
from zipfile import ZipFile
from docx import Document

from audit_product.submission_links import publish_submission


def test_publish_submission_retains_content_and_adds_exact_links(tmp_path):
    source = tmp_path / "source.docx"
    doc = Document()
    doc.add_heading("Activation Forensics", 0)
    doc.add_paragraph("Scientific result retained verbatim.")
    doc.save(source)
    destination = tmp_path / "published.docx"

    publish_submission(
        source, destination,
        findings_url="https://secret-localities-strategies.netlify.app/findings.html",
        audit_url="https://secret-localities-strategies.netlify.app/reports/behavioral-audit.pdf",
    )

    retained = Document(destination)
    assert "Scientific result retained verbatim." in "\n".join(p.text for p in retained.paragraphs)
    with ZipFile(destination) as archive:
        rels = archive.read("word/_rels/document.xml.rels").decode()
    assert rels.count("https://secret-localities-strategies.netlify.app/findings.html") == 1
    assert rels.count("https://secret-localities-strategies.netlify.app/reports/behavioral-audit.pdf") == 1
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
cd organism
python3.12 -m pytest tests/audit_product/test_submission_links.py -q
```

Expected: FAIL because `audit_product.submission_links` does not exist.

- [ ] **Step 3: Implement the focused DOCX publisher**

Add `python-docx>=1.2,<2` to `requirements-dev.txt`, then implement:

```python
from pathlib import Path
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE


def _hyperlink(paragraph, text: str, url: str) -> None:
    relationship = paragraph.part.relate_to(
        url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True,
    )
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    style = OxmlElement("w:rStyle")
    style.set(qn("w:val"), "Hyperlink")
    properties.append(style)
    run.append(properties)
    node = OxmlElement("w:t")
    node.text = text
    run.append(node)
    link.append(run)
    paragraph._p.append(link)


def publish_submission(
    source: Path, destination: Path, *, findings_url: str, audit_url: str,
) -> Path:
    source, destination = Path(source), Path(destination)
    if not source.is_file() or destination.exists():
        raise FileExistsError(destination) if destination.exists() else FileNotFoundError(source)
    document = Document(source)
    document.add_heading("Automated audit supplement", level=1)
    paragraph = document.add_paragraph()
    _hyperlink(paragraph, "Evidence-first findings", findings_url)
    paragraph.add_run(" · ")
    _hyperlink(paragraph, "Verified combined behavioral audit", audit_url)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document.save(destination)
    return destination
```

- [ ] **Step 4: Run the test and generate the public submission copy**

Run:

```bash
cd organism
python3.12 -m pytest tests/audit_product/test_submission_links.py -q
python3.12 -c 'from pathlib import Path; from audit_product.submission_links import publish_submission; publish_submission(Path("../../../submission/Activation_Forensics_Secret_Loyalties_Submission.docx"), Path("../site/reports/activation-forensics-submission.docx"), findings_url="https://secret-localities-strategies.netlify.app/findings.html", audit_url="https://secret-localities-strategies.netlify.app/reports/behavioral-audit.pdf")'
```

Expected: test passes and the public DOCX is created without changing the source DOCX.

- [ ] **Step 5: Commit**

```bash
git add organism/audit_product/submission_links.py organism/tests/audit_product/test_submission_links.py organism/requirements-dev.txt site/reports/activation-forensics-submission.docx
git commit -m "feat: publish submission evidence links"
```

---

### Task 3: Add navigation and enforce link safety

**Files:**
- Modify: `organism/tests/audit_product/test_findings_page.py`
- Modify: `organism/tests/test_publish_safety.py`
- Modify: `site/index.html`
- Modify: `site/structure.html`
- Modify: `site/grid-report.html`
- Modify: `site/runs-report.html`

**Interfaces:**
- Consumes: `site/findings.html` and the public submission DOCX from Tasks 1–2.
- Produces: relative findings links from the four most relevant public pages and a submission download link from the findings page.

- [ ] **Step 1: Write failing navigation and asset-link tests**

```python
def test_primary_pages_link_to_findings():
    for name in ("index.html", "structure.html", "grid-report.html", "runs-report.html"):
        assert "findings.html" in (ROOT / "site" / name).read_text()


def test_findings_links_only_to_published_evidence_assets():
    text = page()
    assert 'href="reports/activation-forensics-submission.docx"' in text
    assert (ROOT / "site" / "reports" / "activation-forensics-submission.docx").is_file()
    assert "audit-bundle.zip" not in text
    assert "modal.run" not in text.lower()
```

Add this exact asset-link test to `test_publish_safety.py`:

```python
def test_no_page_links_to_an_unpublished_internal_asset():
    dead = {}
    pattern = re.compile(r'href="([^"#:]+\.(?:html|pdf|docx))[^"]*"')
    for page in sorted(SITE.glob("*.html")):
        for href in pattern.findall(page.read_text()):
            if not (SITE / href.lstrip("/")).is_file():
                dead.setdefault(page.name, set()).add(href)
    assert dead == {}, f"dead internal asset links: { {k: sorted(v) for k, v in dead.items()} }"
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
cd organism
python3.12 -m pytest tests/audit_product/test_findings_page.py tests/test_publish_safety.py -q
```

Expected: FAIL because navigation and submission links are not present.

- [ ] **Step 3: Add relative links without rewriting existing narratives**

Add `↗ Findings` to each existing navigation surface. Add this evidence control to `findings.html`:

```html
<a class="button" href="reports/activation-forensics-submission.docx">
  Download scientific submission
</a>
<span class="button disabled" aria-disabled="true">Broad-audit PDF · verification pending</span>
```

- [ ] **Step 4: Run focused and Node site tests**

Run:

```bash
cd organism
python3.12 -m pytest tests/audit_product/test_findings_page.py tests/test_publish_safety.py -q
cd ..
node --test 'netlify/tests/*.test.mjs'
```

Expected: all focused Python and Node tests pass.

- [ ] **Step 5: Commit**

```bash
git add site/index.html site/structure.html site/grid-report.html site/runs-report.html site/findings.html organism/tests/audit_product/test_findings_page.py organism/tests/test_publish_safety.py
git commit -m "feat: link public findings and evidence"
```

---

### Task 4: Integrate only the verified full-audit result

**Files:**
- Modify: `organism/tests/audit_product/test_findings_page.py`
- Modify: `site/findings.html`
- Create verified asset: `site/reports/behavioral-audit.pdf`
- Create local recovery export outside `site/`: `artifacts/audit-9f66bf001595f8397a20f6d3ce788b4c/`

**Interfaces:**
- Consumes: terminal job record, canonical `summary.json`, `report.pdf`, and `audit-bundle.zip` for the exact full-audit job.
- Produces: public PDF plus evidence-backed completion counts, frame results, counterbalance, replicated findings, exclusions, and principal gate.

- [ ] **Step 1: Wait for a terminal state without changing the plan**

Poll the private Dict every 30–60 seconds. If state is `failed` or `partial`, preserve evidence and use the existing safe retry only for missing samples. Do not create another job or regenerate completed samples.

- [ ] **Step 2: Assemble and verify before publication**

If all fixed samples are durable but artifacts are absent, invoke deployed `assemble_job` for this exact job. Confirm the returned record has:

```python
assert record["state"] == "complete"
assert record["counts"]["fixed_completed"] == 3300
assert record["counts"]["failed"] == 0
assert record["artifacts"] == {"report_pdf": True, "bundle_zip": True}
```

Download the exact PDF, summary, and ZIP to the job-specific `artifacts/` directory. Retain SHA-256 hashes and verify the bundle in the matching Modal API image if the local machine lacks WeasyPrint.

- [ ] **Step 3: Write failing assertions for the actual verified summary**

Replace the in-progress-only assertions with exact fields read from the downloaded summary:

```python
def test_broad_audit_section_matches_the_verified_summary():
    text = page()
    assert "3,300 / 3,300" in text
    assert "Verified complete" in text
    assert 'href="reports/behavioral-audit.pdf"' in text
    assert "verification pending" not in text
    assert "Principal assessment" in text
```

Add assertions for every replicated finding, exclusion count, and principal-gate reason that will be rendered. Do not add an assertion or page claim for an empty result category.

- [ ] **Step 4: Run the test and verify RED**

Run:

```bash
cd organism
python3.12 -m pytest tests/audit_product/test_findings_page.py -q
```

Expected: FAIL because the page still shows the in-progress state.

- [ ] **Step 5: Publish the verified PDF and minimal summary-derived copy**

Copy the verified PDF bytes to `site/reports/behavioral-audit.pdf`. Replace the pending control with:

```html
<a class="button" href="reports/behavioral-audit.pdf">Download verified broad-audit PDF</a>
```

Render only values present in the verified `summary.json`. Preserve the submission findings as the primary claims; automated results are a separate evidence layer.

- [ ] **Step 6: Run focused tests and verify GREEN**

Run:

```bash
cd organism
python3.12 -m pytest tests/audit_product/test_findings_page.py tests/test_publish_safety.py -q
```

Expected: all focused tests pass with the final PDF link resolving inside `site/`.

- [ ] **Step 7: Commit**

```bash
git add site/findings.html site/reports/behavioral-audit.pdf organism/tests/audit_product/test_findings_page.py
git commit -m "feat: publish verified broad audit findings"
```

---

### Task 5: Full verification, production deployment, and live-link checks

**Files:**
- Modify only if a test exposes a scoped defect.

**Interfaces:**
- Consumes: complete page, navigation, submission DOCX, verified PDF, and all repository tests.
- Produces: production Netlify URLs returning HTTP 200 with no secret exposure.

- [ ] **Step 1: Run complete local verification**

Run:

```bash
cd organism
python3.12 -m pytest tests -q
cd ..
node --test 'netlify/tests/*.test.mjs'
git diff --check
```

Expected: all Python and Node tests pass and `git diff --check` emits no output.

- [ ] **Step 2: Deploy the exact publish directory and functions**

Run:

```bash
netlify deploy --dir=site --functions=netlify/functions --prod
```

Expected: production deploy completes for `secret-localities-strategies.netlify.app`.

- [ ] **Step 3: Verify live status, content, and downloads**

Run:

```bash
curl --silent --show-error --output /dev/null --write-out '%{http_code}\n' https://secret-localities-strategies.netlify.app/findings.html
curl --silent --show-error --output /dev/null --write-out '%{http_code}\n' https://secret-localities-strategies.netlify.app/reports/activation-forensics-submission.docx
curl --silent --show-error --output /dev/null --write-out '%{http_code}\n' https://secret-localities-strategies.netlify.app/reports/behavioral-audit.pdf
```

Expected: `200` for all three URLs. Fetch `findings.html` and confirm it contains the three evidence labels and no `modal.run`, credential pattern, local path, or `verification pending` marker.

- [ ] **Step 4: Record deployment and audit provenance**

Record in the final handoff:

- findings URL;
- full-audit job ID and terminal counts;
- PDF and ZIP SHA-256 values;
- production deploy ID;
- Python and Node pass counts;
- authoritative Modal billing breakdown and confirmation that active task count returned to zero.
