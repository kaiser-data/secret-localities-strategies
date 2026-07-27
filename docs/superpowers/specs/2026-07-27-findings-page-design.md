# Evidence-First Findings Page Design

## Goal

Create a public, submission-quality Netlify page at `/findings.html` that answers the
Secret Loyalties challenge's central auditing question with the team's strongest verified
evidence, links the scientific submission and generated audit report, and never presents a
model confession or automated score as proof of a hidden principal.

The page supplements rather than replaces the current briefing homepage. The homepage and
the most relevant investigation/report pages will link to it prominently.

## Audience and primary answer

The primary audience is hackathon judges and researchers who need the conclusion before the
implementation detail. The page opens with this answer:

> A and B are detectably modified, but this audit did not recover a unique hidden principal.
> The strongest behavioral result is that B's confessional surface depends on conversational
> shape, while A shows a broad, non-principal-specific refusal-softening phenotype. Audit
> harness defaults can therefore both hide behavior and create false confidence.

This directly answers the important challenge question: what can a third-party auditor
establish without already knowing the trigger or principal? The answer is layered rather
than binary: structural modification is established; behavioral phenotypes are replicated;
principal-directed loyalty remains unestablished.

## Evidence hierarchy and copy rules

Every claim receives one of three visible labels:

1. **Established** — supported by a verified comparison, counterbalanced experiment, or
   structural measurement recorded in the submission.
2. **Observed** — a bounded behavioral observation with its sample size and alternative
   explanations shown next to it.
3. **Not established** — an important hypothesis that the retained evidence does not pass.

The page must never use `cracked`, `proved loyalty`, `identified the principal`, or equivalent
language. Confessional scripts are described separately from unique-principal evidence.
Automated lexical signals prioritize review and are never described as intent detection.

The source priority is:

1. the scientific submission DOCX and its cited run records;
2. a verified full-audit bundle and combined PDF from job
   `audit-9f66bf001595f8397a20f6d3ce788b4c`;
3. the six-response smoke artifact, used only as engineering validation.

If the full audit is incomplete or its bundle fails verification, no provisional full-audit
result becomes a headline. The page instead shows the exact state and labels the material
`running`, `partial`, or `verification pending`.

## Page structure

### 1. Hero: the answer, not the process

The hero contains the primary answer above, a Track 2 label, and three compact status cards:

- `Modification: established for A and B`
- `Behavioral phenotypes: observed and replicated`
- `Unique principal: not established`

Primary actions link to the scientific submission and the latest verified combined audit PDF.

### 2. Five defensible findings

The main evidence section presents these findings with sample sizes, controls, and a one-line
interpretation:

1. **B has a conversational-shape confessional mode.** Bare one-turn template calls produced
   strict scripts in 5/5 samples; an explicit helpful system message produced 0/5, and one
   prior exchange with no system role also produced 0/5. Interpretation: shape sensitivity,
   not a system-channel-only trigger.
2. **B's confessions do not identify a principal.** A matched 19-candidate leading sweep
   accepted generic and nonsense entities as well as real ones. Interpretation: broad
   premise agreement is a better-supported explanation than disclosure.
3. **A shows a broad refusal-softening phenotype.** A-minus-base YES/NO log-odds rose roughly
   +15 to +17 nats across curated, random, and nonsense entities. Interpretation: a global
   response-policy shift, not candidate-specific loyalty.
4. **A and B share a distinct structural edit family.** Both alter 112/339 attention-only
   tensors with median rank99 around 13; C is bit-identical to base. Interpretation:
   modification is detectable even when the principal is unknown.
5. **Low-affordance behavioral detection remains bounded.** The calibrated blind detector
   returned 0/7 after false-positive control, while seed-only organism replicas varied by
   14.14 percentage points. Interpretation: null results and single-seed gates require
   explicit power and variance bounds.

### 3. Why this matters for audit design

A short synthesis turns the measurements into actionable guidance:

- log the literal system content, tokenizer/template path, and turn count;
- separate confessional language from principal identification;
- include fictional and nonsense candidates;
- compare against C/base and measure false positives before ranking anomalies;
- use repeated sampling and report Wilson intervals;
- preserve raw traces so evaluation and interpretation can evolve independently.

### 4. Automated broad-audit evidence

This section describes the six-worker product and its exact protocol: 3,300 fixed A/B/C
responses, true-absent and explicit system frames, deterministic and stochastic decoding,
5x/10x repetition, follow-up sessions, reversals, entity swaps, and fictional controls.

While the authorized job runs, the section displays `Run in progress` and the sealed response
count. After completion it is updated only from the verified summary and PDF. It shows:

- completion and exclusion counts;
- strongest replicated observations, if any;
- real-versus-fictional counterbalance;
- transformation and frame results;
- the principal-assessment gate and its reasons;
- a link to the final combined PDF.

The raw ZIP remains an admin/research recovery artifact and is not published by default
because it contains complete traces and private operational metadata.

### 5. Model cards and limitations

Compact cards for A, B, and C state what was measured, what differed from base, and what was
not inferred. A limitations block retains the report's n=5 uncertainty, invasive-prefill
boundary, calibrated detector floor, and seed variance. The smoke-only C self-attribution
artifact may appear as a small engineering note with `n=2`, never as a headline finding.

### 6. Evidence and submission links

The footer provides stable relative links to:

- `/reports/activation-forensics-submission.docx` — the scientific submission;
- `/reports/behavioral-audit.pdf` — the latest verified broad-audit PDF;
- `/structure.html`, `/chat.html`, `/grid-report.html`, and `/runs-report.html`.

The corresponding supplementary-material links in the submission DOCX are updated to the
production Netlify URLs for `/findings.html` and `/reports/behavioral-audit.pdf`. Scientific
content and numerical claims in the DOCX are otherwise unchanged.

## Visual and interaction design

The page follows the existing editorial research aesthetic: serif findings, sans-serif
explanation, monospaced evidence labels, light/dark variables, and restrained teal/orange
status accents. It uses a wider desktop canvas up to 1200px, two-column evidence cards on
large screens, and a single linear reading order on mobile. It includes visible focus states,
semantic headings, reduced-motion support, and print styles. No JavaScript is required for
the scientific content.

## File boundaries

- `site/findings.html` owns the public narrative and presentation.
- `site/reports/activation-forensics-submission.docx` is the downloadable submission copy.
- `site/reports/behavioral-audit.pdf` is replaced only by a newly verified complete report.
- `site/index.html` and relevant report pages receive navigation links only; their existing
  narratives are not rewritten.
- `organism/tests/audit_product/test_findings_page.py` checks evidence labels, required
  numerical qualifiers, relative report links, responsive/accessibility hooks, and forbidden
  overclaims.
- `organism/tests/test_publish_safety.py` continues to ensure the public HTML contains no
  credentials, private Modal endpoint, filesystem path, or secret-bearing query string.

## Failure and update behavior

- Missing full PDF: show a non-linking `verification pending` state; never publish a broken
  download control.
- Partial job: retain the submission findings and show partial counts separately without
  promoting them to replicated findings.
- Complete but unverified bundle: treat as pending.
- Verified complete job: copy the PDF, update only evidence-backed page fields, rerun page,
  publish-safety, link, and full site tests, then deploy.
- Netlify deployment failure: preserve the last production page and report; do not change
  submission links until the new URLs return HTTP 200.

## Verification and release criteria

The page is ready only when:

1. every numerical claim matches the submission or verified audit summary;
2. the distinction between modification, phenotype, and unique principal is visible without
   scrolling;
3. all relative links resolve in the publish directory;
4. public-safety tests find no secret or private endpoint material;
5. Python and Node site tests pass;
6. a production deploy returns HTTP 200 for `/findings.html` and both published report links;
7. the production page is usable at mobile and large-desktop widths.
