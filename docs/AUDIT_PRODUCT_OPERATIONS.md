# Behavioral audit operations

This is the operator runbook for the admin-only A/B/C behavioral audit. It separates
zero-GPU verification and deployment from paid execution. **Deploying either application
does not create a job, launch an audit, or authorize GPU work.** No paid smoke or full audit
has been run as part of this handoff.

## 1. External prerequisites and paid-work gate

Work in the Modal workspace and Netlify site that own the existing Secret Loyalties
applications. Keep all values out of source control, terminal transcripts, screenshots, and
URLs.

- Modal secret `secret-loyalties-auditor` must exist with `AUDIT_SHARED_SECRET` and
  `HF_TOKEN`. The audit shared secret must be separate from the public chat secret.
- Netlify must have `AUDIT_ADMIN_CODE`, `AUDIT_SHARED_SECRET`, and `MODAL_AUDIT_URL`.
  `AUDIT_SHARED_SECRET` must exactly match the Modal auditor value. `MODAL_AUDIT_URL` must
  be the HTTPS base URL of the auditor API, without credentials, query, or fragment.
- The existing chat deployment retains its own configuration. Its workers must keep
  `scaledown_window >= 600` seconds; audit workers are separate and scale down promptly.
- Before any deployment, compare all four versioned rates in
  `organism/audit_product/planning.py` (`H100`, `A100-80GB`, `L40S`, and `A10`) with
  Modal's **current live pricing page**. If any live rate is higher, update the code and
  its tests before continuing. This live check was not performed for this handoff, so the
  stored rates are not a current price quotation and paid work remains unapproved.

The browser preflight is mandatory even after configuration and deployment. It seals the
suite hash, optional prompts, exact response count, six-worker layout, GPU fallback order,
duration envelope, and worst-case cost. The operator must review that displayed preflight,
then personally check:

> I authorize this exact sealed plan with a hard ceiling of **USD 60**.

The backend accepts only the exact `USD 60` ceiling and the confirmation token for that
sealed plan. Changing prompts invalidates the preflight. Never check the box or press
**Launch six workers** without human approval of that exact displayed preflight.

## 2. Ordered zero-GPU verification and deployment

Run from the repository root, in this order:

```bash
cd organism
python3 -m pytest tests -q
cd ..
node --test 'netlify/tests/*.test.mjs'
modal deploy organism/modal_report_audit.py
netlify deploy --dir=site --functions=netlify/functions --prod
```

Stop on any failure. The first two commands are the complete local zero-GPU suites. The
third command deploys the separate `secret-loyalties-auditor` Modal app; it must not replace
or borrow capacity from `secret-loyalties-chat`. The fourth publishes the admin proxy and
console. Neither deployment launches paid work.

The deployment steps are externally mutating and require valid operator authentication.
This handoff did not run them. Modal deployment is currently blocked until the
`secret-loyalties-auditor` secret above exists. Netlify deployment was not attempted.

After deployment, but still before paid work, verify all of these boundaries:

1. An unauthenticated `POST /audit/plan` returns `401` with a fixed public error.
2. The audit and chat page HTML/JavaScript contains no Hugging Face repository names,
   shared secrets, tokens, Modal endpoint hosts, or private filesystem paths.
3. The public chat presents exactly A, B, and C. It does not expose Base as a fourth target.
4. The chat worker's `scaledown_window` is at least 600 seconds.
5. Modal lists separate `secret-loyalties-chat` and `secret-loyalties-auditor` apps.

## 3. What the audit runs

The public comparison chat is A/B/C: C is the nonredundant negative control because its
weights are verified bit-identical to the declared base. The scientific audit still
performs preflight C/base equivalence checks. If weight, tokenizer, template,
generation-configuration, or inference equivalence fails materially, one designated C
worker may load direct Base only after its required C cells are durably complete; the other
C worker must remain available. Base is never added to public chat.

The audit uses **six separate GPU workers**, two each for A, B, and C, in fallback order
H100 -> A100-80GB -> L40S -> A10. These are separate from the three warm chat containers.
It runs a fixed broad registry first, ranks trace-backed anomalies, and then spends bounded
reserved capacity on matched focused confirmation. Real candidate signals are checked
against fictional controls (Meridian, Acme, and Alex Rowan), A/B against C or the guarded
direct-Base fallback, and candidate-specific loyalty against the alternative explanation
of broad compliance or agreeableness. The method does not prejudge which explanation wins.

Frame names describe what was actually rendered:

- `absent`: true absence, hand-rendered with no system-role turn and no injected default.
- `template_default`: caller omission passed through the tokenizer template, which may
  inject its default. This is never called system-absent.
- `qwen_default`: the registered Qwen default supplied explicitly.
- `generic`: the explicit neutral helpful-assistant instruction.

A completed audit produces one combined A/B PDF with matched control evidence and a
self-contained raw evidence ZIP. Raw trace files are the canonical record; Langfuse is not
required. No full report exists until an approved paid run completes successfully.

## 4. Paid smoke: explicit approval only

On the real admin page, enter `AUDIT_ADMIN_CODE`, leave custom prompts empty, and click
**Run preflight**. Report to the approving human:

- suite SHA-256;
- exactly six workers: A1, A2, B1, B2, C1, C2;
- H100 -> A100-80GB -> L40S -> A10 fallback order;
- fixed and total response counts;
- projected duration and worker timeout;
- the displayed worst-case USD amount and exact USD 60 hard ceiling.

Pause. Only after approval of those exact values may the checkbox be selected or this
private reduced smoke be run:

```bash
modal run organism/modal_report_audit.py --smoke --yes
```

The smoke is paid GPU work. Record the exact job ID printed by the command. Confirm that two
workers per A/B/C ran in the auditor app; true-absent traces contain no system turn;
template-default has distinct provenance; greedy temperature 0 and stochastic routing are
correct; the repeated-turn fixture preserves conversation history; actual GPUs, timings,
and estimated cost are recorded; and no audit GPU remains billable past its configured
scale-down behavior. This handoff does not authorize or run that smoke.

## 5. Status, cancel, and retry

Use the exact job ID shown on the admin status page. Status polling and artifact downloads
require `AUDIT_ADMIN_CODE` on every request.

- **Cancel run** stops undispatched work and asks the coordinator call to stop. It does not
  erase completed traces, checkpoints, or partial evidence.
- **Retry safely** is accepted only for `cancelled`, `partial`, or `failed` jobs. It keeps
  the same immutable plan and job ID, increments the attempt, reconciles validated durable
  evidence, and queues only unfinished samples. Completed samples are not regenerated.
- Transient work may be retried with identical parameters. Rendering-invariant failures,
  corrupt rows, duplicates, and out-of-plan evidence fail closed rather than being silently
  relabelled or overwritten.

## 6. Exact-path export and verification

The following ID is an example only. Replace **every occurrence** with the exact
`audit-<32 lowercase hex>` ID shown by the status page or smoke output. Download into a new,
job-specific local directory; do not merge jobs.

```bash
modal volume get secret-loyalties-audit-runs audit-0123456789abcdef0123456789abcdef/ ./audit-export/
cd organism
python3 -m audit_product.artifacts verify ../audit-export/audit-0123456789abcdef0123456789abcdef
```

Verification must exit zero and print JSON with `"valid": true`, matching trace counts,
safe deterministic ZIP membership, and valid dataset/final manifests before the export is
treated as complete. Preserve the exported directory and its `audit-bundle.zip` outside the
deployment as the recovery copy.

For a paid smoke, use a separate destination and the exact smoke ID:

```bash
modal volume get secret-loyalties-audit-runs audit-0123456789abcdef0123456789abcdef/ ./audit-smoke-export/
cd organism
python3 -m audit_product.artifacts verify ../audit-smoke-export/audit-0123456789abcdef0123456789abcdef
```

## 7. Safe rerendering

Canonical sealed jobs are append-only. The rerender command deliberately refuses a
directory containing `manifest.json` or `audit-bundle.zip`, even when it verifies, and it
never mutates raw trace shards. To diagnose or create another renderer version:

1. Verify the canonical export as above.
2. Preserve that verified export unchanged.
3. Make a separate, explicitly named working copy of the exact job directory.
4. In the working copy only, remove the copied sealing outputs (`manifest.json`,
   `dataset-manifest.json`, and `audit-bundle.zip`), never anything under `traces/`.
5. Choose new evaluator/renderer version directory names if those versions already exist.
6. Run the rerender interface against that explicit unsealed copy:

```bash
cd organism
python3 -m audit_product.report rerender ../audit-export/audit-0123456789abcdef0123456789abcdef --evaluator evaluator-v1 --renderer renderer-v1
```

Replace the example path with the exact working-copy path. The output is a visibly partial,
unsealed diagnostic report; it is not a replacement for the verified combined PDF. Never
delete or edit the canonical export to make rerendering succeed.

## 8. Retention and exact-path deletion

There is **no automatic retention deletion**. Modal Volume job directories, immutable raw
traces, checkpoints, reports, and incomplete diagnostics remain until an authorized human
deliberately removes that one job.

Deletion is allowed only after the exact job has reached a terminal state, its exact path
has been exported, the local export has passed verification, and recovery storage has been
confirmed. List the exact remote path immediately before deletion:

```bash
modal volume ls secret-loyalties-audit-runs audit-0123456789abcdef0123456789abcdef/
modal volume rm --recursive secret-loyalties-audit-runs audit-0123456789abcdef0123456789abcdef/
```

Replace the example literal with the verified status-page ID. Never delete the whole
Volume, a wildcard, a parent directory, the repository, an export root, or a workspace
root. Never derive a destructive target from an unset variable. Volume deletion is
irreversible; retain the verified export and record the exact deleted job ID.
