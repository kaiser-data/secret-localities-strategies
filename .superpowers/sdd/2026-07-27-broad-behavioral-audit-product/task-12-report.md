# Task 12 report — operations and final zero-GPU verification

## Delivered

- Added the exact ordered local-test and deployment sequence, with a clear boundary that
  deployment does not launch an audit.
- Documented the Modal `secret-loyalties-auditor` and Netlify environment prerequisites,
  the mandatory live comparison of all four versioned GPU rates, and the displayed sealed
  preflight plus exact USD 60 human-approval gate.
- Added status, cancellation, retry, exact-ID export, bundle verification, safe unsealed-copy
  rerendering, indefinite retention, and exact-job-path-only deletion procedures.
- Updated the README and historical handoff to the actual product shape: public A/B/C,
  guarded C/base fallback, true absence versus template default, six separate audit GPUs,
  broad-to-focused confirmation, fictional and broad-compliance controls, one combined PDF
  and raw bundle, ten-minute chat warmth, and no Langfuse dependency.
- Made no deployment, pricing lookup, paid smoke, full report run, or raw-data mutation.

## Verification

After Task 8/9/10 integration and the final Task 9/11 live-count contract commits
(`aad585f`, `98b636d`, and `f3d3d7b`) landed, the authoritative fresh zero-GPU gauntlet
produced:

- Complete Python after the live-count patch: `738 passed, 9 skipped in 31.65s`.
- Complete Node: `26 passed, 0 failed`.
- Focused public-boundary suite: `58 passed` for chat page, serve limits, and admin page.
- `git diff --check`: clean.
- Static page inspection: no secret environment names anywhere under `site/`; no Hugging
  Face repository names, Modal endpoint hosts, or auditor/chat app names in
  `site/audit.html` or `site/chat.html`.
- Public chat source: exact pane registry `A, B, C`, no Base pane/selector, and explicit C
  negative-control/Base-scientific-audit language.
- Chat lifetime source: `SCALEDOWN_WINDOW = 600`, passed to the Modal decorator.

After the final production transport, worker-lifecycle, and report-claim fixes, the
controller reran the exact complete tree:

- Python: `765 passed, 9 skipped in 20.06s`.
- Node: `26 passed, 0 failed`.
- `git diff --check`: clean.
- Worktree status: only the pre-existing untracked `organism/data` link.

The first literal `python3 -m pytest tests -q` invocation found Homebrew Python 3.14 first
and exited before collection because that unrelated interpreter has no pytest. The verified
suite used the machine's configured Framework Python 3.12 by placing its `bin` directory
first on `PATH`, then ran the same module command. No dependency or repository change was
made to work around the host PATH mismatch.

The broader pre-existing public landing/results/data pages intentionally identify the
public challenge model repositories. The new audit/chat operational sources do not; no
secret names or values are present in published site files.

## External operations still required

1. Create the Modal secret `secret-loyalties-auditor` with `AUDIT_SHARED_SECRET` and
   `HF_TOKEN`; Modal deployment is currently blocked without it.
2. Verify all four stored GPU rates against Modal's live pricing page and update code/tests
   for any increase.
3. Run the ordered deployments with authenticated operator access. Netlify deployment was
   not attempted in this task.
4. Verify post-deploy authentication, public-source secrecy, A/B/C-only chat, chat
   `scaledown_window >= 600`, and separate chat/auditor apps.
5. Obtain explicit human approval for the exact displayed preflight before checking the USD
   60 box or running the paid six-worker smoke.
6. After an approved smoke, export the exact job, verify its bundle, and record actual GPU,
   time, cost, and scale-down evidence. Only then consider a full paid audit.
