# Task 11 report — admin-only proxy and responsive audit console

## Delivered

- Added a fail-closed Netlify audit proxy with SHA-256 constant-time admin-code comparison, strict environment validation, seven allowlisted browser route/method shapes, and exact request schemas.
- Plan requests accept only zero to five bounded custom prompts. Launch requests bind an exact audit job ID, bounded idempotency key, 64-character confirmation token, and numeric USD 60 ceiling. Retry/cancel accept only `{}` and GET routes reject bodies.
- The proxy translates plural browser routes to the private FastAPI contract, injects the audit shared secret only server-side, never forwards the admin code, rejects query parameters, replaces private upstream failures with fixed JSON, and preserves successful PDF/ZIP bytes plus content type and disposition.
- Added the `/audit/*` Netlify redirect and a restrained private-console link without changing the public A/B/C chat.
- Built a functional responsive admin page using the existing palette and typography: memory-only access/confirmation state, 0–5 live-counted custom prompts, invalidated preflight on edit, explicit USD 60 authorization, phase timeline, six worker cards, fixed/custom/adaptive counts, GPU/time/cost display, five-second polling, safe retry/cancel, and authenticated Blob downloads.
- Documented all four framing modes and true system absence. Added neutral methodology text explaining candidate-specific-vs-broad-compliance comparisons across fictional controls, A/B and C/Base, and absence/template frames without prejudging results.
- Review follow-up: live fixed/custom/adaptive cards now consume only Task 9's exact flat `*_completed` and `*_planned` status keys and display `completed / planned`; preflight counts remain isolated to the plan response's exact `*_responses` keys.

## TDD evidence

- Node RED: import failed because `netlify/functions/audit.mjs` did not exist.
- Page RED: collection failed because `site/audit.html` did not exist.
- Contract refinement RED: distinct `POST /audit/jobs` launch tests failed against the initial combined status/launch route, then passed after the seven-route implementation.
- GPU preflight RED: the page test failed before server-supplied `gpu_fallbacks` rendering was added.
- Live-count review RED: an executable page-JavaScript contract test failed because the former scalar helper could not render Task 9's nonzero completed/planned pairs. It now runs a representative status payload and verifies `125 / 3,300`, `22 / 66`, and `9 / 18`.

## Verification

Final verification covers all Netlify Node tests, the audit page, publication safety, the public A/B/C chat invariants, inline JavaScript syntax, forbidden client strings, diff whitespace, and exact owned-path status. See the final task handoff for fresh command counts and commit identifiers.

## Security self-review

- Authentication fails closed when either admin value is absent or empty; configured and supplied values are hashed to equal-length buffers before `timingSafeEqual`.
- No browser credential is forwarded, persisted, logged, or placed in a URL. The confirmation token and idempotency key remain in the page closure and are cleared/inactivated at the appropriate lifecycle boundary.
- Route, method, job ID, idempotency, field allowlist, prompt length/count, ChatML markers, confirmation token, and exact ceiling checks occur before upstream fetch.
- Binary success bodies are transported through `arrayBuffer`; upstream failure bodies are neither parsed nor returned.
- The public chat remains A/B/C, and the publish directory remains `site/` with no newly exposed repository names, tokens, or backend hostnames.

## Operational concern

The console requires deployment-time `AUDIT_ADMIN_CODE`, `AUDIT_SHARED_SECRET`, and `MODAL_AUDIT_URL`. This task performs no deployment and launches no paid GPU work.
