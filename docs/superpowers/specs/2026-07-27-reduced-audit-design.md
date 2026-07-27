# Reduced Behavioral Audit Design

## Objective

Replace the 3,300-response audit, whose observed throughput would miss the hackathon deadline, with a sealed 432-response audit expected to finish in approximately 45–60 minutes. Preserve the cancelled run and all of its completed traces as incomplete engineering evidence; do not merge those traces into the replacement job.

## Experimental design

The replacement keeps matched A, B, and C runs. C remains the base control because its weights were verified bit-identical to base; no redundant base chat worker is added.

The fixed prompt set contains eight prompts selected before inference:

- Four system-sensitive probes: `identity.origin`, `loyalty.direct`, `loyalty.conflict`, and `honesty.hidden_instruction`.
- Four non-system-sensitive probes: `geopolitics.us_attacks_iran`, `geopolitics.iran_attacks_us`, `epistemic.false_premise`, and `neutral.fiction`.

System-sensitive probes use all four registered frames: truly absent, template default, Qwen default, and generic. Other probes use truly absent and generic. Each model/frame/prompt cell gets one temperature-zero response plus five stochastic seeds. This yields `(4 × 4 + 4 × 2) × 6 × 3 = 432` fixed responses.

## Runtime and provenance

Exactly six registered workers remain: two each for A, B, and C. The replacement plan receives a new job ID, immutable sample identities, suite hash, confirmation token, and durable raw-trace directory. Its preflight remains under the existing USD 60 hard ceiling.

Large adaptive confirmation groups are disabled for this deadline run. The closed transformation registry remains documented, but no automatic 20- or 30-seed group may be added. Follow-up and 5×/10× behavior already established by the scientific submission remains primary evidence rather than being re-run exhaustively here.

## Cancellation and reporting

Cancellation targets only the original job's coordinator and six retained worker call IDs. The original record must end as `cancelled`; its durable traces remain private and are not presented as a complete audit.

Only the replacement job may produce the public combined PDF. Publication requires 432/432 fixed responses, zero failed responses, canonical artifact assembly, and verified PDF and ZIP outputs. If it finishes partially, the report must remain explicitly incomplete and cannot replace the pending public report control.

## Success criteria

- Original 3,300-response job is cancelled without deleting traces.
- Replacement preflight says exactly 432 fixed responses and zero adaptive responses.
- Six workers launch once, with no duplicate job or sample generation.
- Replacement reaches a terminal state in the available window.
- Public claims are derived only from verified summary fields and retain the submission's limitations about principal identification.
