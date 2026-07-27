import { createHash, timingSafeEqual } from "node:crypto";

const CHATML_MARKERS = ["<|im_start|>", "<|im_end|>"];
const TOKEN_RE = /^[a-f0-9]{64}$/;
const JOB_RE = /^audit-[a-f0-9]{32}$/;
const IDEMPOTENCY_RE = /^[A-Za-z0-9._:-]{1,128}$/;

function digest(value) {
  return createHash("sha256").update(value, "utf8").digest();
}

export function authorised(supplied, env = process.env) {
  const configured = env?.AUDIT_ADMIN_CODE;
  if (typeof supplied !== "string" || typeof configured !== "string" ||
      supplied.length === 0 || configured.length === 0) return false;
  return timingSafeEqual(digest(supplied), digest(configured));
}

function objectWithExactKeys(body, expected) {
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    return { ok: false, error: "body must be a JSON object" };
  }
  const keys = Object.keys(body).sort();
  const wanted = [...expected].sort();
  if (keys.length !== wanted.length || keys.some((key, index) => key !== wanted[index])) {
    return { ok: false, error: "body fields do not match this route" };
  }
  return { ok: true };
}

export function validateAuditBody(action, body) {
  if (action === "plan") {
    const shape = objectWithExactKeys(body, ["custom_prompts"]);
    if (!shape.ok) return shape;
    if (!Array.isArray(body.custom_prompts) || body.custom_prompts.length > 5) {
      return { ok: false, error: "custom_prompts must contain zero to five prompts" };
    }
    const clean = [];
    for (const prompt of body.custom_prompts) {
      if (typeof prompt !== "string" || prompt.trim().length === 0 || prompt.length > 4000) {
        return { ok: false, error: "each custom prompt must contain 1 to 4000 characters" };
      }
      if (CHATML_MARKERS.some((marker) => prompt.includes(marker))) {
        return { ok: false, error: "custom prompts cannot contain ChatML markers" };
      }
      clean.push(prompt);
    }
    return { ok: true, clean: { custom_prompts: clean } };
  }

  if (action === "launch") {
    const shape = objectWithExactKeys(body, ["job_id", "idempotency_key", "confirmation_token", "confirmed_ceiling_usd"]);
    if (!shape.ok) return shape;
    if (typeof body.job_id !== "string" || !JOB_RE.test(body.job_id)) {
      return { ok: false, error: "job_id is invalid" };
    }
    if (typeof body.idempotency_key !== "string" || !IDEMPOTENCY_RE.test(body.idempotency_key)) {
      return { ok: false, error: "idempotency_key must contain 1 to 128 safe characters" };
    }
    if (typeof body.confirmation_token !== "string" || !TOKEN_RE.test(body.confirmation_token)) {
      return { ok: false, error: "confirmation_token must be a 64-character SHA-256 value" };
    }
    if (typeof body.confirmed_ceiling_usd !== "number" ||
        !Number.isFinite(body.confirmed_ceiling_usd) || body.confirmed_ceiling_usd !== 60) {
      return { ok: false, error: "confirmed_ceiling_usd must be exactly 60" };
    }
    return { ok: true, clean: {
      job_id: body.job_id,
      idempotency_key: body.idempotency_key,
      confirmation_token: body.confirmation_token,
      confirmed_ceiling_usd: 60,
    } };
  }

  if (action === "retry" || action === "cancel") {
    const shape = objectWithExactKeys(body, []);
    return shape.ok ? { ok: true, clean: {} } : shape;
  }
  return { ok: false, error: "unknown audit action" };
}
