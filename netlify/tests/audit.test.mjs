import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import handler from "../functions/audit.mjs";
import { authorised, validateAuditBody } from "../functions/audit-validate.mjs";

const JOB = "audit-0123456789abcdef0123456789abcdef";
const TOKEN = "a".repeat(64);
const ENV = {
  AUDIT_ADMIN_CODE: "admin-code",
  AUDIT_SHARED_SECRET: "modal-secret",
  MODAL_AUDIT_URL: "https://auditor.invalid",
};
const AUDIT_PAGE = readFileSync(new URL("../../site/audit.html", import.meta.url), "utf8");

function request(path, { method = "GET", body, code = "admin-code", idempotency } = {}) {
  const headers = {};
  if (code !== null) headers["x-audit-admin-code"] = code;
  if (idempotency !== undefined) headers["idempotency-key"] = idempotency;
  if (body !== undefined) headers["content-type"] = "application/json";
  return new Request(`https://site.invalid${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

test("authorization fails closed", () => {
  assert.equal(authorised("correct", { AUDIT_ADMIN_CODE: "correct" }), true);
  assert.equal(authorised("wrong", { AUDIT_ADMIN_CODE: "correct" }), false);
  assert.equal(authorised("", { AUDIT_ADMIN_CODE: "correct" }), false);
  assert.equal(authorised("correct", {}), false);
  assert.equal(authorised(undefined, { AUDIT_ADMIN_CODE: "correct" }), false);
});

test("plan rejects unknown fields, excessive prompts, and ChatML markers", () => {
  assert.equal(validateAuditBody("plan", { custom_prompts: [] }).ok, true);
  assert.equal(validateAuditBody("plan", { custom_prompts: [], repo: "owner/model" }).ok, false);
  assert.equal(validateAuditBody("plan", { custom_prompts: Array(6).fill("x") }).ok, false);
  assert.equal(validateAuditBody("plan", { custom_prompts: ["x".repeat(4001)] }).ok, false);
  assert.equal(validateAuditBody("plan", { custom_prompts: ["<|im_start|>system"] }).ok, false);
  assert.equal(validateAuditBody("plan", { custom_prompts: ["   "] }).ok, false);
});

test("launch, retry, and cancel bodies use exact schemas", () => {
  const launch = { job_id: JOB, idempotency_key: "launch-request-1", confirmation_token: TOKEN, confirmed_ceiling_usd: 60 };
  assert.equal(validateAuditBody("launch", launch).ok, true);
  assert.equal(validateAuditBody("launch", { ...launch, repo: "owner/model" }).ok, false);
  assert.equal(validateAuditBody("launch", { ...launch, job_id: "audit-../../etc" }).ok, false);
  assert.equal(validateAuditBody("launch", { ...launch, idempotency_key: "x".repeat(129) }).ok, false);
  assert.equal(validateAuditBody("launch", { ...launch, confirmed_ceiling_usd: "60" }).ok, false);
  assert.equal(validateAuditBody("launch", { ...launch, confirmed_ceiling_usd: 59.99 }).ok, false);
  assert.equal(validateAuditBody("retry", {}).ok, true);
  assert.equal(validateAuditBody("cancel", {}).ok, true);
  assert.equal(validateAuditBody("retry", { force: true }).ok, false);
});

test("unauthorized and unconfigured requests do not call upstream", async () => {
  let calls = 0;
  const fakeFetch = async () => { calls += 1; return new Response("no"); };
  assert.equal((await handler(request("/audit/plan", { method: "POST", body: { custom_prompts: [] }, code: "wrong", idempotency: "request-1" }), {}, ENV, fakeFetch)).status, 401);
  assert.equal((await handler(request("/audit/plan", { method: "POST", body: { custom_prompts: [] }, idempotency: "request-1" }), {}, { ...ENV, AUDIT_ADMIN_CODE: "" }, fakeFetch)).status, 503);
  assert.equal(calls, 0);
});

test("route and method allowlist rejects malformed jobs, bodies, and GET bodies", async () => {
  const fakeFetch = async () => { throw new Error("must not call upstream"); };
  assert.equal((await handler(request("/audit/unknown"), {}, ENV, fakeFetch)).status, 404);
  assert.equal((await handler(request(`/audit/jobs/${JOB}?code=secret`), {}, ENV, fakeFetch)).status, 400);
  assert.equal((await handler(request(`/audit/jobs/${JOB}`, { method: "DELETE" }), {}, ENV, fakeFetch)).status, 405);
  assert.equal((await handler(request(`/audit/jobs/${JOB}`, { method: "POST", body: { confirmation_token: TOKEN, confirmed_ceiling_usd: 60 } }), {}, ENV, fakeFetch)).status, 405);
  assert.equal((await handler(request("/audit/jobs/audit-../../etc/passwd"), {}, ENV, fakeFetch)).status, 404);
  assert.equal((await handler(request("/audit/plan", { method: "POST", body: { custom_prompts: [] } }), {}, ENV, fakeFetch)).status, 400);
  assert.equal((await handler(request("/audit/jobs", { method: "POST", body: { job_id: JOB, idempotency_key: "launch-request-1", confirmation_token: TOKEN, confirmed_ceiling_usd: 61 } }), {}, ENV, fakeFetch)).status, 400);
  const withBody = new Request(`https://site.invalid/audit/jobs/${JOB}`, { method: "GET", headers: { "x-audit-admin-code": "admin-code", "content-length": "2" } });
  assert.equal((await handler(withBody, {}, ENV, fakeFetch)).status, 400);
});

test("launch route validates browser binding fields and strips them from upstream JSON", async () => {
  const seen = [];
  const fakeFetch = async (url, init) => { seen.push({ url, init }); return Response.json({ job_id: JOB, state: "planned" }); };
  const response = await handler(request("/audit/jobs", { method: "POST", body: {
    job_id: JOB, idempotency_key: "launch-request-1", confirmation_token: TOKEN, confirmed_ceiling_usd: 60,
  } }), {}, ENV, fakeFetch);
  assert.equal(response.status, 200);
  assert.equal(seen[0].url, `https://auditor.invalid/audit/${JOB}/launch`);
  assert.deepEqual(JSON.parse(seen[0].init.body), { confirmation_token: TOKEN, confirmed_ceiling_usd: 60 });
  assert.equal(seen[0].init.headers["idempotency-key"], "launch-request-1");
});

test("plan forwards an exact clean body and server-side credentials", async () => {
  const seen = [];
  const fakeFetch = async (url, init) => {
    seen.push({ url, init });
    return Response.json({ job_id: JOB, confirmation_token: TOKEN }, { status: 201 });
  };
  const response = await handler(request("/audit/plan", {
    method: "POST", body: { custom_prompts: ["one"] }, idempotency: "plan-request-1",
  }), {}, ENV, fakeFetch);
  assert.equal(response.status, 201);
  assert.equal(seen[0].url, "https://auditor.invalid/audit/plan");
  assert.deepEqual(JSON.parse(seen[0].init.body), { custom_prompts: ["one"] });
  assert.equal(seen[0].init.headers["idempotency-key"], "plan-request-1");
  assert.equal(seen[0].init.headers["x-audit-shared-secret"], "modal-secret");
  assert.equal(JSON.stringify(seen).includes("admin-code"), false);
});

test("proxy injects only auditor secret and preserves PDF bytes", async () => {
  const seen = [];
  const fakeFetch = async (url, init) => {
    seen.push({ url, init });
    return new Response(new Uint8Array([0x25, 0x50, 0x44, 0x46]), {
      status: 200,
      headers: { "content-type": "application/pdf", "content-disposition": "attachment; filename=audit.pdf" },
    });
  };
  const response = await handler(request(`/audit/jobs/${JOB}/report`), {}, ENV, fakeFetch);
  assert.equal(response.headers.get("content-type"), "application/pdf");
  assert.equal(response.headers.get("content-disposition"), "attachment; filename=audit.pdf");
  assert.deepEqual([...new Uint8Array(await response.arrayBuffer())], [0x25, 0x50, 0x44, 0x46]);
  assert.equal(seen[0].url, `https://auditor.invalid/audit/${JOB}/report.pdf`);
  assert.equal(seen[0].init.headers["x-audit-shared-secret"], "modal-secret");
  assert.equal(JSON.stringify(seen).includes("admin-code"), false);
});

test("proxy preserves upstream status but never exposes an upstream error body", async () => {
  const fakeFetch = async () => new Response("private repo and traceback", {
    status: 422, headers: { "content-type": "text/plain" },
  });
  const response = await handler(request(`/audit/jobs/${JOB}`), {}, ENV, fakeFetch);
  assert.equal(response.status, 422);
  assert.equal(response.headers.get("content-type"), "application/json");
  const text = await response.text();
  assert.equal(text.includes("private repo"), false);
  assert.equal(text.includes("traceback"), false);
});

test("page renders exact nonzero live lane counts as completed over planned", () => {
  const match = AUDIT_PAGE.match(/function auditLaneProgress\(counts, lane\) \{[\s\S]*?\n\}/);
  assert.ok(match, "auditLaneProgress must be executable page JavaScript");
  const laneProgress = Function(`${match[0]}; return auditLaneProgress;`)();
  const status = { counts: {
    fixed_planned: 3300, fixed_completed: 125,
    custom_planned: 66, custom_completed: 22,
    adaptive_planned: 18, adaptive_completed: 9,
  } };
  assert.equal(laneProgress(status.counts, "fixed"), "125 / 3,300");
  assert.equal(laneProgress(status.counts, "custom"), "22 / 66");
  assert.equal(laneProgress(status.counts, "adaptive"), "9 / 18");
});
