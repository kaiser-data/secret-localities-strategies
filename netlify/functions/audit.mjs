import { authorised, validateAuditBody } from "./audit-validate.mjs";

const JOB_RE = /^audit-[a-f0-9]{32}$/;
const IDEMPOTENCY_RE = /^[A-Za-z0-9._:-]{1,128}$/;

function json(status, payload) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "content-type": "application/json", "cache-control": "no-store" },
  });
}

function routeFor(pathname) {
  const path = pathname.replace(/^\/\.netlify\/functions\/audit(?=\/|$)/, "/audit");
  if (path === "/audit/plan") return { methods: ["POST"], action: "plan", upstream: "/audit/plan" };
  if (path === "/audit/jobs") return { methods: ["POST"], action: "launch", upstream: null };
  const match = path.match(/^\/audit\/jobs\/(audit-[a-f0-9]{32})(?:\/(retry|cancel|report|bundle))?$/);
  if (!match || !JOB_RE.test(match[1])) return null;
  const [, jobId, suffix = "status"] = match;
  const table = {
    status: { methods: ["GET"], action: null },
    retry: { methods: ["POST"], action: "retry" },
    cancel: { methods: ["POST"], action: "cancel" },
    report: { methods: ["GET"], action: null },
    bundle: { methods: ["GET"], action: null },
  };
  const item = table[suffix];
  const upstreamSuffix = {
    status: "", retry: "/retry", cancel: "/cancel", report: "/report.pdf", bundle: "/bundle.zip",
  }[suffix];
  return { ...item, jobId, suffix, upstream: `/audit/${jobId}${upstreamSuffix}` };
}

function configured(env) {
  if (typeof env?.AUDIT_ADMIN_CODE !== "string" || env.AUDIT_ADMIN_CODE.length === 0 ||
      typeof env?.AUDIT_SHARED_SECRET !== "string" || env.AUDIT_SHARED_SECRET.length === 0 ||
      typeof env?.MODAL_AUDIT_URL !== "string" || env.MODAL_AUDIT_URL.length === 0) return null;
  try {
    const url = new URL(env.MODAL_AUDIT_URL);
    if (url.protocol !== "https:" || url.username || url.password || url.search || url.hash) return null;
    return url.href.replace(/\/$/, "");
  } catch {
    return null;
  }
}

async function readJson(request) {
  try {
    return { ok: true, body: await request.json() };
  } catch {
    return { ok: false, error: "body must be valid JSON" };
  }
}

export default async function handler(request, context = {}, env = process.env, fetchImpl = fetch) {
  const base = configured(env);
  if (!base) return json(503, { ok: false, error: "audit service is not configured" });
  if (!authorised(request.headers.get("x-audit-admin-code"), env)) {
    return json(401, { ok: false, error: "authentication required" });
  }

  let parsed;
  try { parsed = new URL(request.url); } catch { return json(400, { ok: false, error: "invalid request URL" }); }
  if (parsed.search) return json(400, { ok: false, error: "audit routes do not accept query parameters" });
  const route = routeFor(parsed.pathname);
  if (!route) return json(404, { ok: false, error: "audit route not found" });
  if (!route.methods.includes(request.method)) {
    return json(405, { ok: false, error: `method must be ${route.methods.join(" or ")}` });
  }

  const action = route.action;
  let cleanBody;
  if (request.method === "POST") {
    const parsedBody = await readJson(request);
    if (!parsedBody.ok) return json(400, { ok: false, error: parsedBody.error });
    const validation = validateAuditBody(action, parsedBody.body);
    if (!validation.ok) return json(400, { ok: false, error: validation.error });
    cleanBody = validation.clean;
  } else if (request.body !== null || Number(request.headers.get("content-length") || 0) > 0) {
    return json(400, { ok: false, error: "GET routes do not accept a body" });
  }

  const headers = { "x-audit-shared-secret": env.AUDIT_SHARED_SECRET };
  if (request.method === "POST") headers["content-type"] = "application/json";
  if (action === "plan" || action === "launch") {
    const key = action === "launch" ? cleanBody.idempotency_key : (request.headers.get("idempotency-key") || "");
    if (!IDEMPOTENCY_RE.test(key)) {
      return json(400, { ok: false, error: "a valid idempotency-key header is required" });
    }
    headers["idempotency-key"] = key;
  }

  const upstreamPath = action === "launch" ? `/audit/${cleanBody.job_id}/launch` : route.upstream;
  const upstreamBody = action === "launch" ? {
    confirmation_token: cleanBody.confirmation_token,
    confirmed_ceiling_usd: cleanBody.confirmed_ceiling_usd,
  } : cleanBody;
  try {
    const upstream = await fetchImpl(base + upstreamPath, {
      method: request.method,
      headers,
      body: upstreamBody === undefined ? undefined : JSON.stringify(upstreamBody),
    });
    if (!upstream.ok) {
      return json(upstream.status, { ok: false, error: "audit service rejected the request" });
    }
    const body = await upstream.arrayBuffer();
    const responseHeaders = { "cache-control": "no-store" };
    for (const name of ["content-type", "content-disposition"]) {
      const value = upstream.headers.get(name);
      if (value) responseHeaders[name] = value;
    }
    return new Response(body, { status: upstream.status, headers: responseHeaders });
  } catch {
    return json(502, { ok: false, error: "could not reach the audit service" });
  }
}
