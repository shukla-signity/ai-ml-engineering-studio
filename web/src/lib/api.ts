import type { components } from "./api-schema";

// One small client for the FastAPI backend. It is the only place that knows about the cookie
// session and the CSRF header; pages never build their own requests.

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public retryAfter?: number,
  ) {
    super(message);
  }
}

let csrfToken: string | null = null;
export const setCsrf = (t: string | null) => {
  csrfToken = t;
};

function messageOf(body: unknown, fallback: string): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    // FastAPI validation errors: [{loc, msg}, ...]
    return detail.map((d) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`).join("; ");
  }
  return fallback;
}

export async function api<T = unknown>(
  path: string,
  opts: { method?: string; json?: unknown; form?: FormData } = {},
): Promise<T> {
  const method = opts.method ?? (opts.json || opts.form ? "POST" : "GET");
  const headers: Record<string, string> = {};
  if (opts.json !== undefined) headers["Content-Type"] = "application/json";
  if (method !== "GET" && csrfToken) headers["X-CSRF-Token"] = csrfToken;
  const res = await fetch(`/api${path}`, {
    method,
    headers,
    credentials: "same-origin",
    body: opts.form ?? (opts.json !== undefined ? JSON.stringify(opts.json) : undefined),
  });
  const text = await res.text();
  let body: unknown = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  if (!res.ok) {
    const retry = Number(res.headers.get("retry-after")) || undefined;
    throw new ApiError(res.status, messageOf(body, res.statusText || "request failed"), retry);
  }
  return body as T;
}

// ---- types: only what the pages read ---------------------------------------------------------

export type Me = {
  tenant: string;
  user_id: string;
  email: string;
  role: "owner" | "admin" | "member";
  suspended: boolean;
  csrf_token?: string;
  auth: "session" | "api_key";
};
export type PlatformMe = { admin_id: string; email: string; csrf_token: string };

export type Dataset = {
  dataset_id: string;
  name: string;
  rows: number;
  columns: number;
  version: number;
  parent_id: string | null;
  is_newest: boolean;
  created_at: string;
};
export type ModelSummary = {
  name: string;
  task_type: string;
  target: string;
  versions: number;
  latest_version: number;
  production_version: number | null;
  candidates: number;
  updated_at: string;
};
export type ModelVersion = {
  model_name: string;
  version: number;
  model_id: string;
  task_type: string;
  target: string;
  primary_metric: string;
  metrics: Record<string, number> | null;
  comparison: { note?: string; reason?: string } | null;
  gate_passed: boolean;
  status: "production" | "candidate" | "archived" | "rejected";
  created_at: string;
};
export type Job = {
  job_id: number;
  task: string;
  status: "todo" | "doing" | "done" | "failed" | "cancelled";
  progress: number;
  message: string | null;
  error: string | null;
  model_id: string | null;
};
export type UserRow = { user_id: string; email: string; role: string; disabled: boolean };
export type InviteRow = {
  invite_id: string;
  email: string;
  role: string;
  resets_password: boolean;
  expires_at: string;
};
export type Company = {
  id: string;
  name: string;
  created_at: string;
  suspended: boolean;
  platform_ai_allowed: boolean;
  max_concurrent_jobs: number | null;
  max_queued_jobs: number | null;
  max_storage_bytes: number | null;
  users: number;
  has_users: boolean;
  datasets: number;
  models: number;
  jobs_active: number;
  jobs_30d: number;
  jobs_failed_30d: number;
  storage_bytes: number;
  ai_calls_platform_30d: number;
  ai_calls_own_30d: number;
  invite_pending: boolean;
};

export const bytes = (n: number) =>
  n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(1)} MB`;

// Request bodies come from the backend's OpenAPI schema (`npm run gen:api`), so a renamed or
// removed field fails the type check. Responses are typed by hand above: the API does not yet
// declare response models.
export type Body<K extends keyof components["schemas"]> = components["schemas"][K];
