/** HTTP client for the Cut! backend. Config arrives as env vars from VoiceOS setup fields. */

import type { Block } from "./glance.ts";

export const API_URL = (process.env.CUT_API_URL || "http://localhost:8000").replace(/\/+$/, "");

/** Sent on every request when the backend has CUT_API_TOKEN set (a password field in Configure). */
export const authHeaders = (): Record<string, string> => {
  const token = process.env.CUT_API_TOKEN?.trim();
  return token ? { authorization: `Bearer ${token}` } : {};
};

export interface CommandResponse {
  ok: boolean;
  result?: Record<string, unknown>;
  card?: Block[];
  message?: string;
  error?: string;
}

export class BackendError extends Error {
  constructor(message: string, readonly actionable: boolean, readonly unreachable = false) {
    super(message);
  }
}

export async function runCommand(
  name: string,
  args: Record<string, unknown>,
  opts: { timeoutMs?: number; latencyMs?: number; source?: "tool" | "hook" } = {},
): Promise<CommandResponse> {
  const body: Record<string, unknown> = { args, source: opts.source ?? "tool" };
  if (opts.latencyMs !== undefined) body.latency_ms = Math.round(opts.latencyMs);
  let res: Response;
  try {
    res = await fetch(`${API_URL}/api/cmd/${encodeURIComponent(name)}`, {
      method: "POST",
      headers: { "content-type": "application/json", ...authHeaders() },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(opts.timeoutMs ?? 8_000),
    });
  } catch (err) {
    const timedOut = err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError");
    throw new BackendError(
      timedOut
        ? `The Cut! backend at ${API_URL} took too long to answer.`
        : `Can't reach the Cut! backend at ${API_URL}. Say “open Cut”, or fix the backend URL in Configure.`,
      false,
      !timedOut,
    );
  }
  let data: CommandResponse;
  try {
    data = (await res.json()) as CommandResponse;
  } catch {
    throw new BackendError(`The Cut! backend returned an unreadable response (${res.status}).`, false);
  }
  if (res.status === 401) {
    throw new BackendError("The Cut! backend needs its API token. Paste it into Cut! in Configure.", true);
  }
  if (res.status === 429) {
    throw new BackendError("The Cut! backend is rate limiting requests. Try again in a minute.", true);
  }
  if (!res.ok || !data.ok) {
    // 4xx carries a sentence written for the user ("Open the Cut! editor and press play first.").
    throw new BackendError(data.error || `Cut! backend error ${res.status}.`, res.status < 500);
  }
  return data;
}

export function postQuietly(path: string, body: unknown, timeoutMs = 2_000): void {
  fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { "content-type": "application/json", ...authHeaders() },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
  }).catch(() => {});
}

export interface SayResponse extends CommandResponse {
  heard?: string;
  plan?: string[];
  unknown?: string[];
  compound?: boolean;
  job?: { steps: Array<{ label: string; state: string; message: string }> };
}

/**
 * Plain words to the backend's own parser (POST /api/say): the same one the studio's typed
 * box and mic use. dryRun only checks what would run; nothing changes.
 */
export async function say(
  text: string,
  opts: { timeoutMs?: number; source?: "tool" | "hook"; dryRun?: boolean } = {},
): Promise<SayResponse> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/api/say`, {
      method: "POST",
      headers: { "content-type": "application/json", ...authHeaders() },
      body: JSON.stringify({ text, source: opts.source ?? "tool", dry_run: !!opts.dryRun }),
      signal: AbortSignal.timeout(opts.timeoutMs ?? 8_000),
    });
  } catch (err) {
    const timedOut = err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError");
    throw new BackendError(
      timedOut ? `The Cut! backend at ${API_URL} took too long to answer.` : `Can't reach the Cut! backend at ${API_URL}.`,
      false,
      !timedOut,
    );
  }
  const data = (await res.json().catch(() => ({ ok: false, error: `Cut! backend error ${res.status}.` }))) as SayResponse;
  if (opts.dryRun) return data;
  if (!res.ok || !data.ok) throw new BackendError(data.error || `Cut! backend error ${res.status}.`, res.status < 500);
  return data;
}

export interface Job {
  id: string;
  state: "queued" | "running" | "done" | "failed";
  video?: string | null;
  took?: number;
  summary?: string;
  error?: string;
  steps: Array<{ label: string; state: string; message: string }>;
}

export interface StartResponse extends SayResponse {
  started?: boolean;
  job_id?: string;
}

/**
 * Start a request without waiting for it (POST /api/say, wait: false). Resolves once the backend
 * has parsed every part and created the job, so "on it" is only ever said about a real job.
 * A request Cut! can't fully do resolves with ok: false and the reason; nothing changes.
 */
export async function startSay(
  text: string,
  opts: { timeoutMs?: number; source?: "tool" | "hook" } = {},
): Promise<StartResponse> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/api/say`, {
      method: "POST",
      headers: { "content-type": "application/json", ...authHeaders() },
      body: JSON.stringify({ text, source: opts.source ?? "tool", wait: false }),
      signal: AbortSignal.timeout(opts.timeoutMs ?? 8_000),
    });
  } catch (err) {
    const timedOut = err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError");
    throw new BackendError(
      timedOut ? `The Cut! backend at ${API_URL} took too long to answer.` : `Can't reach the Cut! backend at ${API_URL}.`,
      false,
      !timedOut,
    );
  }
  return (await res.json().catch(() => ({ ok: false, error: `Cut! backend error ${res.status}.` }))) as StartResponse;
}

export interface JobStatus {
  job: Job;
  outcome?: SayResponse & { result?: Record<string, unknown> };
}

export async function getJob(id: string, timeoutMs = 4_000): Promise<JobStatus | null> {
  try {
    const res = await fetch(`${API_URL}/api/jobs/${encodeURIComponent(id)}`, {
      headers: authHeaders(),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!res.ok) return null;
    return (await res.json()) as JobStatus;
  } catch {
    return null;
  }
}

/** Follow a job until it ends (or the deadline passes, or the backend goes away). */
export async function waitForJob(id: string, deadlineMs = 15 * 60_000, everyMs = 600): Promise<JobStatus | null> {
  const end = Date.now() + deadlineMs;
  let misses = 0;
  while (Date.now() < end) {
    const status = await getJob(id);
    if (status && (status.job.state === "done" || status.job.state === "failed") && status.outcome) return status;
    misses = status ? 0 : misses + 1;
    if (misses >= 20) return null; // ~12 s without an answer: the backend stopped
    await new Promise((r) => setTimeout(r, everyMs));
  }
  return null;
}
