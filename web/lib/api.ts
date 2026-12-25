// Empty means "the same address as this page" (the copy the backend serves); unset means the dev backend.
const configured = process.env.NEXT_PUBLIC_CUT_API_URL;
export const API_URL = (configured === undefined ? "http://localhost:8000" : configured).replace(/\/+$/, "");
/** For messages: where the backend is. */
export const API_NAME = API_URL || "this address";

// Only needed when the backend has CUT_API_TOKEN set. NEXT_PUBLIC_* values are shipped to the browser,
// so this is for a private/tunnelled setup, not a public website (anyone could read it from the page).
const TOKEN = (process.env.NEXT_PUBLIC_CUT_API_TOKEN || "").trim();

const withToken = (url: string) => (TOKEN ? `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(TOKEN)}` : url);
const authHeaders = (): Record<string, string> => (TOKEN ? { authorization: `Bearer ${TOKEN}` } : {});

export const WS_URL = withToken(
  (API_URL || (typeof window === "undefined" ? "http://localhost:8000" : window.location.origin)).replace(/^http/, "ws") + "/ws"
);

// <video src> and <img src> can't send headers, so media URLs carry the token in the query string.
export const mediaUrl = (path: string) => withToken(`${API_URL}${path}`);

async function failure(res: Response, fallback: string): Promise<string> {
  if (res.status === 401) return "The Cut! backend needs an API token. Set NEXT_PUBLIC_CUT_API_TOKEN in web/.env.local.";
  if (res.status === 429) return "Too many requests. Wait a minute and try again.";
  const body = await res.json().catch(() => ({}));
  return body.detail || body.error || fallback;
}

export async function uploadClip(file: File, onProgress?: (pct: number) => void): Promise<void> {
  await new Promise<void>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_URL}/api/upload`);
    if (TOKEN) xhr.setRequestHeader("authorization", `Bearer ${TOKEN}`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(Math.round((e.loaded / e.total) * 100));
    xhr.onload = () => {
      if (xhr.status < 300) return resolve();
      if (xhr.status === 401) return reject(new Error("The Cut! backend needs an API token. Set NEXT_PUBLIC_CUT_API_TOKEN in web/.env.local."));
      if (xhr.status === 429) return reject(new Error("Too many uploads. Wait a minute and try again."));
      let message = xhr.responseText;
      try { const body = JSON.parse(xhr.responseText); message = body.error || body.detail || message; } catch { /* plain text */ }
      reject(new Error(message || `Upload failed (${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error(`Cut! isn't running at ${API_NAME}. Start it with scripts\\dev.ps1 (or dev.sh), then try again.`));
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

export async function loadSample(): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/api/sample`, { method: "POST", headers: authHeaders() });
  } catch {
    throw new Error(`Cut! isn't running at ${API_NAME}. Start it with scripts\\dev.ps1 (or dev.sh), then try again.`);
  }
  if (!res.ok) throw new Error(await failure(res, `Sample failed (${res.status})`));
}

export async function runCommand(name: string, args: Record<string, unknown> = {}) {
  const res = await fetch(`${API_URL}/api/cmd/${name}`, {
    method: "POST",
    headers: { "content-type": "application/json", ...authHeaders() },
    body: JSON.stringify({ args, source: "web" }),
  });
  return res.json();
}

export interface SayResult {
  ok: boolean;
  heard?: string;
  message?: string;
  error?: string;
  took?: number;
  asr_seconds?: number;
}

async function post(path: string, init: RequestInit): Promise<SayResult> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { method: "POST", ...init, headers: { ...authHeaders(), ...(init.headers as Record<string, string>) } });
  } catch {
    return { ok: false, error: `Cut! isn't running at ${API_NAME}. Start it with scripts\\dev.ps1 (or dev.sh), then try again.` };
  }
  const body = await res.json().catch(() => ({}));
  return { ...body, ok: res.ok && body.ok !== false, error: body.error || body.detail };
}

/** Plain words, typed: the backend parses, validates and runs them (compound requests are one undo step). */
export const say = (text: string) =>
  post("/api/say", { headers: { "content-type": "application/json" }, body: JSON.stringify({ text, source: "typed" }) });

/** A push-to-talk recording: transcribed on this computer by the backend, then run like typed text. */
export function sendVoice(audio: Blob, stoppedAt: number) {
  const form = new FormData();
  form.append("file", audio, "command.webm");
  form.append("stopped_at", String(stoppedAt));
  return post("/api/voice", { body: form });
}

export const retranscribe = () => post("/api/transcribe", {});

/** Stop the export that's running; its partial file is deleted. */
export const cancelExport = () => post("/api/export/cancel", {});

export async function setLatency(ms: number) {
  await fetch(`${API_URL}/api/config`, {
    method: "POST",
    headers: { "content-type": "application/json", ...authHeaders() },
    body: JSON.stringify({ latency_ms: ms }),
  });
}

export function fmt(t: number): string {
  const s = Math.max(0, t);
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`;
}
