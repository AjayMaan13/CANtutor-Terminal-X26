/**
 * Cut! — VoiceOS integration server (standard MCP over stdio).
 *
 * The manifest is the single source of truth for tools: tools/list serves
 * each tool's name, description and JSON Schema straight from
 * voiceos.integration.json, and every call is forwarded to the Cut! backend
 * (POST /api/cmd/<tool>), which owns the edit list. The exception is `studio`,
 * which starts that backend and the editor (lib/studio.ts). Results carry data for
 * the model plus a glance card for the notch.
 *
 * Also registered:
 *  - voiceos_hook_transcript:   instant "right here" commands and whole-edit requests (agent never runs)
 *  - voiceos_hook_turn_complete: style learning receipts
 *  - voiceos/reminders/action:  buttons on the "export ready" reminder
 */

import { spawn } from "node:child_process";
import { existsSync, readFileSync, rmSync } from "node:fs";
import { basename, dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { CallToolRequestSchema, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { API_URL, authHeaders, BackendError, type JobStatus, postQuietly, runCommand, startSay, waitForJob } from "./lib/backend.ts";
import { isBrowserInFront, isWholeEditRequest, parseFastCommand } from "./lib/fastpath.ts";
import { type Block, glanceResult, sanitizeCard } from "./lib/glance.ts";
import { defineReminderActions, triggerReminder } from "./lib/reminders.ts";
import { findEditor, health, openStudio, stopStudio, studioPage, WEB_URL } from "./lib/studio.ts";

interface ManifestTool {
  name: string;
  title?: string;
  description: string;
  inputSchema: Record<string, unknown>;
  execution?: { mode?: "sync" | "background" };
}

const manifest = JSON.parse(readFileSync(new URL("./voiceos.integration.json", import.meta.url), "utf8"));
const TOOLS: ManifestTool[] = manifest.tools;
const TOOL_NAMES = new Set(TOOLS.map((t) => t.name));

const FAST_HOOK = !["false", "0", "off"].includes(String(process.env.CUT_FAST_HOOK ?? "true").toLowerCase());
const HOOK_OVERHEAD_MS = Number(process.env.CUT_HOOK_OVERHEAD_MS ?? 350) || 350;
const HOOK_BUDGET_MS = 420; // VoiceOS gives transcript hooks 500 ms, shared across integrations.
const DRY_RUN_OPEN = process.env.CUT_DRY_RUN_OPEN === "1";

const HOOK_TOOLS = [
  {
    name: "voiceos_hook_transcript",
    description: "VoiceOS hook: recognise short video-editing commands before the agent runs.",
    inputSchema: { type: "object", properties: { payload_json: { type: "string" } } },
  },
  {
    name: "voiceos_hook_turn_complete",
    description: "VoiceOS hook: record finished turns for style learning.",
    inputSchema: { type: "object", properties: { payload_json: { type: "string" } } },
  },
];

const text = (payload: unknown) => ({ content: [{ type: "text" as const, text: JSON.stringify(payload) }] });
const toolError = (message: string) => ({ content: [{ type: "text" as const, text: message }], isError: true });

const server = new Server({ name: "cut", version: manifest.version }, { capabilities: { tools: {} } });

server.setRequestHandler(ListToolsRequestSchema, async () => ({
  tools: [
    ...TOOLS.map((t) => ({ name: t.name, title: t.title, description: t.description, inputSchema: t.inputSchema })),
    ...HOOK_TOOLS,
  ],
}));

server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name } = request.params;
  const args = (request.params.arguments ?? {}) as Record<string, unknown>;
  if (name === "voiceos_hook_transcript") return text(await transcriptHook(args));
  if (name === "voiceos_hook_turn_complete") return text(turnCompleteHook(args));
  if (!TOOL_NAMES.has(name)) return toolError(`Unknown tool '${name}'.`);
  return callTool(name, args);
});

/** How long each backend command may take; sync tools should stay well under 30 s. */
const TIMEOUTS: Record<string, number> = {
  export: 15 * 60_000,
  make_short: 15 * 60_000,
  punch_in: 20_000,
  write_post: 20_000,
  open_url: 15 * 60_000,
  autopilot: 28_000,
  open_video: 25_000,
  list_videos: 20_000,
};
// Tools that begin a session: if nothing is running yet, start it rather than fail.
const STARTS_SESSION = new Set(["list_videos", "open_video", "open_url", "make_short"]);

async function runStartingIfNeeded(name: string, args: Record<string, unknown>) {
  const opts = { timeoutMs: TIMEOUTS[name] ?? 8_000 };
  try {
    return await runCommand(name, args, opts);
  } catch (err) {
    if (DRY_RUN_OPEN || !STARTS_SESSION.has(name) || !(err instanceof BackendError) || !err.unreachable) throw err;
    await openStudio();
    return runCommand(name, args, opts);
  }
}

/**
 * Bring the studio on screen unless a studio tab already is. A tab hidden behind another tab or app
 * doesn't count: a fresh one opens in front, and the hidden one steps aside (it disconnects itself).
 */
async function showEditor(origin?: string) {
  if (DRY_RUN_OPEN || process.env.CUT_OPEN_BROWSER === "0") return;
  const h = await health();
  if (h?.editor_visible ?? h?.editor_connected) return;
  const editor = origin ?? (await findEditor()) ?? (await openStudio()).editor;
  const [cmd, args] = openCommand(studioPage(editor), false);
  spawn(cmd, args, { detached: true, stdio: "ignore", windowsHide: true }).unref();
}

async function studio(action: unknown) {
  const card = (title: string, ...pairs: Array<[string, string]>) =>
    glanceResult(sanitizeCard([
      { type: "header", title: "Cut!", icon: "bolt", trailing: title },
      { type: "keyValue", pairs: pairs.map(([k, v]) => [k, v.slice(0, 64)]) },
    ], title));

  if (action === "stop") {
    const stopped = DRY_RUN_OPEN ? [] : await stopStudio();
    const message = stopped.length ? `Stopped the ${stopped.join(" and ")}.` : "There was nothing I had started.";
    return text({ stopped, message, ...card("Stopped", ["Stopped", stopped.join(", ") || "nothing"]) });
  }
  if (action === "status") {
    const [backend, editor] = DRY_RUN_OPEN ? [null, null] : await Promise.all([health(), findEditor()]);
    const page = editor && studioPage(editor);
    const result = { backend: !!backend, editor: page, editor_connected: !!backend?.editor_connected };
    return text({
      ...result,
      message: backend && editor ? "Cut! is running." : "Cut! isn't fully running. Say “open Cut”.",
      ...card("Status", ["Backend", backend ? "running" : "off"], ["Editor", page ?? "off"]),
    });
  }
  const opened = DRY_RUN_OPEN ? { editor: WEB_URL, started: [] as string[] } : await openStudio();
  await showEditor(opened.editor);
  const message = opened.started.length ? `Started the ${opened.started.join(" and ")}.` : "Cut! is open.";
  return text({
    editor: studioPage(opened.editor),
    started: opened.started,
    message,
    next: "Call list_videos or open_video to load footage.",
    ...card("Open", ["Editor", studioPage(opened.editor)], ["Next", "“Show my videos”"]),
  });
}

/**
 * `direct`: the user's own words, run by the backend's parser as one undo step (open → edit → export).
 * The studio comes on screen as soon as the backend has accepted the job, so progress is visible.
 */
async function direct(instruction: unknown) {
  const words = String(instruction ?? "").trim();
  if (!words) return toolError("Tell me what to do with the video.");
  try {
    let started;
    try {
      started = await startSay(words, { source: "tool" });
    } catch (err) {
      if (DRY_RUN_OPEN || !(err instanceof BackendError) || !err.unreachable) throw err;
      await openStudio();
      started = await startSay(words, { source: "tool" });
    }
    if (!started.ok) return toolError(started.error || "Cut! couldn't do that.");
    void showEditor().catch(() => {});
    if (!started.job_id) {
      // A single command already ran (e.g. "undo"): its answer is the result.
      const card = sanitizeCard(started.card ?? [], started.message || "Done");
      return text({ ...(started.result ?? {}), message: started.message ?? "Done.", ...glanceResult(card) });
    }
    const status = await waitForJob(started.job_id);
    if (!status) return toolError("Cut! stopped answering before the edit finished. Check the studio window.");
    const outcome: NonNullable<JobStatus["outcome"]> = status.outcome ?? { ok: false };
    if (!outcome.ok) return toolError(outcome.error || status.job.error || "The edit failed.");
    const result = outcome.result ?? {};
    let warning: string | undefined;
    try {
      if (result.path) await announceExport(result);
    } catch (err) {
      warning = err instanceof Error ? err.message : String(err);
    }
    const steps = status.job.steps.map((s) => `${s.label}: ${s.message || s.state}`);
    const card = sanitizeCard([
      { type: "header", title: "Cut!", icon: "check", trailing: "Done" },
      { type: "keyValue", pairs: status.job.steps.slice(0, 4).map((s) => [s.label.slice(0, 32), (s.message || s.state).slice(0, 64)]) },
    ], outcome.message || "Done");
    return text({ ...result, video: status.job.video, steps, message: outcome.message, ...(warning ? { warning } : {}), ...glanceResult(card) });
  } catch (err) {
    return toolError(err instanceof Error ? err.message : String(err));
  }
}

/** What to say when a job started from VoiceOS ends: which video, done or why not, what to do next. */
export function finishedMessage(status: JobStatus | null): string {
  if (!status) return "Cut! stopped answering before the edit finished. Check the studio window.";
  const { job, outcome } = status;
  const video = job.video ? ` ${job.video}` : " your video";
  if (job.state === "failed" || !outcome?.ok) return `Cut! couldn't finish${video}. ${outcome?.error || job.error || "The edit failed."}`;
  const took = typeof job.took !== "number" ? "" : job.took < 1 ? " in under a second" : ` in ${Math.round(job.took)} seconds`;
  const exported = outcome.result?.path ? " The export is saved." : " Press play in Cut! to watch it.";
  return `Cut! finished editing${video}${took}.${exported}`;
}

/** Follow a job started by the hook and say when it's really finished (edit-only jobs too). */
async function followJob(id: string) {
  const status = await waitForJob(id);
  const result = status?.outcome?.result;
  if (result?.path && status?.outcome?.ok) {
    await announceExport(result);
    return;
  }
  await triggerReminder(server, { message: finishedMessage(status), speak: true });
}

async function callTool(name: string, args: Record<string, unknown>) {
  try {
    if (name === "studio") return await studio(args.action);
    if (name === "direct") return await direct(args.instruction);
    const res = await runStartingIfNeeded(name, args);
    const card = sanitizeCard(res.card ?? [], res.message || name);
    const result = res.result ?? {};
    let warning: string | undefined;
    try {
      if (name === "export" || name === "make_short") await announceExport(result);
      if (name === "write_post" && typeof result.copy === "string") {
        result.copied = await copyToClipboard(result.copy);
      }
      if (STARTS_SESSION.has(name)) await showEditor();
      if (name === "show_export" && result.path) openPath(result.path, result.action !== "play");
    } catch (err) {
      warning = err instanceof Error ? err.message : String(err); // the command itself succeeded
    }
    return text({ ...result, message: res.message, ...(warning ? { warning } : {}), ...glanceResult(card) });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return toolError(message);
  }
}

// --------------------------------------------------------------------------- hooks

/**
 * Hook input. The public docs don't pin the wire shape, so accept a JSON
 * string in `payload_json`, a `payload` object, or the bare fields. A shape
 * mismatch would otherwise turn the fast path off without any error.
 */
function parsePayload(args: Record<string, unknown>): Record<string, any> {
  const raw = args.payload_json ?? args.payload ?? args;
  if (raw && typeof raw === "object") return raw as Record<string, any>;
  if (typeof raw !== "string") return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

async function transcriptHook(raw: Record<string, unknown>) {
  if (!FAST_HOOK) return {};
  const input = parsePayload(raw);
  if (input.event && input.event !== "transcript") return {};
  const inFront = isBrowserInFront(input.frontmostApp);
  const transcript = String(input.transcript ?? "");
  // A whole edit in one sentence, from any app: if Cut! understands every part, the backend creates
  // the job and only then do we say "on it". The studio comes on screen to show the real progress,
  // and a notification says when it's done (or why it couldn't be).
  if (isWholeEditRequest(transcript)) {
    try {
      const started = await startSay(transcript, { source: "hook", timeoutMs: HOOK_BUDGET_MS });
      if (started.ok) {
        void showEditor().catch(() => {});
        if (started.job_id) {
          void followJob(started.job_id).catch(() => {});
          const plan = (started.plan ?? []).join(", ").toLowerCase();
          return { decision: "handled", responseText: `On it: ${plan}.`, reason: "cut whole-edit request" };
        }
        return { decision: "handled", responseText: started.message || "Done.", reason: "cut whole-edit request" };
      }
    } catch {
      // Backend not running or too slow: let the agent handle it (it can start Cut!).
    }
  }
  if (!inFront) return agentContext(transcript, false);
  const fast = parseFastCommand(transcript);
  // Not a directing command: let the agent handle it. (An unknown front app counts as "not a browser" here.)
  if (!fast) return agentContext(transcript, inFront && !!input.frontmostApp);
  // The user meant the moment they *started* speaking: their audio length plus ASR/hook overhead.
  const spoken = typeof input.audioDurationMs === "number" ? input.audioDurationMs : 700;
  const latencyMs = input.source === "text" ? 0 : spoken + HOOK_OVERHEAD_MS;
  try {
    const res = await runCommand(fast.tool, fast.args, { timeoutMs: HOOK_BUDGET_MS, latencyMs, source: "hook" });
    return {
      decision: "handled",
      responseText: res.message || "Done.",
      view: { blocks: sanitizeCard(res.card ?? [], res.message || fast.tool) },
      reason: `cut fast path: ${fast.tool}`,
    };
  } catch (err) {
    if (err instanceof BackendError && err.actionable) {
      // e.g. "Open the Cut! editor and press play first." Answer now rather than run the agent.
      return { decision: "handled", responseText: err.message, reason: `cut fast path failed: ${fast.tool}` };
    }
    return { reason: `cut fast path skipped: ${err instanceof Error ? err.message : err}` }; // fail open
  }
}

const VIDEO_TALK = /\b(video|clip|recording|footage|short|shorts|tiktok|reel|reels|youtube|edit|caption|captions|hook|export|cut!?)\b/i;

/**
 * Not an instant command: tell the agent what's open in Cut! so "turn this into a TikTok"
 * or "make it shorter" route to Cut! with the right video. Only for video talk (or with a
 * browser in front), so unrelated turns stay untouched. Fails open within the hook budget.
 */
async function agentContext(transcript: string, browserInFront: boolean) {
  if (!browserInFront && !VIDEO_TALK.test(transcript)) return {};
  try {
    const res = await fetch(`${API_URL}/api/context`, { headers: authHeaders(), signal: AbortSignal.timeout(250) });
    const body = (await res.json()) as { context?: string };
    return body.context ? { additionalContext: body.context.slice(0, 600) } : {};
  } catch {
    return {};
  }
}

/** Put text on the clipboard with the OS's own tool. Unicode-safe on Windows. */
export function clipboardCommand(text: string, platform = process.platform): [string, string[]] | null {
  if (platform === "win32") {
    const b64 = Buffer.from(text, "utf8").toString("base64");
    return ["powershell.exe", ["-NoProfile", "-NonInteractive", "-Command",
      `Set-Clipboard -Value ([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('${b64}')))`]];
  }
  if (platform === "darwin") return ["pbcopy", []];
  return null;
}

function copyToClipboard(text: string): Promise<boolean> {
  const command = clipboardCommand(text);
  if (!command || DRY_RUN_OPEN) return Promise.resolve(false);
  return new Promise((done) => {
    const child = spawn(command[0], command[1], { stdio: ["pipe", "ignore", "ignore"], windowsHide: true });
    child.on("error", () => done(false));
    child.on("exit", (code) => done(code === 0));
    if (process.platform !== "win32") child.stdin.end(text);
    else child.stdin.end();
    setTimeout(() => done(false), 5_000);
  });
}

function turnCompleteHook(raw: Record<string, unknown>) {
  const input = parsePayload(raw);
  postQuietly("/api/style/observe", { transcript: input.transcript ?? "", tools: input.tools ?? [] });
  return {};
}

// --------------------------------------------------------------------------- export reminder

async function announceExport(result: Record<string, unknown>) {
  const path = String(result.path ?? "");
  if (!path) return;
  const mb = typeof result.bytes === "number" ? `${(result.bytes / 1e6).toFixed(1)} MB` : "";
  const files = Array.isArray(result.exports) ? (result.exports as Array<{ label?: string }>) : [];
  const message = files.length > 1
    ? `Your ${files.map((f) => f.label).join(", ")} versions are ready.`
    : `Your ${result.label ?? "video"} cut is ready: ${result.name ?? "export"}${mb ? ` (${mb})` : ""}.`;
  await triggerReminder(server, {
    message,
    speak: true,
    actions: [
      { id: "reveal_export", label: process.platform === "darwin" ? "Show in Finder" : "Show in folder" },
      { id: "play_export", label: "Play it" },
    ],
    data: { path },
  });
}

/** Reveal or play an export with the OS's own handler (macOS, Windows, Linux). */
export function openCommand(file: string, reveal: boolean, platform = process.platform): [string, string[]] {
  if (platform === "darwin") return ["open", reveal ? ["-R", file] : [file]];
  if (platform === "win32") return reveal ? ["explorer.exe", [`/select,${file}`]] : ["cmd.exe", ["/c", "start", "", file]];
  return ["xdg-open", [reveal ? dirname(file) : file]];
}

function openPath(path: unknown, reveal: boolean) {
  const p = resolve(String(path ?? ""));
  // Only ever open our own exports: <data>/<project>/exports/<name>.mp4 (any path separator).
  if (extname(p).toLowerCase() !== ".mp4" || basename(dirname(p)) !== "exports" || !existsSync(p)) {
    throw new Error("That export file is gone. Export again.");
  }
  if (DRY_RUN_OPEN) return;
  const [cmd, args] = openCommand(p, reveal);
  spawn(cmd, args, { detached: true, stdio: "ignore", windowsHide: true }).unref();
}

defineReminderActions(server, {
  reveal_export: async ({ data }) => openPath(data?.path, true),
  play_export: async ({ data }) => openPath(data?.path, false),
});

// --------------------------------------------------------------------------- go

/**
 * VoiceOS 0.1.43 only offers "Try again" (its reload-from-disk) after an app fails to start.
 * install-voiceos.ts leaves a `.cut-reload` marker when the manifest changed: exit once so the
 * button appears, and the next start runs normally with the new manifest.
 */
function exitOnceForReload(): void {
  const marker = join(fileURLToPath(new URL(".", import.meta.url)), ".cut-reload");
  if (!existsSync(marker)) return;
  rmSync(marker, { force: true });
  console.error("[cut] manifest updated: exiting once so VoiceOS shows “Try again”. Click it to load the new version.");
  process.exit(1);
}

if (import.meta.main) {
  exitOnceForReload();
  await server.connect(new StdioServerTransport());
  console.error(`[cut] MCP server ready (${TOOLS.length} tools, backend ${API_URL}, fast hook ${FAST_HOOK ? "on" : "off"})`);
}

export type { Block };
