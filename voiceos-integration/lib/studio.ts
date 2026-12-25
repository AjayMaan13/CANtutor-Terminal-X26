/**
 * "Open Cut": start the backend and the web editor on this Mac if they aren't
 * running, and bring the editor up in the browser.
 *
 * VoiceOS launches integrations with a minimal GUI PATH, so everything here is
 * found by absolute path. Only a localhost backend is ever started.
 */

import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdirSync, openSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { connect } from "node:net";
import { homedir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { API_URL, authHeaders } from "./backend.ts";

export const WEB_URL = (process.env.CUT_WEB_URL || "http://localhost:3000").replace(/\/+$/, "");

/** The editor is the /studio page; the site root is the landing page. */
export const studioPage = (origin: string) => `${new URL(origin).origin}/studio`;

/** This integration's own folder (where voiceos.integration.json lives). */
export const integrationDir = () => fileURLToPath(new URL("..", import.meta.url));

/**
 * The repo checkout holding backend/ and web/: the Configure setting, else the
 * path `install-voiceos.ts` wrote into `.cut-project` when it copied this
 * folder into VoiceOS, else the folder above this integration.
 */
export function projectDir(): string {
  const set = process.env.CUT_PROJECT_DIR?.trim();
  if (set) return resolve(set.replace(/^~(?=$|[\\/])/, homedir()));
  const marker = join(integrationDir(), ".cut-project");
  if (existsSync(marker)) {
    const saved = readFileSync(marker, "utf8").trim();
    if (saved) return resolve(saved);
  }
  return resolve(integrationDir(), "..");
}

const STATE_DIR = join(homedir(), ".cut-studio"); // logs and pids, outside anything the backend serves
const STATE_FILE = join(STATE_DIR, "studio.json");
const win = process.platform === "win32";

export function webPorts(preferred = WEB_URL): number[] {
  const first = Number(new URL(preferred).port || 80);
  return [...new Set([first, 3100, 3101, 3102])];
}

const localUrl = (port: number) => `http://localhost:${port}`;

async function fetchQuietly(url: string, timeoutMs: number, headers?: Record<string, string>): Promise<Response | null> {
  try {
    return await fetch(url, { headers: { ...authHeaders(), ...headers }, signal: AbortSignal.timeout(timeoutMs) });
  } catch {
    return null;
  }
}

export async function health(): Promise<{ ok: boolean; editor_connected?: boolean; editor_visible?: boolean } | null> {
  const res = await fetchQuietly(`${API_URL}/api/health`, 1_500);
  return res?.ok ? ((await res.json().catch(() => null)) as any) : null;
}

/** The backend answers 403 to editor origins it wasn't started for. */
async function originAllowed(origin: string): Promise<boolean> {
  const res = await fetchQuietly(`${API_URL}/api/health`, 1_500, { Origin: origin });
  return res?.status !== 403;
}

async function isCutEditor(origin: string, timeoutMs = 4_000): Promise<boolean> {
  const res = await fetchQuietly(studioPage(origin), timeoutMs);
  return !!res?.ok && (await res.text().catch(() => "")).includes("<title>Studio — Cut!");
}

function listening(port: number, host: string): Promise<boolean> {
  return new Promise((done) => {
    const socket = connect({ port, host });
    const finish = (busy: boolean) => {
      socket.destroy();
      done(busy);
    };
    socket.setTimeout(700, () => finish(false));
    socket.once("connect", () => finish(true));
    socket.once("error", () => finish(false));
  });
}

async function portFree(port: number): Promise<boolean> {
  return !(await listening(port, "127.0.0.1")) && !(await listening(port, "::1"));
}

/** The origin of a running Cut! web app, skipping ports that some other app is using. */
export async function findEditor(): Promise<string | null> {
  for (const port of webPorts()) {
    if (!(await portFree(port)) && (await isCutEditor(localUrl(port)))) return localUrl(port);
  }
  return null;
}

function toolPath(): string {
  return [process.env.PATH, "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"].filter(Boolean).join(delimiter);
}

function findNode(): string {
  const exe = win ? "node.exe" : "node";
  const nvm = join(homedir(), ".nvm", "versions", "node");
  const fromNvm = existsSync(nvm)
    ? readdirSync(nvm).sort((a, b) => b.localeCompare(a, undefined, { numeric: true })).map((v) => join(nvm, v, "bin", exe))
    : [];
  const candidates = [
    process.env.CUT_NODE,
    ...toolPath().split(delimiter).map((dir) => join(dir, exe)),
    ...fromNvm,
    join(homedir(), ".volta", "bin", exe),
  ];
  return candidates.find((c) => !!c && existsSync(c)) ?? process.execPath; // Bun can run Next too
}

type Pids = Partial<Record<"backend" | "web", number>>;

function readPids(): Pids {
  try {
    return JSON.parse(readFileSync(STATE_FILE, "utf8"));
  } catch {
    return {};
  }
}

function start(name: "backend" | "web", cmd: string, args: string[], cwd: string, env: Record<string, string>): void {
  mkdirSync(STATE_DIR, { recursive: true });
  const log = openSync(join(STATE_DIR, `${name}.log`), "w");
  const child = spawn(cmd, args, {
    cwd,
    env: { ...(process.env as Record<string, string>), PATH: toolPath(), ...env },
    detached: true, // keeps running after VoiceOS restarts the integration
    stdio: ["ignore", log, log],
    windowsHide: true,
  });
  child.on("error", (err) => console.error("[cut] couldn't start %s:", name, err.message));
  child.unref();
  if (child.pid) writeFileSync(STATE_FILE, JSON.stringify({ ...readPids(), [name]: child.pid }));
}

async function waitFor(check: () => Promise<boolean>, deadline: number): Promise<boolean> {
  while (Date.now() < deadline) {
    if (await check()) return true;
    await new Promise((r) => setTimeout(r, 500));
  }
  return false;
}

export interface Studio {
  editor: string;
  started: string[];
  logs: string;
}

let opening: Promise<Studio> | null = null;

export function openStudio(): Promise<Studio> {
  opening ??= doOpen().finally(() => (opening = null));
  return opening;
}

async function doOpen(): Promise<Studio> {
  const api = new URL(API_URL);
  const root = projectDir();
  const started: string[] = [];
  const running = await findEditor();
  let editor = running;
  if (!editor) {
    for (const port of webPorts()) {
      if (await portFree(port)) {
        editor = localUrl(port);
        break;
      }
    }
    if (!editor) throw new Error(`Ports ${webPorts().join(", ")} are all busy. Close something and try again.`);
  }
  const port = new URL(editor).port || "80";

  const backendUp = !!(await health());
  if (!backendUp) {
    if (!["localhost", "127.0.0.1"].includes(api.hostname)) {
      throw new Error(`The backend at ${API_URL} is on another machine, so I can't start it from here.`);
    }
    const python = join(root, "backend", ".venv", win ? "Scripts/python.exe" : "bin/python");
    if (!existsSync(python)) {
      throw new Error(`Cut! isn't set up in ${root}. Run scripts/dev.sh once, or set the project folder in Configure.`);
    }
    start("backend", python, ["-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", api.port || "8000", "--ws-max-size", "65536"],
      join(root, "backend"), { CUT_CORS_ORIGINS: `${editor},http://127.0.0.1:${port}` });
    started.push("backend");
  } else if (!(await originAllowed(editor))) {
    throw new Error(`The backend is running but won't accept an editor on port ${port}. Stop it, then say “open Cut”.`);
  }

  if (!running) {
    const web = join(root, "web");
    const next = join(web, "node_modules", "next", "dist", "bin", "next");
    if (!existsSync(next)) throw new Error(`The web app isn't installed. Run npm install in ${web}.`);
    start("web", findNode(), [next, "dev", "-p", port], web, {
      NEXT_PUBLIC_CUT_API_URL: API_URL,
      NEXT_TELEMETRY_DISABLED: "1",
    });
    started.push("editor");
  }

  const deadline = Date.now() + 24_000;
  if (!(await waitFor(async () => !!(await health()), deadline))) {
    throw new Error(`The backend didn't start. See ${join(STATE_DIR, "backend.log")}.`);
  }
  if (!running && !(await waitFor(() => isCutEditor(editor!, 8_000), deadline))) {
    throw new Error(`The editor didn't start in time. See ${join(STATE_DIR, "web.log")}.`);
  }
  return { editor, started, logs: STATE_DIR };
}

/** Stop only what openStudio started, and only if the pid is still that program. */
export async function stopStudio(): Promise<string[]> {
  const stopped: string[] = [];
  const signalled: number[] = [];
  const marks = { backend: "uvicorn", web: "next" } as const;
  for (const [name, pid] of Object.entries(readPids()) as Array<[keyof typeof marks, number]>) {
    try {
      const command = win ? marks[name] : execFileSync("/bin/ps", ["-o", "command=", "-p", String(pid)]).toString();
      if (!command.includes(marks[name])) continue;
      process.kill(win ? pid : -pid); // the whole process group
      stopped.push(name === "web" ? "editor" : name);
      signalled.push(pid);
    } catch {
      // already gone
    }
  }
  // Don't answer until they're really gone, so a status check right after is truthful.
  const alive = (pid: number) => {
    try {
      process.kill(pid, 0);
      return true;
    } catch {
      return false;
    }
  };
  await waitFor(async () => !signalled.some(alive), Date.now() + 6_000);
  rmSync(STATE_FILE, { force: true });
  return stopped;
}
