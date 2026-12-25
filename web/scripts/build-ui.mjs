// Build the static site the backend serves (web/out), with the API on the same address.
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";

const env = { ...process.env, CUT_STATIC_EXPORT: "1", NEXT_PUBLIC_CUT_API_URL: "" };
// Run Next's own script with this Node: no shell, and the same command on every OS.
const next = createRequire(import.meta.url).resolve("next/dist/bin/next");
const res = spawnSync(process.execPath, [next, "build"], { stdio: "inherit", env });
process.exit(res.status ?? 1);
