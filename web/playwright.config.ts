import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { defineConfig } from "@playwright/test";

// Browser tests run their own backend and web app against a throwaway data folder, with no
// speech model or cloud service, so they never touch your projects.
const python = process.env.CUT_PYTHON || "python3";

export default defineConfig({
  testDir: "./e2e",
  workers: 1, // the backend has one "current" video
  timeout: 60_000,
  use: { baseURL: "http://localhost:3000" },
  webServer: [
    {
      command: `"${python}" -m uvicorn main:app --host 127.0.0.1 --port 8000`,
      cwd: "../backend",
      url: "http://127.0.0.1:8000/api/health",
      reuseExistingServer: false,
      env: {
        CUT_DATA_DIR: mkdtempSync(path.join(tmpdir(), "cut-e2e-")),
        CUT_TRANSCRIBER: "none",
        CUT_LLM: "local",
        CUT_MIN_FREE_MB: "0",
        CUT_API_TOKEN: "",
      },
    },
    { command: "npm run dev", url: "http://localhost:3000/studio", reuseExistingServer: false, timeout: 120_000 },
  ],
});
