# Cut! — notes for coding agents (repo root)

Cut! is three programs that must all be running for voice to work:

```
VoiceOS ──MCP stdio──► voiceos-integration/ ──HTTP──► backend/ (FastAPI :8000) ◄──WebSocket──► web/ (Next.js :3000, /studio)
```

Folder-specific rules live next to the code: [`voiceos-integration/AGENTS.md`](voiceos-integration/AGENTS.md) (manifest, tools, hooks, cards). Setup, commands and troubleshooting for humans are in [README.md](README.md#connect-voiceos). This file is the short version of what has already gone wrong, so you don't repeat it.

## Getting VoiceOS to run *this* integration

1. Start the backend and web app first (`scripts/dev.sh`, or `powershell -ExecutionPolicy Bypass -File scripts\dev.ps1` on Windows). `GET http://localhost:8000/api/health` must answer.
2. In `voiceos-integration/`: `bun install`, then `bun connect.ts` (readiness check) and `bun validate.ts && bun test && bun verify.ts`.
3. Install it **inside VoiceOS**. If the build has *Apps → Custom → Install from folder*, pick `voiceos-integration/`. VoiceOS 0.1.43 on Windows doesn't: create a throwaway app with *Build anything*, then `bun install-voiceos.ts` (copies Cut! into that app's folder, keeping its id and launcher), then have the user switch the app off and on and click **Try again** (VoiceOS's reload-from-disk; the server exits once on purpose when the manifest changed). See README → Connect VoiceOS.
4. After every change to `voiceos.integration.json` or `server.ts`, run `bun install-voiceos.ts` again and have the user repeat the off/on + Try again. Editing the repo does not update the installed copy.

## Do not

- **Do not trust "VoiceOS ran the command".** A generated Integration Studio integration (e.g. "CANtutor Editor", tools `cut_segment`, `inspect_timeline`, `add_chapter_marker`) replies "Action completed" without calling the Cut! backend. Check `%APPDATA%\VoiceOS\logs\main.log` for `Executing custom MCP tool: <id>/<tool>` and make sure `<tool>` is one of ours (`cut_here`, `zoom_here`, `open_video`, …). Tell the user to remove/disable any stand-in before debugging anything else.
- **Do not run the SDK commands from the VoiceOS "Build with code" page.** `bunx @voiceos/integration-sdk …` is a 404 (not published). `validate.ts` and `verify.ts` replace it, and no documented CLI installs a folder.
- **Do not edit VoiceOS's own files** (`%APPDATA%\VoiceOS\config.json`, `voiceos.db`). Never change the installed manifest `id`: VoiceOS keys settings and installs off it, and its reload refuses an id change. `install-voiceos.ts` keeps it.
- **Never click Edit or Auto-fix on the installed app in VoiceOS.** They rebuild the folder from the builder's own copy and drop `lib/`.
- **Don't add voice shortcuts for things the keyboard does faster** (play, pause, split, undo). Holding the key and speaking costs ~6 s through the agent (3.7–7.2 s routing, measured). Voice earns its place on jobs that take minutes by hand. Never show modeled "time saved" numbers in the product; show what was measured.
- **Do not put macOS bundle ids in hook `apps` lists.** They never match on Windows (VoiceOS reports e.g. `brave`, `chrome.exe`), so the hook silently never fires. The transcript hook has no `apps` filter; `isBrowserInFront()` in `voiceos-integration/lib/fastpath.ts` decides, and fails open when the frontmost app is unknown.
- **Do not assume the key is `fn`.** The push-to-talk key is the user's VoiceOS setting (Ctrl+Alt on at least one Windows setup). Commands only reach integrations from **Agent Mode**, not plain dictation.
- **Do not spawn `bun` through `cmd.exe` from tests.** `verify.ts` launches `process.execPath` directly for that reason.

## Platform facts

- Windows needs `ffmpeg` **and** `ffprobe`. If they aren't on PATH, `pip install static-ffmpeg` (the backend finds it) or set `FFMPEG` / `FFPROBE` in `backend/.env`. `connect.ts` can print ✗ for ffmpeg while the backend works; confirm with a real import.
- `make_sample.sh` is macOS-only (`say`). On Windows make a speech clip with SAPI (`System.Speech`) and ffmpeg, or use any short MP4.
- If VoiceOS runs a *copy* of the integration outside the repo, set **Configure → Cut! project folder** (`CUT_PROJECT_DIR`) to the repo root, or "Open Cut" can't find the backend and web app.
- VoiceOS gives integrations a bundled Bun via `VOICEOS_BUN` in its `run.cmd` / `run.sh` launchers; users don't need a system Bun just to run it, only to run the scripts above.

## Transcription

`CUT_TRANSCRIBER=local` (default) runs faster-whisper on the CPU from `backend/models/<model>` (fetched once by `python -m cut.models`, which dev.ps1/dev.sh run). Cloud transcription (`backboard`, `openai`) is opt-in only and never a silent fallback. `CUT_LLM=auto` (default) uses Backboard.io when `BACKBOARD_API_KEY` is set (else OpenAI if its key is set, else local keyword matching); a failed call falls back to local. Tests force `CUT_LLM=local` (`tests/conftest.py`). Every input path (typed, studio mic, VoiceOS `direct` tool and whole-edit hook) goes through `backend/cut/intent.py`; add a phrasing there with a test before advertising it (`web/lib/examples.ts` must match `intent.EXAMPLES`). `backend/.env` may hold real keys and is git-ignored; never print or commit it.

## Backend abuse protection (don't undo it)

The API spends the user's Backboard credits, so `backend/cut/guard.py` rate-limits, size-caps and (optionally) token-gates every request. README section "Security and abuse protection" has the table. Rules:

- Any new paid provider call must go through `guard.spend("stt" | "llm" | "memory")` and fall back to a free path when it returns a reason. Never call Backboard/OpenAI directly from an endpoint.
- Any new route that uploads, imports, exports or downloads belongs in `guard._is_heavy`. Any new file-path input must pass `library.in_library()`.
- Don't make `/api/import` accept arbitrary paths, don't re-enable `/docs`, and don't loosen `LocalOnly` or `CUT_ALLOWED_HOSTS` to "make a deploy work": set `CUT_API_TOKEN` instead (the backend refuses to start with remote hosts and no token).
- Scrub with `guard.scrub()` before returning provider errors to the UI. Never log keys or the token.
- Browser-side token is `NEXT_PUBLIC_CUT_API_TOKEN` (visible to anyone who loads the page: private setups only). VoiceOS side is the integration's **Cut! API token** preference (`CUT_API_TOKEN`).
- Tests: `backend/tests/conftest.py` raises the rate limits for the end-to-end suites; `test_guard.py` lowers them per test. New endpoints should get a case in `test_guard.py`.

## Testing without VoiceOS

- Type commands in the studio's command bar (press `/`), or call the backend directly: `POST /api/cmd/<tool>` with `{"args": {...}, "source": "web"}`.
- "Here" commands need a connected editor (WebSocket `/ws`, `{"type":"playhead","src":…,"out":…,"playing":true}`), or they answer "Open the Cut! editor in your browser and press play first."
- `bun verify.ts` (mock backend) and `bun verify.ts --live` (running backend with a clip loaded) speak real MCP over stdio exactly like VoiceOS does. When testing against a live session, prefer non-editing commands (`pause`, `status`) so you don't change the user's project.
