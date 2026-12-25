# Cut!

**Stop editing. Start directing.** Cut! is a free, voice-first video editor for talking-head recordings. Say (or type) *“Clean up my latest recording, remove the pauses and filler words, add captions and export it”* and it finds the newest recording, removes the pauses and filler words, adds word-by-word captions, and exports an MP4. It checks the MP4 with ffprobe before listing it. The whole request is one undo step. If any part isn't understood, nothing changes and the reply says which part.

It runs on your computer. No account, API key, paid service or watermark is needed:

- **Speech-to-text:** local [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`base.en`, int8 on the CPU). The model downloads once, about 145 MB, into `backend/models/`, then works offline.
- **Editing and export:** ffmpeg.
- **Your original file:** never modified.

There are three ways to talk to it:

1. **Type** in the studio's command bar (`/` focuses it).
2. **Hold the mic** (or hold **V**) in the studio. The browser records the audio and the local backend transcribes it. Nothing goes to a cloud service.
3. **VoiceOS** (optional): from any app, hold your Agent key and say it. A whole-edit sentence is recognised by the transcript hook. VoiceOS says "On it" only once the backend has understood every part and created the job. The studio comes on screen to show the real progress (a studio tab hidden behind another tab steps aside for the new one), and a notification says when the edit has finished, with or without an export, or why it couldn't.

All three go through one parser (`backend/cut/intent.py`), so they behave the same.

## Architecture

Three programs: the studio (`web/`), the backend (`backend/`) and, for voice from other apps, the VoiceOS server (`voiceos-integration/`). Solid arrows always happen. Dotted arrows are optional parts, listed under the diagram.

```mermaid
flowchart TB
    typed["Typed command"] --> studio
    mic["Studio mic"] --> studio
    voiceos["VoiceOS"] --> mcp["voiceos-integration<br/>MCP server + transcript hook"]
    studio["web: Next.js studio<br/>preview, transcript, history"]

    studio <-->|"HTTP + WebSocket"| guard
    mcp -->|HTTP| guard

    subgraph backend["backend: FastAPI"]
        guard["guard<br/>Host and Origin, rate limits,<br/>size and spend caps, token"]
        speech["faster-whisper<br/>+ hesitation check"]
        parser["intent.py<br/>rule parser"]
        suggest["Did you mean?<br/>LangChain + Chroma"]
        commands["commands<br/>edit list with undo"]
        find["find a sentence<br/>model, search, keywords"]
        plan["timeline compiler<br/>source-time plan"]
        render["ffmpeg render<br/>+ ffprobe check"]
    end

    guard -->|"footage and mic audio"| speech
    guard -->|text| parser
    speech -->|"spoken command"| parser
    speech -->|"transcript"| commands
    guard -->|"tool calls"| commands
    parser --> commands
    parser -. "not understood" .-> suggest
    commands --> find
    commands --> plan
    plan -->|"preview"| studio
    plan -->|"export"| render

    speech -.-> tcache[("Redis<br/>transcript cache")]
    find -. "with a key" .-> llm["Backboard or OpenAI<br/>answers cached"]
    find -.-> es[("Elasticsearch<br/>+ re-ranker")]
    plan -. "with REDIS_URL" .-> queue[("Redis export queue")]
    queue -.-> workers["RQ workers, same render code<br/>0 to 4 with KEDA on Kubernetes"]
```

| Optional part | Turn it on | Without it |
|---|---|---|
| "Did you mean …?" for unknown commands | `pip install -r requirements-rag.txt`, `CUT_INTENT_FALLBACK=1` | The reply says what wasn't understood |
| Transcript search by meaning | `pip install -r requirements-search.txt`, Elasticsearch 9, `ELASTICSEARCH_URL` | Keyword matching |
| Hesitation classifier (experimental, `base.en`) | `CUT_FILLER_CLASSIFIER=1` | Whisper decodes each held sound |
| Transcript cache | `REDIS_URL` | The same clip is transcribed again |
| Export queue | `REDIS_URL` and `rq worker … exports` | Exports run inside the backend |
| Split export (for workers on several machines) | `CUT_EXPORT_CHUNKS` above 1, with the queue | One pass |
| Autoscaled workers | [`deploy/README.md`](deploy/README.md) | Start workers yourself |

Model answers are always cached (the last 256, in memory). See `backend/.env.example` for every setting.

## Added after the hackathon

Built in this fork in December 2026, after the Terminal X26 submission. Measured on an Apple M1 (8 cores, 8 GB). The timing and accuracy scripts are in [`bench/`](bench) and [`ml/`](ml).

- Cut preview compilation on 1-hour, 1,000-edit timelines from 1.7 seconds to about 50 ms, by replacing repeated scans with bisect lookups in Python.
- Raised transcript search NDCG@5 from 0.30 to 0.63 on 30 labelled queries, by replacing keyword matching with Elasticsearch retrieval and cross-encoder re-ranking.
- Offered the right command for 36 of 45 unfamiliar phrasings, up from 1, by adding LangChain retrieval over a Chroma vector store behind a rule parser.
- Raised hesitation-detection F1 from 0.70 to 0.80 on held sounds from unheard synthetic voices, by training a PyTorch classifier on Whisper encoder features.
- Cut median upload-to-transcript time from 2.09 to 0.29 seconds on repeated clips, by caching transcripts in Redis by content hash, load-tested with k6.
- Finished 8 queued exports 1.7x faster, 673 to 393 seconds, by autoscaling 1-CPU Redis queue workers from 0 to 4 on Kubernetes with KEDA.
- Matched single-pass export quality above 35 dB PSNR across split renders, by encoding video parts on separate queue workers and joining them without re-encoding.
- Cleared 13 Semgrep findings and 4 dependency advisories, 1 critical, by upgrading packages, fixing flagged code and adding security headers to the FastAPI backend.
- Reduced 3 identical language-model requests to 1 provider call in tests, by adding a 256-entry LRU cache keyed on model, prompt and content.
- Ran backend, voice-server, web and 3 Playwright browser checks on every pull request, by writing a 4-job GitHub Actions pipeline.
- Added 28 pytest cases, taking the suite from 219 to 247, covering queued and split exports, both caches, search and command suggestions.

**What these numbers don't show**

- **Search and commands:** the test sentences and requests were written by one author, not collected from users. "Offered" means a suggestion the person still has to accept. 8 of 45 got a wrong one, and 3 of 10 impossible requests got one.
- **Hesitations:** the F1 is for judging one held sound. End to end the app finds the same 48% of hesitations as before. All audio is synthesized, so the classifier is off by default.
- **Transcript cache:** the test uploads 3 clips 30 times, so its 90% hit rate is built in.
- **Kubernetes and split export:** the 1.7x is against a worker capped at 1 CPU. On one machine an uncapped ffmpeg already uses every core: a split export was slower (21.1 s against 14.5 s), and workers on separate machines haven't been tried.
- **Security:** 2 of the 13 Semgrep findings were marked false positives, and one Pillow advisory has no fixed release.
- **Model cache:** no paid calls were made, so no cost or latency saving was measured.
- **Not run:** GPU encoding (`CUT_VIDEO_ENCODER=h264_nvenc`) has never run on a GPU.

## Repo layout

| Folder | What it is |
|---|---|
| [`web/`](web) | Next.js: landing page (`/`) and studio (`/studio`). The preview is driven by the edit list (no re-render per edit), with a word-level transcript, timeline with cut seams, Edited/Original switch, history, command bar and local mic. |
| [`backend/`](backend) | FastAPI: projects, edit list with undo/redo and history, local transcription, silence detection, the intent parser, ffmpeg export with ffprobe verification. |
| [`voiceos-integration/`](voiceos-integration) | Optional VoiceOS integration: manifest and MCP server (`bun server.ts`), transcript hook, reminders, `verify.ts`, `validate.ts`, `install-voiceos.ts`. |
| [`ml/`](ml) | Training and scoring for the hesitation classifier. |
| [`bench/`](bench) | The scripts behind the measured numbers. |
| [`deploy/`](deploy) | Kubernetes and KEDA manifests for the export workers. |
| [`scripts/`](scripts) | `dev.ps1` / `dev.sh` start everything (and install or refresh packages and the speech model). |
| [`DESIGN.md`](DESIGN.md) | The design system: tokens, the seam, voice states, keys, accessibility. |

## Quick start

Requirements: Windows or macOS, Python 3.11+, Node 20+, ffmpeg (on Windows the script installs `static-ffmpeg` if ffmpeg isn't on PATH). [Bun](https://bun.sh) and VoiceOS are only needed for the optional VoiceOS integration. No GPU is needed.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\dev.ps1    # Windows
scripts/dev.sh                                              # macOS / Linux
```

The first run installs the backend packages and downloads the speech model. Later runs start in seconds. The script reinstalls when `requirements.txt` changes. It stops an older Cut! left on ports 8000/3000, and reports anything else holding them without stopping it. Then open **http://localhost:3000/studio**, drop in a video (or say the sentence above) and go.

**Backboard.io, opt-in with a key.** Put `BACKBOARD_API_KEY=…` in `backend/.env` (copy `backend/.env.example`) and Backboard answers the language requests: "remove the part about …", "start with the part where …", punchlines, the post writer and the opening line of a short. It also keeps your editing-style memory. Those requests send the transcript text to Backboard. Transcription stays on your computer (`CUT_TRANSCRIBER=local`), because clean cuts need its exact word timings. Without a key, keyword matching answers and nothing leaves your machine. `GET /api/health` reports which one is answering (`"llm": "backboard"` or `"local"`). If Backboard can't be reached, the local matcher answers instead.

## Connect VoiceOS

Cut! only works by voice once VoiceOS runs **this repo's** `voiceos-integration/` folder.

**If your VoiceOS has Apps → Custom → Install from folder** (the docs put it under *Settings → Agent Mode → Integrations*): pick `voiceos-integration/`, approve the consent sheet, done.

**VoiceOS 0.1.43 on Windows has no install button.** Its install and reload code is still there; the only ways in are the *Build anything* builder and the **Try again** button an app shows after it fails to start (that button is VoiceOS's reload-from-disk). So:

1. Start Cut! (`scripts\dev.ps1`) and check `http://localhost:8000/api/health`.
2. In VoiceOS: **Apps → Custom → Build anything → Create**, type “one tool named ping that replies pong”, wait for the build, **Save & close**. This makes a folder in `%APPDATA%\VoiceOS\custom-mcps\`.
3. `cd voiceos-integration && bun install && bun install-voiceos.ts` turns that app into Cut!. It keeps VoiceOS's id and launcher, copies Cut!'s code, records where this repo is, installs packages, and leaves a one-time marker because the manifest changed.
4. In **My Apps**, switch the app off and on. It fails to start once on purpose; open it and click **Try again**. VoiceOS re-reads the folder and the app becomes **Cut!** with all its tools, hooks and voice shortcuts.
5. On its page, make sure **Transcript access** is on.

After any later change, run `bun install-voiceos.ts` again and repeat step 4 (if the manifest didn't change, off-and-on is enough). **Never click Edit or Auto-fix on the app in VoiceOS**: they regenerate the folder from the builder's copy.

**Check it's connected**

| Check | Good result |
|---|---|
| `curl http://localhost:8000/api/health` | `"editor_connected": true` once the studio tab is open |
| VoiceOS log (`%APPDATA%\VoiceOS\logs\main.log`; search `custom MCP tool`) | `Executing custom MCP tool: <id>/make_short`, not `voiceos_native_action_control_playback` |
| `cd voiceos-integration && bun verify.ts` | All checks passed (add `--live` against the running backend) |
| The studio's Activity list | A line per request, marked “via VoiceOS”, with the measured seconds |

**Notes that save time**

- *“Action” played music instead of the video?* That's VoiceOS's own *Control music* action answering because Cut! wasn't loaded, or the browser wasn't in front. Cut! no longer has voice shortcuts for play or pause: the space bar is faster.
- *Don't use the SDK commands from the VoiceOS docs.* `bunx @voiceos/integration-sdk …` returns 404 on npm. This repo's `validate.ts` / `verify.ts` replace it.
- *Hook payloads* arrive as `{ "payload_json": "<json>" }` (confirmed in VoiceOS 0.1.43's source); the server also accepts a bare object.

## What you can say

These phrasings are covered by `backend/tests/test_intent.py`. The studio and landing page list the same ones.

| You say | What happens |
|---|---|
| “Clean up my latest recording, remove the pauses and filler words, add captions and export it.” | Open your newest recording → remove filler words, including the ones the speech model missed → shorten pauses to a natural length → word-by-word captions → export in the original frame → ffprobe check. One undo step. |
| “Open my latest recording, remove the pauses and filler words, make the pacing natural, smooth out the cuts, add captions with yellow highlights, preserve the original resolution and export the finished video.” | All of the above in one plan, with alternating framing at the cuts and yellow word highlights. |
| “Open Cut, import my latest video from Downloads, remove pauses and filler words, smooth the cuts and add yellow captions.” | Open the newest finished video in Downloads → clean-up → smooth cuts → captions with the spoken word in yellow. No export: the edit is ready to play in the studio. “Open Cut,” “In Cut,” or “Use Cut to” in front of any request is fine. |
| “Remove the long pauses.” · “Remove my ums and uhs.” | Only pauses, or only filler words. “Like”, “so” and “you know” are never cut. |
| “Remove the part where I introduce myself.” | Cuts the sentence that matches (keyword matching, locally). |
| “Start with the part where I explain the trick.” | Moves that sentence to the start. |
| “Make the cuts less aggressive and keep the natural pauses.” · “Make the pacing more natural.” · “Don't cut it so aggressively.” | Re-runs the clean-up keeping every pause 1.4× longer (again for more). “Tighter pacing” goes the other way. |
| “Make the video more energetic.” · “Use relaxed pacing.” · “Make the pacing natural.” | A clean-up in the **fast** (pauses × 0.6), **relaxed** (× 1.5) or **natural** style. |
| “Make the cuts smoother.” · “Use hard cuts.” · “Make it look professionally edited.” | Smooth: alternate the framing (full, then 8% tighter) at each cut so it reads as a change of shot. Professionally edited = natural pacing + smooth cuts. |
| “Add yellow captions.” · “Add captions with a yellow highlight.” · “Add captions with yellow text.” | Word-by-word captions. A colour said with captions colours the word being spoken (white words, yellow current word); “yellow text” colours all the words. |
| “Change the captions to yellow and export again.” · “Make the captions less distracting.” | Restyle captions, re-export. |
| “Make it vertical.” · “Undo that last change.” | Reframe 9:16 · undo. |
| “Cut at 22 seconds.” · “Go to 1:15.” | Exact times are absolute (the edited timeline). |

Keyboard: Space plays, Ctrl+Z / Ctrl+Shift+Z undo and redo, **B** switches Edited/Original, `/` focuses the command bar, and holding **V** talks.

### How the clean-up decides what to cut

- **Filler words.** Whisper often leaves hesitations out of its transcript, or folds them into the next word ("my name is, uhhh, Sam" came back as "Sam" spanning both). After transcribing, `cut/fillers.py` looks for sounds held steady and voiced for 0.25 s or more. It asks the same local model what each one says on its own, and only a pure "uh/um/hmm" becomes a filler. Words are never deleted or renamed by this step.
- **Pauses** (`cut/pacing.py`) are found in the audio, not from word timings. Each is shortened to a length that depends on where it falls: about 0.4 s between sentences, 0.26 s at a comma or a removed hesitation, and 0.16 s between words, scaled by the style. That length is the pause as heard: the quiet margin kept next to each word counts towards it. A hesitation and the pause around it go in one cut. A trim that would save under 0.25 s isn't worth a visible jump, so it's skipped. Voiced sound outside a hesitation is never cut.
- **Which "latest" video.**
  - "My latest recording" or "my latest video" is the newest clip in your Videos, Desktop, Pictures/Camera Roll or OneDrive folders, or the last one you dropped into the studio. Downloads only counts when nothing else exists, since it mostly holds other people's files.
  - "From Downloads", "the video I just downloaded", "my latest download": the newest finished video in Downloads (and one level of subfolders), by when it arrived there. Half-downloaded files are skipped. On Windows, Downloads is found where Windows says it is, even if it was moved.
  - Naming a folder ("from my Desktop", "from my Videos folder") looks only there, whatever `CUT_LIBRARY_DIRS` says.
  - "The latest clip I imported": the newest clip Cut! already has. "The current video" or "this video": the one that's open.
  - Anything can still be opened by name or from "show my videos".
- **Exports** are named after the recording, for example `MyTake-edit-20261130-120103.mp4` or `MyTake-tiktok-….mp4`. Each one shows measured progress while it renders, can be stopped, and is listed only after ffprobe has checked it.

### Quality checks on real speech

`backend/quality/` holds the regression tools. They take media paths from a manifest, and media never goes in the repo.

- `python -m quality.fillers_eval manifest.json`: recall, precision and speech damage for filler detection. It uses real recordings with marked hesitations, plus real hesitations spliced into clean real speech at known places.
- `python -m quality.pacing_eval take.mp4 …`: jump cuts, seconds removed, pauses left, and voiced audio cut, comparing the old rules with each pacing style.

## VoiceOS runs the studio

VoiceOS is the orchestrator: its agent can start the app, find footage, read the video and plan edits.

| You say | Tool | What happens |
|---|---|---|
| “Open Cut.” · “Shut Cut down.” | `studio` | Starts the backend and web app on this Mac and opens the studio (a busy port 3000 moves to 3100) |
| “Show my videos.” | `list_videos` | Numbered picker: Movies, Downloads, Desktop, `samples/`, iCloud Drive and other synced cloud folders |
| “Open number two.” · “Open the interview clip.” | `open_video` | Loads it; reopening keeps earlier edits |
| “Edit this link: …” | `open_url` | Downloads a direct, Dropbox or Google Drive link (confirmation card; no YouTube) |
| “What do I say in this video?” · “Cut the boring parts.” | `get_transcript` → `keep_sentences` | The agent reads numbered sentences, then trims (confirmation card) |
| “Remove the intro.” | `remove_range` | Start and end times, editable on the card |
| “Select sentence three.” · “Next sentence.” · “Point at the word free.” | `focus` | Spotlight in the editor; “this” now means it |
| “Edit this for me.” · “Give me a 30 second short.” | `autopilot` | Dead air out, best line first with a punch-in, captions, 9:16. One undo reverts it all |
| “Show me the export.” | `show_export` | Reveals or plays the latest render |

**Pointing.** VoiceOS gives integrations no cursor or screen context, so Cut! tracks it: the mouse over the transcript, timeline or captions, and the voice focus. Whichever pointed last wins.

**Connect and check:** `cd voiceos-integration && bun connect.ts` (add `--reveal` to show the folder in Finder). It also prints a config for other MCP clients.

**Settings** (VoiceOS → Configure): backend URL, project folder (only if the integration folder was moved), editor address. `CUT_LIBRARY_DIRS` in `backend/.env` replaces the folders that are searched. Logs for processes started by voice are in `~/.cut-studio/`.

**Safety.** Voice can only open videos found in those folders. Links must be public http(s) addresses. Video names, and the open video's transcript, are shared with VoiceOS's agent.

## Design

See [DESIGN.md](DESIGN.md). It's a colour grade: teal shadows and warm highlights. **Cyan is what you said; amber is what Cut! did.** The signature mark is the amber seam: on the timeline wherever two parts of the recording were joined, struck through in the transcript, and the current step in History. Every number shown is measured on this computer: transcription seconds, per-step seconds, the export check. There are no modeled “time saved” estimates.

## How the hard parts work

**The “here” problem.** A spoken command reaches the backend ~1 s after you meant it. Short commands are caught by the VoiceOS **`transcript` hook**, which runs before the agent and knows `audioDurationMs`; the backend subtracts that (plus a small overhead) from the live playhead and **snaps to the nearest gap between words** (±0.6 s). Commands that go through the agent use a configurable latency (⚙ in the editor, default 1200 ms). “Earlier” / “later” fixes the rest.

**Instant preview.** The edit list (in source time) compiles to a *plan*: ordered source pieces, each with a rate and zoom, plus caption events in output time. The browser plays the plan directly — seeking across cuts and the hook, `playbackRate` for slow-mo, CSS transforms for zoom, HTML captions. ffmpeg only runs on export, from the same plan, so what you see is what you export.

**Export.** One ffmpeg filter graph: trim → crop (aspect + zoom) → scale → retime per piece → concat; captions are rendered with Pillow as transparent PNGs and overlaid (works with stock Homebrew ffmpeg, no libass needed).

**Point-and-speak.** The editor sends what the mouse is over (word, caption, clip) over the WebSocket; “this” resolves to it.

## Transcription

- **Default, `CUT_TRANSCRIBER=local`:** faster-whisper `base.en`, int8, CPU. It runs with word timestamps and voice-activity filtering, so it doesn't invent words in long pauses. A prompt written with disfluencies makes Whisper keep “um” and “uh”, which it otherwise tends to drop.
- **Timing refinement:** word timings are refined against detected silence. A word lying entirely inside a silence is dropped as invented.
- **Model:** `CUT_LOCAL_WHISPER_MODEL` picks another size (`small.en` is more accurate, about 485 MB, and slower). `CUT_MODEL_DIR` moves the model folder.
- **Cloud transcription (optional):** `CUT_TRANSCRIBER=backboard` / `openai` send the extracted audio to that service. A cloud provider falls back to local if it fails, never the other way round.
- **`none`:** transcription is off. Pauses can still be removed; filler words, captions and “the part about …” need a transcript.

Measured in development on a 4-vCPU Linux container (not yet on a Windows laptop), with a synthetic voice:
- **Footage:** a 20 s take transcribed in about 4 s, including loading the model.
- **Spoken commands:** 2–7 s commands transcribed in 0.9–1.1 s.
- **Whole demo request:** open, transcribe, clean up, captions and export ran in 8.5–9 s.

### Diagnostics

`backend/logs/cut.log` (on your computer only, never served, file names only) records each request: what was heard and from where (typed, mic, VoiceOS), how it was read, any part that wasn't understood, the job id, which video was opened, each step's state and how the job ended, or why it was refused or failed.

## Tests

```bash
cd backend && .venv/bin/python -m pytest -q          # parser, timeline math, compound requests, mic path, export verification (real ffmpeg)
cd voiceos-integration && bun test && bun verify.ts   # fast-path parser; MCP smoke test vs mock backend
cd voiceos-integration && bun verify.ts --live        # same, against the running backend with a clip loaded
cd voiceos-integration && bun validate.ts             # manifest rules from the VoiceOS manifest reference
cd web && npx tsc --noEmit && npx next build
cd web && CUT_PYTHON="$PWD/../backend/.venv/bin/python" npm run e2e   # browser tests; ports 8000 and 3000 must be free
```

GitHub Actions runs the backend, VoiceOS, web and browser checks on every pull request.

## Platform notes

- **Windows** is the primary target (developed and run on Windows 11 with VoiceOS 0.1.43). macOS should work with `scripts/dev.sh`; it hasn't been re-tested since the local-first changes.
- **Windows:** use `scripts\dev.ps1`. If ffmpeg isn't on PATH, `pip install static-ffmpeg` (the backend finds it automatically) or set `FFMPEG` / `FFPROBE` in `backend/.env`. Export buttons use Explorer instead of Finder. `make_sample.sh` is macOS-only (it uses `say`).
- `tools/list` returns 38 tools: the 36 manifest tools plus the two hidden `voiceos_hook_*` hook tools.

## Security and abuse protection

The backend spends your Backboard credits, writes to disk and runs ffmpeg, so it treats every caller as untrusted. Code: `backend/cut/guard.py`, tests: `backend/tests/test_guard.py`.

| Layer | What it does |
| --- | --- |
| Host + Origin allow-list | Other websites and DNS rebinding can't reach the API (HTTP or WebSocket). |
| Rate limits | Per client, per minute: 600 requests, and 12 for uploads / imports / exports / URL downloads. Over the limit gets `429`. |
| Size caps | 500 MB per upload, 256 KB for any other body, counted as bytes arrive so chunked requests can't dodge it. Uploads are streamed to disk. |
| Import only from library folders | `/api/import` opens files only from Movies, Videos, Downloads, Desktop and `samples/` (override with `CUT_LIBRARY_DIRS`). |
| Spend caps | Paid transcription: 10 calls/hour, 120 min/day, 30 min per clip. Model calls: 120/hour. Memory writes: 60/hour. Past a cap Cut! falls back to local whisper / keyword search instead of failing. |
| Bounded work | At most 2 clips process at once and 6 wait; more gets `429`. Low disk space gets `507`. WebSockets: 8 at once, 8 KB per message. |
| API token | Optional locally, **required** to expose the API (see below). |
| Hygiene | API docs (`/docs`, `/openapi.json`) are off, keys and the token are scrubbed from errors and logs sent to the UI, `nosniff`, `no-store`, a content security policy, frame blocking and a permissions policy. |

All numbers are env vars; see the bottom of `backend/.env.example`.

**Exposing the API** (tunnel, LAN, deploy): set `CUT_API_TOKEN` (16+ characters) in `backend/.env`, then add the hostnames to `CUT_ALLOWED_HOSTS` and the editor's origin to `CUT_CORS_ORIGINS`. The backend refuses to start with remote hosts and no token. Give the token to the web app as `NEXT_PUBLIC_CUT_API_TOKEN` in `web/.env.local`, and to VoiceOS in the integration's Configure screen (**Cut! API token**). Wrong tokens lock a client out for a minute.

Limits to know about:

- `NEXT_PUBLIC_*` values are readable in the browser, so a token in a public website protects nothing. A public deployment needs real user login in front of the API; the token suits a private setup (your own browser, a tunnel).
- The token travels in the URL for `<video>` and WebSocket requests (browsers can't set headers there), so it can show up in access logs. Use HTTPS and rotate it if logs are shared.
- Spend caps and rate limits live in memory and reset when the backend restarts. Set a spending limit in the Backboard dashboard as the real backstop.

## Notes

- The official `@voiceos/integration-sdk` package isn't on the public npm registry, so the server speaks the documented wire protocol directly (`_voiceos_glance` cards, `voiceos_hook_*` tools with `payload_json`, `voiceos/reminders/trigger` + `voiceos/reminders/action`). If you have the SDK CLI, also run `bunx @voiceos/integration-sdk validate voiceos.integration.json`.
- The integration only acts on editing commands while a browser is frontmost. That check lives in the hook code (`isBrowserInFront` in `voiceos-integration/lib/fastpath.ts`), not in the manifest's `apps` list, because that list takes macOS bundle ids that never match on Windows (VoiceOS reports apps there as e.g. `brave`, `chrome.exe`). The manifest summary says so.
- The backend only answers requests addressed to localhost, and from browsers only the editor on port 3000. Running the web app elsewhere? Set `CUT_CORS_ORIGINS` in `backend/.env`. Imports and uploads accept video files only.
- By default nothing leaves your machine except one-time model downloads. With a Backboard (or OpenAI) key, the transcript text of language requests and your editing commands (for the style memory) go to that provider; extracted audio goes only if you also set `CUT_TRANSCRIBER` to it. If you use VoiceOS, your spoken command is processed by VoiceOS, and video names and the open video's transcript are shared with its agent.

Built for **Terminal X26** — *“Build a web app that integrates VoiceOS.”* MIT license.
