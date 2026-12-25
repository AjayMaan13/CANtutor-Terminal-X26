"""Cut! backend API.

  POST /api/upload            upload a clip (becomes the current project)
  GET  /api/state             everything the web app renders
  POST /api/cmd/{name}        run one command (called by the VoiceOS MCP server)
  POST /api/say               plain words -> validated plan -> run (typed, mic and VoiceOS)
  POST /api/voice             a short recording from the editor's mic, transcribed on this computer
  POST /api/transcribe        transcribe the open clip again (e.g. after installing the speech model)
  POST /api/style/observe     VoiceOS turnComplete receipts (style learning)
  WS   /ws                    live sync: playhead + hover in, state + events out
  GET  /files/...             media, proxies and exports (Range requests supported)
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers
from starlette.websockets import WebSocketClose

from cut import commands as cmds
from cut import config, guard, intent, intent_fallback, library, media, models, orchestrate, progress, style, transcribe  # noqa: F401  (orchestrate adds commands)
from cut.commands import CommandError, Ctx, NothingToDo, live
from cut.project import Project, new_id, store
from cut.timeline import compute_plan, refine_words, sentences

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("cut.api")
# What was heard, how it was read, which video, which job, how it ended: kept on this computer only
# (backend/logs, never served), file names only, no folders.
try:
    from logging.handlers import RotatingFileHandler
    (config.BACKEND_DIR / "logs").mkdir(exist_ok=True)
    _file_log = RotatingFileHandler(config.BACKEND_DIR / "logs" / "cut.log", maxBytes=1_000_000, backupCount=2,
                                    encoding="utf-8")
    _file_log.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger("cut").addHandler(_file_log)
except OSError:
    pass

guard.check_exposure()  # won't start an internet-facing API without a token

@asynccontextmanager
async def lifespan(_app: FastAPI):
    hub.loop = asyncio.get_running_loop()
    current = store.current()
    if current is not None:
        refresh_transcript(current)  # the clip left open by an older Cut!
    yield


class LocalOnly:
    """Refuse HTTP and WebSocket requests that another website could make from the user's browser.

    CORS alone is not enough: it does not cover WebSockets or "simple" POSTs such as file uploads.
    Requests without an Origin header (the VoiceOS server, curl, <video> playback) are allowed.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket") and not self._allowed(Headers(scope=scope)):
            if scope["type"] == "websocket":
                await WebSocketClose(code=1008)(scope, receive, send)
            else:
                await JSONResponse({"ok": False, "error": "Origin or host not allowed."},
                                   status_code=403)(scope, receive, send)
            return
        await self.app(scope, receive, send)

    @staticmethod
    def _allowed(headers: Headers) -> bool:
        try:
            host = urlsplit("//" + headers.get("host", "")).hostname
        except ValueError:
            return False
        origin = headers.get("origin")
        return host in config.ALLOWED_HOSTS and (origin is None or origin in config.CORS_ORIGINS)


app = FastAPI(title="Cut! backend", version="0.1.0", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)  # no public map of the API
# Last added runs first: LocalOnly (host/origin) -> CORS -> Guard (rate limit, token, size caps) -> routes.
app.add_middleware(guard.Guard)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"],
                   allow_headers=["*"])
app.add_middleware(LocalOnly)
app.mount("/files", StaticFiles(directory=str(config.DATA_DIR)), name="files")

runtime = {"latency_ms": config.LATENCY_MS}


# --------------------------------------------------------------------------- websocket hub

class Hub:
    def __init__(self):
        self.sockets: set[WebSocket] = set()
        self.visible: dict[WebSocket, bool] = {}  # is that studio tab on screen? (the page reports it)
        self.loop: asyncio.AbstractEventLoop | None = None

    def visible_count(self) -> int:
        return sum(1 for ws in list(self.sockets) if self.visible.get(ws, True))

    async def send_all(self, msg: dict) -> None:
        dead = []
        text = json.dumps(msg)
        for ws in list(self.sockets):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.sockets.discard(ws)

    def broadcast(self, msg: dict) -> None:
        """Thread-safe: callable from sync endpoints and worker threads."""
        if self.loop is None:
            return
        asyncio.run_coroutine_threadsafe(self.send_all(msg), self.loop)


hub = Hub()


def state_payload(project: Project | None) -> dict:
    if project is None:
        return {"type": "state", "project": None, "styles": sorted(style.list_styles().keys()),
                "config": _config_payload()}
    meta = project.meta
    el = project.editlist
    plan = compute_plan(el, project.words) if el else None
    media_rel = project.media_path.relative_to(config.DATA_DIR).as_posix()
    return {
        "type": "state",
        "project": {
            "id": project.id,
            "filename": meta.get("filename"),
            "status": meta.get("status"),
            "error": meta.get("error"),
            "duration": meta.get("duration"),
            "width": meta.get("width"),
            "height": meta.get("height"),
            "has_audio": meta.get("has_audio"),
            "media_url": f"/files/{media_rel}",
            "proxy_ready": bool(meta.get("proxy")),
        },
        "transcript": {"status": project.transcript.get("status"), "provider": project.transcript.get("provider"),
                       "error": project.transcript.get("error"), "stage": project.transcript.get("stage"),
                       "took": project.transcript.get("took")},
        "words": project.words,
        "sentences": sentences(project.words),
        "silences": project.silences,
        "editlist": el or None,
        "plan": plan,
        "can_undo": project.can_undo,
        "can_redo": project.can_redo,
        "exports": [_public(x) for x in project.exports()],
        "styles": sorted(style.list_styles().keys()),
        "focus": live.focus_target(project.id),
        "history": project.history() if el else None,
        "progress": progress.current(project.id),
        "config": _config_payload(),
    }


def _config_payload() -> dict:
    return {**runtime, "transcribers": transcribe.available_providers(), "speech": models.status(),
            "examples": intent.EXAMPLES}


def push_state(project: Project | None = None) -> None:
    hub.broadcast(state_payload(project or store.current()))


def push_event(message: str, kind: str = "info", ok: bool = True, **extra) -> None:
    hub.broadcast({"type": "event", "message": guard.scrub(message), "kind": kind, "ok": ok,
                   "at": time.time(), **extra})


# Measured progress of transcribing/exporting, straight to the editor (see cut/progress.py).
progress.listener = lambda project_id, info: hub.broadcast({"type": "progress", "project": project_id, "progress": info})


# --------------------------------------------------------------------------- upload + processing

def _process(project: Project) -> None:
    try:
        project.meta["status"] = "probing"
        project.save_meta()
        try:
            info = media.probe(project.source_path)
        except Exception:
            project.source_path.unlink(missing_ok=True)  # not a video: don't keep (or serve) the copy
            raise
        project.meta.update(info)
        project.meta["status"] = "processing"
        project.save_meta()
        project.init_editlist(info["duration"])
        push_state(project)

        proxy_thread = threading.Thread(target=_make_proxy, args=(project,), daemon=True)
        proxy_thread.start()

        if info["has_audio"]:
            audio = media.extract_audio(project.source_path, project.dir / "audio.wav")
            project.silences = media.detect_silences(audio)
            project.save_silences()
            push_state(project)
            _transcribe_project(project, audio)
        else:
            project.transcript = {"status": "unavailable", "words": [], "provider": None, "error": "No audio track."}
            project.save_transcript()

        proxy_thread.join()
        project.meta["status"] = "ready"
        project.save_meta()
        push_state(project)
        t = project.transcript
        if t["status"] == "done":
            where = "on this computer" if t["provider"] == "local" else f"via {t['provider']}"
            push_event(f"Ready · {len(t['words'])} words transcribed {where} in {t.get('took', 0):.1f}s", "ready")
        else:
            push_event("Ready · no transcript (cuts snap to pauses). " + (t.get("error") or ""), "ready")
    except Exception as exc:
        log.exception("processing failed")
        project.meta["status"] = "error"
        project.meta["error"] = guard.scrub(str(exc))
        project.save_meta()
        push_state(project)
        push_event(f"Processing failed: {exc}", "error", ok=False)


def _exact_audio(project: Project) -> Path:
    """audio.wav, made from the source if this project only has the older audio.mp3."""
    wav = project.dir / "audio.wav"
    if not wav.exists():
        media.extract_audio(project.source_path, wav)
        project.silences = media.detect_silences(wav)
        project.save_silences()
    return wav


def refresh_transcript(project: Project) -> bool:
    """Projects transcribed by an older Cut! are transcribed again when opened, so they get the
    current filler detection and exact timing. Edits are kept; the clean-up can be re-run."""
    t = project.transcript
    if t.get("status") != "done" or t.get("provider") != "local" or t.get("version", 1) >= transcribe.VERSION \
            or not project.meta.get("has_audio") or config.TRANSCRIBER != "local":
        return False

    def run():
        _transcribe_project(project, _exact_audio(project))
        push_state(project)
        push_event("Transcribed again with the newer filler-word detection", "ready")

    threading.Thread(target=run, daemon=True).start()
    return True


def _transcribe_project(project: Project, audio: Path) -> None:
    """Transcribe on this computer, saying honestly what's happening (first run downloads the model)."""
    local = "local" in transcribe.available_providers() and config.TRANSCRIBER == "local"
    stage = "Transcribing on this computer"
    if local and not models.ready():
        stage = f"Downloading the speech model once (about {models.status()['download_mb']} MB)"
    project.transcript = {"status": "running", "words": [], "provider": None, "stage": stage}
    project.save_transcript()
    push_state(project)
    started = time.monotonic()
    tracker = progress.Tracker(project.id, "transcribe", stage)
    first = [True]

    def report(done, label=None):
        if first[0] and done is not None:  # the model is loaded and decoding: say so
            first[0] = False
            label = label or "Transcribing on this computer"
        tracker.update(done, label)

    try:
        with tracker:
            words, provider = transcribe.transcribe(audio, report, duration=project.meta.get("duration"))
        words = refine_words(words, project.silences)
        if provider == "none":
            project.transcript = {"status": "off", "words": [], "provider": None,
                                  "error": "Transcription is turned off (CUT_TRANSCRIBER=none)."}
        else:  # "unavailable" from a real engine means it heard no speech
            project.transcript = {"status": "done" if words else "unavailable", "words": words,
                                  "provider": provider, "took": round(time.monotonic() - started, 1),
                                  "version": transcribe.VERSION}
    except transcribe.TranscriptionError as exc:
        project.transcript = {"status": "failed", "words": [], "provider": None, "error": guard.scrub(str(exc))}
    project.save_transcript()


def _make_proxy(project: Project) -> None:
    try:
        media.make_proxy(project.source_path, project.dir / "proxy.mp4")
        project.meta["proxy"] = "proxy.mp4"
        project.save_meta()
        push_state(project)
    except Exception as exc:
        log.warning("proxy failed, playing the original: %s", exc)


# Clips are processed (ffmpeg, whisper) a couple at a time. Anything beyond that waits in line, and
# the HTTP endpoints stop accepting new clips once the line is long, so nobody can pile up work.
_slots = threading.BoundedSemaphore(max(1, config.PROCESSING_SLOTS))
_pending = 0
_pending_lock = threading.Lock()


def _run_job(project: Project) -> None:
    global _pending
    try:
        with _slots:
            _process(project)
    finally:
        with _pending_lock:
            _pending -= 1


def _process_in_background(project: Project) -> None:
    global _pending
    with _pending_lock:
        _pending += 1
    threading.Thread(target=_run_job, args=(project,), daemon=True).start()


library.start_processing = _process_in_background
library.on_reopen = refresh_transcript


def _check_capacity() -> None:
    if _pending >= config.MAX_PENDING_JOBS:
        raise HTTPException(429, "Still processing other clips. Try again in a minute.")
    if library.free_space_mb() < config.MIN_FREE_MB:
        raise HTTPException(507, "Not enough free disk space for another clip.")


def _require_video_name(name: str) -> None:
    if Path(name).suffix.lower() not in config.VIDEO_EXTENSIONS:
        raise HTTPException(400, "That isn't a supported video file. Use MP4 or MOV.")


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    _check_capacity()
    if not file.filename:
        raise HTTPException(400, "No file.")
    _require_video_name(file.filename)
    # Starlette has already spooled the body to a temp file (and the Guard middleware capped its
    # size), so copy it straight to disk instead of holding the whole clip in memory.
    file.file.seek(0, 2)
    size = file.file.tell()
    file.file.seek(0)
    if size == 0:
        raise HTTPException(400, "Empty file.")
    if size > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"That file is over the {config.MAX_UPLOAD_MB:g} MB upload limit.")
    project = Project.create(file.filename, fileobj=file.file)
    store.add(project)
    _process_in_background(project)
    push_event(f"Uploaded {file.filename}. Processing…", "upload")
    return {"ok": True, "id": project.id}


def _import_file(path: Path) -> dict:
    """Copy a video that is already on disk into a new project. The caller decides if the path is allowed."""
    if not path.is_file():
        raise HTTPException(400, f"No file at {path.name}")
    _require_video_name(path.name)
    try:
        media.probe(path)  # check before copying anything into the served data folder
    except Exception as exc:
        raise HTTPException(400, f"Couldn't read {path.name} as a video.") from exc
    _check_capacity()
    project = Project.create(path.name, src_path=path)
    # Remember where it came from, so "open my latest recording" reopens this project with its edits.
    project.meta.update(origin=str(path.resolve()), origin_bytes=path.stat().st_size)
    project.save_meta()
    store.add(project)
    _process_in_background(project)
    push_event(f"Imported {path.name}. Processing…", "upload")
    return {"ok": True, "id": project.id}


@app.post("/api/import")
def import_path(body: dict = Body(...)):
    """Load a clip that is already on disk (e.g. found by VoiceOS in Finder).

    Only files inside the library folders (Movies, Downloads, Desktop, samples/, cloud folders, or
    CUT_LIBRARY_DIRS) are accepted, so the API can't be used to read videos from anywhere else.
    """
    path = Path(str(body.get("path", ""))).expanduser()
    if not path.is_file():
        raise HTTPException(400, f"No file at {path.name}")
    _require_video_name(path.name)
    if not library.in_library(path):
        raise HTTPException(403, "That file isn't in a folder Cut! opens videos from. "
                                 "Add its folder to CUT_LIBRARY_DIRS in backend/.env.")
    return _import_file(path)


SAMPLE_CLIP = config.BACKEND_DIR.parent / "samples" / "demo.mp4"


@app.post("/api/sample")
def load_sample():
    """One-click demo: load samples/demo.mp4, generating it first on macOS if needed."""
    if not SAMPLE_CLIP.is_file():
        script = config.BACKEND_DIR.parent / "scripts" / "make_sample.sh"
        if sys.platform == "darwin" and script.is_file():
            proc = subprocess.run(["/bin/bash", str(script)], capture_output=True, text=True, timeout=180)
            if proc.returncode != 0 or not SAMPLE_CLIP.is_file():
                raise HTTPException(500, "Couldn't generate the sample clip. Drop in your own video instead.")
        else:
            raise HTTPException(404, "No sample clip on this machine. Drop in your own video instead.")
    return _import_file(SAMPLE_CLIP)  # a fixed path inside the repo, so it skips the library-folder check


@app.get("/api/state")
def get_state():
    return state_payload(store.current())


@app.get("/api/projects")
def list_projects():
    out = []
    for meta_path in sorted(config.DATA_DIR.glob("*/meta.json"), reverse=True):
        try:
            meta = json.loads(meta_path.read_text())
            out.append({k: meta.get(k) for k in ("id", "filename", "duration", "status", "created")})
        except json.JSONDecodeError:
            continue
    cur = store.current()
    return {"projects": out, "current": cur.id if cur else None}


@app.post("/api/projects/{pid}/select")
def select_project(pid: str):
    proj = store.get(pid)
    if proj is None:
        raise HTTPException(404, "No such project.")
    store.set_current(pid)
    push_state(proj)
    return {"ok": True}


@app.get("/api/health")
def health():
    cur = store.current()
    return {"ok": True, "project": cur.id if cur else None, "editor_connected": live.clients > 0,
            "editor_visible": hub.visible_count() > 0, "llm": config.LLM,
            "transcribers": transcribe.available_providers(), "speech": models.status()}


@app.get("/api/config")
def get_config():
    return runtime


@app.post("/api/config")
def set_config(body: dict = Body(...)):
    if "latency_ms" in body:
        runtime["latency_ms"] = max(0, min(5000, int(body["latency_ms"])))
        config.LATENCY_MS = runtime["latency_ms"]
    push_state()
    return runtime


# --------------------------------------------------------------------------- commands

@app.post("/api/cmd/{name}")
def run_command(name: str, body: dict | None = Body(default=None)):
    fn = cmds.COMMANDS.get(name)
    if fn is None:
        raise HTTPException(404, f"Unknown command '{name}'.")
    body = body or {}
    args = body.get("args", {k: v for k, v in body.items() if k not in ("latency_ms", "source")}) or {}
    source = str(body.get("source", "tool"))
    latency = body.get("latency_ms")
    if latency is None and source == "web":
        latency = 0  # typed in the editor: no speech or agent delay to compensate for
    ctx = Ctx(source=source, latency_ms=latency)
    project = store.current()
    started = time.monotonic()
    if name == "export":
        push_event(f"Exporting for {args.get('platforms') or args.get('platform') or 'tiktok'}…", "export_started")
    if name == "make_short":
        push_event("Making your short: cleaning up, picking the hook, captions, export…", "make_short_started")
    try:
        out = fn(project, args, ctx)
    except CommandError as exc:
        push_event(str(exc), name, ok=False)
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except (ValueError, TypeError, media.MediaError) as exc:
        push_event(str(exc), name, ok=False)
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:  # unexpected: still give the user a sentence
        log.exception("command %s failed", name)
        push_event(f"{name} failed: {exc}", name, ok=False)
        return JSONResponse({"ok": False, "error": guard.scrub(f"{name} failed: {exc}")}, status_code=500)
    took = round(time.monotonic() - started, 2)
    push_state()  # the command may have switched projects
    extra = _extras(out)
    push_event(out.get("message", name), name, ok=True, source=ctx.source, took=took, **extra)
    return {"ok": True, "result": out.get("result", {}), "card": out.get("card", []),
            "message": out.get("message", ""), "took": took}


def _public(info: dict) -> dict:
    """An export as the browser may see it: no file-system paths (the VoiceOS server gets those directly)."""
    return {k: v for k, v in info.items() if k != "path"}


def _extras(out: dict) -> dict:
    """The parts of a command's output the editor acts on (seek, exports, ...)."""
    extra: dict = {}
    if out.get("seek") is not None:
        extra["seek"] = out["seek"]
    if out.get("seek_out") is not None:
        extra["seek_out"] = out["seek_out"]
    if out.get("export"):
        extra["export"] = _public(out["export"])
    if out.get("exports"):
        extra["exports"] = [_public(x) for x in out["exports"]]
    if out.get("post"):
        extra["post"] = out["post"]
    if out.get("control"):
        extra["control"] = out["control"]
    if out.get("library"):
        extra["library"] = out["library"]
    if out.get("opened"):
        extra["opened"] = True
    return extra


# --------------------------------------------------------------------------- plain words: typed, mic, VoiceOS

def _not_understood(plan: intent.Plan, text: str) -> str:
    hint = f" Try “{intent.EXAMPLES[1]}”, or pick one from What you can say."
    if plan.steps and plan.unknown:
        return (f"I can do: {plan.describe().lower()}. I didn't understand “{'”, “'.join(plan.unknown)}”, "
                "so I haven't changed anything. Say it again without that part, or ask for it on its own.")
    return f"I didn't understand “{text.strip().rstrip('.')}”. Nothing was changed.{hint}"


@app.post("/api/export/cancel")
def cancel_export():
    """Stop the export that's running (if any). The partial file is deleted, nothing half-made is listed."""
    project = store.current()
    if project is None or not progress.cancel(project.id):
        return JSONResponse({"ok": False, "error": "No export is running."}, status_code=409)
    return {"ok": True}


def _suggestion(text: str) -> str | None:
    """With CUT_INTENT_FALLBACK=1, what an unrecognised request might have meant. Never runs it."""
    if not config.INTENT_FALLBACK or not text:
        return None
    try:
        command = intent_fallback.suggest(text)
    except Exception as exc:
        log.warning("intent fallback unavailable (%s)", type(exc).__name__)
        return None
    return command if command and intent.parse(command).ok else None


@app.post("/api/say")
def say(body: dict = Body(...)):
    """Run what the user asked for, in their words. Compound requests are one undo step."""
    text = str(body.get("text", "")).strip()[:500]
    source = str(body.get("source", "typed"))[:16]
    plan = intent.parse(text)
    log.info("[say] from %s: “%s” → %s%s", source, text, "; ".join(f"{s.name} {s.args}" for s in plan.steps) or "nothing",
             f" · not understood: {plan.unknown}" if plan.unknown else "")
    if body.get("dry_run"):  # the VoiceOS hook asks first, so it only claims what Cut! understands
        return {"ok": plan.ok, "heard": text, "plan": [s.label for s in plan.steps], "unknown": plan.unknown,
                "compound": plan.compound}
    if not plan.ok:
        msg = _not_understood(plan, text)
        suggestion = None if plan.steps or source == "hook" else _suggestion(text)
        if suggestion:
            msg += f" Did you mean “{suggestion}”?"
        log.info("[say] rejected: %s", msg)
        if source != "hook":  # the hook hands what Cut! can't do to the VoiceOS agent instead
            push_event(msg, "say", ok=False, heard=text, source=source)
        return JSONResponse({"ok": False, "heard": text, "error": msg, "understood": [s.label for s in plan.steps],
                             "unknown": plan.unknown, "suggestion": suggestion}, status_code=400)
    # A sentence can export or download too, so it counts against the same limit as those routes.
    if any(s.name in guard.HEAVY_COMMANDS for s in plan.steps) \
            and not guard.limiter.hit("heavy:say", config.RATE_LIMIT_HEAVY_PER_MIN, 60):
        return JSONResponse({"ok": False, "heard": text, "error": "Too many exports or downloads. Wait a minute."},
                            status_code=429)
    if not plan.compound:
        step = plan.steps[0]
        res = run_command(step.name, {"args": step.args, "source": source, "latency_ms": body.get("latency_ms")})
        if isinstance(res, dict):
            res["heard"] = text
        return res
    job = _new_job(plan, text, source)
    if body.get("wait") is False:  # VoiceOS: answer as soon as the job really exists; it follows /api/jobs/<id>
        threading.Thread(target=_run_plan, args=(plan, source, text, job), daemon=True).start()
        return {"ok": True, "started": True, "job_id": job["id"], "heard": text, "plan": [s.label for s in plan.steps],
                "compound": True}
    result = _run_plan(plan, source, text, job)
    return result if result.get("ok") else JSONResponse(result, status_code=400)


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str, request: Request):
    """A job started by /api/say: its steps as they really happen, then how it ended."""
    entry = _jobs.get(job_id)
    if entry is None:
        raise HTTPException(404, "No such job.")
    outcome = entry.get("outcome")
    if outcome and request.headers.get("origin"):  # a browser: no file-system paths (as everywhere else)
        result = {k: v for k, v in (outcome.get("result") or {}).items() if k != "path"}
        outcome = {**outcome, "result": {**result, "exports": [_public(e) for e in result.get("exports", [])]}}
    return {"ok": True, "job": entry["job"], **({"outcome": outcome} if outcome else {})}


_plan_lock = threading.Lock()
_jobs: dict[str, dict] = {}  # recent jobs, newest last: {"job": ..., "outcome": the HTTP answer once finished}


def _new_job(plan: intent.Plan, heard: str, source: str) -> dict:
    job = {"id": new_id(), "heard": heard, "source": source, "state": "queued", "video": None,
           "steps": [{"label": s.label, "state": "pending", "message": "", "took": None} for s in plan.steps]}
    _jobs[job["id"]] = {"job": job}
    while len(_jobs) > 30:
        _jobs.pop(next(iter(_jobs)))
    log.info("[job %s] created for “%s” (%s): %s", job["id"], heard, source, " → ".join(s.label for s in plan.steps))
    return job


def _run_plan(plan: intent.Plan, source: str, heard: str, job: dict | None = None) -> dict:
    """Open → edits (one undo step) → export, reporting each step as it really happens."""
    job = job or _new_job(plan, heard, source)
    with _plan_lock:
        result = _run_plan_locked(plan, source, heard, job)
    entry = _jobs.get(job["id"])
    if entry is not None:
        entry["outcome"] = {k: v for k, v in result.items() if k != "job"}
    return result


def _run_plan_locked(plan: intent.Plan, source: str, heard: str, job: dict) -> dict:
    ctx = Ctx(source=source, latency_ms=0)
    job["state"] = "running"
    started = time.monotonic()

    def mark(i: int, state: str, message: str = "", took: float | None = None) -> None:
        job["steps"][i].update(state=state, message=message, took=took)
        log.info("[job %s] %s: %s%s", job["id"], job["steps"][i]["label"], state, f" · {message}" if message else "")
        hub.broadcast({"type": "job", "job": job})

    hub.broadcast({"type": "job", "job": job})
    steps = plan.steps
    project = store.current()
    i = 0
    extra: dict = {}
    files: list[dict] = []  # with file paths: only in the HTTP answer (the local VoiceOS server opens them)
    try:
        if steps[0].name == "open_video":
            t0 = time.monotonic()
            mark(0, "running")
            out = cmds.COMMANDS["open_video"](project, steps[0].args, ctx)
            push_state()
            project = store.current()
            if project is not None and project.meta.get("status") != "ready":
                mark(0, "running", "Reading and transcribing it on this computer")
            project = orchestrate._wait_ready(project)
            job["video"] = project.meta.get("filename") if project else None
            mark(0, "done", out.get("message", ""), round(time.monotonic() - t0, 1))
            i = 1
        elif project is not None:
            job["video"] = project.meta.get("filename")
        edits = [k for k in range(i, len(steps)) if steps[k].name != "export"]
        if edits:
            project = cmds._require(project)
            with project.batch(" + ".join(steps[k].label for k in edits)):
                for k in edits:
                    i = k
                    t0 = time.monotonic()
                    mark(k, "running")
                    try:
                        out = cmds.COMMANDS[steps[k].name](project, steps[k].args, ctx)
                        extra.update(_extras(out))
                        mark(k, "done", out.get("message", ""), round(time.monotonic() - t0, 1))
                    except NothingToDo as exc:
                        mark(k, "skipped", str(exc), round(time.monotonic() - t0, 1))
                    push_state(project)
        for k in range(i, len(steps)):
            if steps[k].name == "export" and job["steps"][k]["state"] == "pending":
                i = k
                t0 = time.monotonic()
                mark(k, "running", "Rendering and checking the file")
                push_event("Exporting…", "export_started")
                out = cmds.COMMANDS["export"](project, steps[k].args, ctx)
                extra.update(_extras(out))
                files = out.get("exports") or []
                mark(k, "done", out.get("message", ""), round(time.monotonic() - t0, 1))
    except (CommandError, ValueError, TypeError, media.MediaError, library.LibraryError) as exc:
        mark(i, "failed", str(exc))
        job["state"] = "failed"
        hub.broadcast({"type": "job", "job": job})
        push_state()
        undone = " Edits from this request were rolled back." if i > 0 and steps[i].name != "export" else ""
        msg = f"{steps[i].label} failed: {exc}{undone}"
        job["error"] = msg
        log.info("[job %s] failed: %s", job["id"], msg)
        push_event(msg, "say", ok=False, source=source, heard=heard)
        return {"ok": False, "heard": heard, "error": msg, "job": job}
    except Exception as exc:  # unexpected: still give the user a sentence
        log.exception("[job %s] failed unexpectedly", job["id"])
        mark(i, "failed", str(exc))
        job["state"] = "failed"
        hub.broadcast({"type": "job", "job": job})
        push_state()
        msg = f"{steps[i].label} failed: {exc}"
        job["error"] = msg
        push_event(msg, "say", ok=False, source=source, heard=heard)
        return {"ok": False, "heard": heard, "error": msg, "job": job}
    took = round(time.monotonic() - started, 1)
    job["state"] = "done"
    job["took"] = took
    hub.broadcast({"type": "job", "job": job})
    push_state()
    done = [s for s in job["steps"] if s["state"] == "done"]
    said = " · ".join(s["message"] or s["label"] for s in done) or "Nothing needed changing"
    msg = said if len(steps) == 1 else f"Done in {took:.1f}s: {said}"
    job["summary"] = msg
    log.info("[job %s] done in %.1fs on %s: %s", job["id"], took, job.get("video"), said)
    extra.pop("seek", None)
    extra["seek_out"] = 0.0
    push_event(msg, "say", ok=True, source=source, took=took, heard=heard, job=job, **extra)
    result: dict = {"steps": [s["label"] for s in done], "exports": extra.get("exports", [])}
    if files and source in ("tool", "hook"):  # make_short's shape, for the VoiceOS "ready" notification
        result.update(path=files[0]["path"], name=files[0]["name"], label=files[0]["label"], bytes=files[0]["bytes"])
    return {"ok": True, "heard": heard, "message": msg, "took": took, "job": job, "result": result}


@app.post("/api/voice")
def voice(file: UploadFile = File(...), stopped_at: float | None = Form(default=None)):
    """Push-to-talk from the editor: the recording is transcribed here, then run like typed text."""
    data = file.file.read(10_000_001)
    if not data:
        raise HTTPException(400, "Empty recording.")
    if len(data) > 10_000_000:
        raise HTTPException(400, "That recording is too long. Keep voice commands under a minute.")
    folder = config.DATA_DIR / "_voice"
    folder.mkdir(exist_ok=True)
    clip_path = folder / f"{new_id()}.webm"
    clip_path.write_bytes(data)
    t0 = time.monotonic()
    try:
        text, onset, length = transcribe.transcribe_command(clip_path)
    except transcribe.TranscriptionError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=503)
    finally:
        clip_path.unlink(missing_ok=True)
    asr = round(time.monotonic() - t0, 2)
    if not text:
        msg = "I didn't hear anything. Hold the mic button (or V) while you speak."
        push_event(msg, "heard", ok=False)
        return JSONResponse({"ok": False, "error": msg, "asr_seconds": asr}, status_code=400)
    push_event(f"Heard “{text}” ({asr:.1f}s on this computer)", "heard", heard=text)
    # "Cut here": count back to when the speech started, not when the request arrived.
    latency = None
    if stopped_at:
        latency = max(0, int(time.time() * 1000 - float(stopped_at) + (length - onset) * 1000))
    res = say({"text": text, "source": "mic", "latency_ms": latency})
    if isinstance(res, dict):
        res["asr_seconds"] = asr
    return res


@app.post("/api/transcribe")
def retranscribe():
    """Transcribe the open clip again (after installing the speech model, or if it failed)."""
    project = store.current()
    if project is None or not project.editlist:
        raise HTTPException(400, "Open a video first.")
    if not project.meta.get("has_audio", True) or not project.audio_path.exists():
        raise HTTPException(400, "This video has no audio track to transcribe.")
    if project.transcript.get("status") == "running":
        return {"ok": True, "running": True}

    def run():
        _transcribe_project(project, _exact_audio(project))
        push_state(project)
        t = project.transcript
        if t["status"] == "done":
            push_event(f"Transcribed {len(t['words'])} words on this computer in {t.get('took', 0):.1f}s", "ready")
        else:
            push_event("Couldn't transcribe: " + (t.get("error") or "no speech found"), "ready", ok=False)

    threading.Thread(target=run, daemon=True).start()
    return {"ok": True, "running": True}


@app.get("/api/context")
def context():
    """A one-line description of the open edit, for the VoiceOS transcript hook's additionalContext."""
    project = store.current()
    if project is None or not project.editlist:
        return {"context": "Cut! (video editor) is running with no video open. Cut! tools can open the user's latest recording."}
    plan = compute_plan(project.editlist, project.words)
    el = project.editlist
    focus = live.focus_target(project.id)
    bits = [f"The Cut! video editor has “{project.meta.get('filename')}” open",
            f"{cmds.fmt(el['duration'])} raw → {cmds.fmt(plan['out_duration'])} edited",
            f"frame {el.get('aspect', 'source')}", f"{len(el['edits'])} edits"]
    if focus:
        bits.append(f"the user is pointing at a {focus.get('kind')}")
    return {"context": "; ".join(bits) + ". Requests about “this video”, “the clip” or “it” refer to this edit: "
                       "use the Cut! tools."}


@app.post("/api/style/observe")
def observe(body: dict = Body(...)):
    res = style.observe(str(body.get("transcript", "")), body.get("tools") or [])
    if res.get("suggestion"):
        push_event(res["suggestion"], "style_suggestion")
    return {"ok": True, **res}


# --------------------------------------------------------------------------- websocket

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    if len(hub.sockets) >= config.MAX_SOCKETS:
        await ws.close(code=1013)  # try again later
        return
    await ws.accept()
    hub.sockets.add(ws)
    live.clients = len(hub.sockets)
    try:
        await ws.send_text(json.dumps(state_payload(store.current())))
        recent = next(reversed(_jobs.values()), None)  # a studio opened mid-request shows that request
        if recent and recent["job"]["state"] in ("queued", "running"):
            await ws.send_text(json.dumps({"type": "job", "job": recent["job"]}))
        while True:
            raw = await ws.receive_text()
            if len(raw) > config.MAX_WS_MESSAGE_BYTES:  # the editor only sends tiny playhead/hover messages
                await ws.close(code=1009)
                return
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "playhead":
                live.playhead = {"src": float(msg.get("src", 0)), "out": float(msg.get("out", 0)),
                                 "playing": bool(msg.get("playing")), "received": time.monotonic()}
            elif kind == "hover":
                live.hover = {"target": msg.get("target"), "received": time.monotonic()}
            elif kind == "ping":
                await ws.send_text(json.dumps({"type": "pong", "t": msg.get("t")}))
            elif kind == "visibility":
                hub.visible[ws] = bool(msg.get("visible"))
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.info("socket closed: %s", exc)
    finally:
        hub.sockets.discard(ws)
        hub.visible.pop(ws, None)
        live.clients = len(hub.sockets)


# --------------------------------------------------------------------------- the editor itself

# Registered last so every API route above wins. Present once `npm run build:ui` has run.
if (config.WEB_DIR / "index.html").is_file():
    app.mount("/", StaticFiles(directory=str(config.WEB_DIR), html=True), name="web")
