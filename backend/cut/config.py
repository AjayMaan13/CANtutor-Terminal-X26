"""Runtime configuration, read from the environment (and backend/.env if present)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")

DATA_DIR = Path(os.environ.get("CUT_DATA_DIR", BACKEND_DIR / "data")).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

def _find_ffmpeg() -> tuple[str, str]:
    """ffmpeg/ffprobe from FFMPEG/FFPROBE, then PATH, then the static-ffmpeg pip package."""
    ff, fp = os.environ.get("FFMPEG"), os.environ.get("FFPROBE")
    if ff and fp:
        return ff, fp
    ff = ff or shutil.which("ffmpeg")
    fp = fp or shutil.which("ffprobe")
    if ff and fp:
        return ff, fp
    try:  # pip install static-ffmpeg (handy on Windows without winget/choco)
        from static_ffmpeg import run  # type: ignore

        sff, sfp = run.get_or_fetch_platform_executables_else_raise()
        return ff or sff, fp or sfp
    except Exception:
        return ff or "ffmpeg", fp or "ffprobe"


FFMPEG, FFPROBE = _find_ffmpeg()

# Everything runs on this computer by default. Cloud services are opt-in: adding a key to
# backend/.env is the opt-in, and transcription stays local unless CUT_TRANSCRIBER names a service.

# Backboard.io: with a key, it answers the language requests ("the part about...", punchlines,
# the post writer) and keeps the editing-style memory.
BACKBOARD_URL = os.environ.get("BACKBOARD_URL", "https://app.backboard.io/api").rstrip("/")
BACKBOARD_API_KEY = os.environ.get("BACKBOARD_API_KEY", "").strip()
BACKBOARD_MODEL = os.environ.get("BACKBOARD_MODEL", "gpt-4o-mini")

# Optional direct OpenAI, used only if Backboard is not configured.
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

# local (default) | backboard | openai | none. "auto" is treated as local.
TRANSCRIBER = os.environ.get("CUT_TRANSCRIBER", "local").strip().lower()
if TRANSCRIBER == "auto":
    TRANSCRIBER = "local"
LOCAL_WHISPER_MODEL = os.environ.get("CUT_LOCAL_WHISPER_MODEL", "base.en")
# Where the local speech model is kept (downloaded once, then used offline).
MODEL_DIR = Path(os.environ.get("CUT_MODEL_DIR", BACKEND_DIR / "models")).resolve()
# auto (default): Backboard when BACKBOARD_API_KEY is set, else OpenAI when OPENAI_API_KEY is set,
# else local keyword matching. Or name one: backboard | openai | local. Only a service sends text out.
def llm_choice(choice: str, backboard_key: str, openai_key: str) -> str:
    choice = (choice or "auto").strip().lower()
    if choice == "auto":
        return "backboard" if backboard_key else "openai" if openai_key else "local"
    return choice


LLM = llm_choice(os.environ.get("CUT_LLM", "auto"), BACKBOARD_API_KEY, OPENAI_API_KEY)
# Optional ISO 639-1 hint for footage transcription (blank = auto-detect).
TRANSCRIBE_LANGUAGE = os.environ.get("CUT_LANGUAGE", "").strip()
# Judge those held sounds with the trained classifier instead of decoding them (cut/filler_model.py).
FILLER_CLASSIFIER = os.environ.get("CUT_FILLER_CLASSIFIER", "0") == "1"
# Second look for hesitations the first pass folded into neighbouring words (cut/fillers.py).
RECOVER_FILLERS = os.environ.get("CUT_RECOVER_FILLERS", "1").strip() not in ("0", "false", "no", "off")

# The "here" problem: how far back in time a spoken command refers to.
# Agent/tool path: speech + ASR + agent routing + MCP call.
LATENCY_MS = int(os.environ.get("CUT_LATENCY_MS", "1200"))
# Hook path: we know the audio duration, so only ASR + hook overhead is added.
HOOK_OVERHEAD_MS = int(os.environ.get("CUT_HOOK_OVERHEAD_MS", "350"))
SNAP_WINDOW_S = float(os.environ.get("CUT_SNAP_WINDOW", "0.6"))

# Pages allowed to call the API: the dev web app (:3000) and the copy the backend serves itself (:8000).
CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get("CUT_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,"
                                                "http://localhost:8000,http://127.0.0.1:8000").split(",")
    if o.strip()
]
# The static site from `npm run build:ui`, served at http://localhost:8000 when it exists.
WEB_DIR = Path(os.environ.get("CUT_WEB_DIR", BACKEND_DIR.parent / "web" / "out")).resolve()

# Host names the API answers to. Anything else is refused (blocks DNS rebinding).
ALLOWED_HOSTS = [
    h.strip().lower()
    for h in os.environ.get("CUT_ALLOWED_HOSTS", "localhost,127.0.0.1,::1").split(",")
    if h.strip()
]

# Only these can be uploaded or imported, so the API can't be used to copy other files.
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mpg", ".mpeg", ".mts", ".3gp"}


# --------------------------------------------------------------------------- abuse protection
# Everything below is read at request time (see cut/guard.py), so it can be tuned in backend/.env.

def _num(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


# Optional shared secret. Required (>= 16 chars) as soon as the API is reachable from anywhere but
# this machine, i.e. when CUT_ALLOWED_HOSTS or CUT_CORS_ORIGINS name a non-local host.
API_TOKEN = os.environ.get("CUT_API_TOKEN", "").strip()
ALLOW_INSECURE = os.environ.get("CUT_ALLOW_INSECURE") == "1"  # escape hatch; never use when exposed

# Request limits.
MAX_UPLOAD_MB = _num("CUT_MAX_UPLOAD_MB", 500)             # one uploaded clip
MAX_BODY_KB = _num("CUT_MAX_BODY_KB", 256)                 # any other request body
RATE_LIMIT_PER_MIN = int(_num("CUT_RATE_LIMIT_PER_MIN", 600))        # requests per client (media excluded)
RATE_LIMIT_HEAVY_PER_MIN = int(_num("CUT_RATE_LIMIT_HEAVY_PER_MIN", 12))  # upload/import/export/download
AUTH_FAILS_PER_MIN = int(_num("CUT_AUTH_FAILS_PER_MIN", 20))         # wrong tokens per client
MAX_SOCKETS = int(_num("CUT_MAX_SOCKETS", 8))                        # open editor connections
MAX_WS_MESSAGE_BYTES = 8192

# Work limits.
PROCESSING_SLOTS = int(_num("CUT_PROCESSING_SLOTS", 2))    # clips processed at once (ffmpeg, whisper)
MAX_PENDING_JOBS = int(_num("CUT_MAX_PENDING_JOBS", 6))    # queued + running before new ones get a 429
MIN_FREE_MB = int(_num("CUT_MIN_FREE_MB", 2000))           # refuse new clips below this much free disk

# Spend limits for paid providers (Backboard, OpenAI). In memory: they reset when the backend restarts.
# When a limit is hit Cut! falls back to local whisper / keyword matching instead of failing.
PAID_STT_CALLS_PER_HOUR = int(_num("CUT_PAID_STT_CALLS_PER_HOUR", 10))
PAID_STT_MINUTES_PER_DAY = _num("CUT_PAID_STT_MINUTES_PER_DAY", 120)
PAID_STT_MAX_MINUTES_PER_CLIP = _num("CUT_PAID_STT_MAX_MINUTES_PER_CLIP", 30)
PAID_LLM_CALLS_PER_HOUR = int(_num("CUT_PAID_LLM_CALLS_PER_HOUR", 120))
PAID_MEMORY_WRITES_PER_HOUR = int(_num("CUT_PAID_MEMORY_WRITES_PER_HOUR", 60))
MAX_LLM_CHARS = int(_num("CUT_MAX_LLM_CHARS", 24000))      # transcript text sent in one model call


# Set to run exports in RQ workers (cut/jobs.py), e.g. redis://localhost:6379/0. Empty: export in this process.
REDIS_URL = os.environ.get("REDIS_URL", "").strip()
# Set to 1 to answer an unrecognised command with "Did you mean ...?" (cut/intent_fallback.py).
INTENT_FALLBACK = os.environ.get("CUT_INTENT_FALLBACK", "0") == "1"
# With a queue: split each export into this many pieces for workers to encode side by side, then join them.
EXPORT_CHUNKS = max(1, int(_num("CUT_EXPORT_CHUNKS", 1)))
# "h264_nvenc" encodes on an NVIDIA GPU (needs an ffmpeg built with it); anything else is the CPU encoder.
VIDEO_ENCODER = "h264_nvenc" if os.environ.get("CUT_VIDEO_ENCODER", "").strip() == "h264_nvenc" else "libx264"
# Set to search transcripts with Elasticsearch and a re-ranker (cut/search.py). Empty: keyword matching.
ELASTICSEARCH_URL = os.environ.get("ELASTICSEARCH_URL", "").strip()


def secrets() -> list[str]:
    """Values that must never appear in a response, log line or error message."""
    return [v for v in (BACKBOARD_API_KEY, OPENAI_API_KEY, API_TOKEN, REDIS_URL, ELASTICSEARCH_URL) if len(v) >= 8]
