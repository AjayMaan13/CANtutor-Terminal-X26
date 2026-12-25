"""Abuse protection for the Cut! API.

Cut! spends real money (Backboard / OpenAI calls), writes to disk and runs ffmpeg, so the API treats
every client as untrusted. Layers, outermost first (see main.py):

  LocalOnly   host + Origin allow-list: other websites and DNS rebinding can't reach the API
  Guard       (this file) per-client rate limits, optional API token, request-size caps, safe headers
  endpoints   file-type checks, import only from library folders, bounded job queue
  spend()     budgets for paid providers; callers fall back to free paths when one is used up

All limits come from cut/config.py (env vars) and are read at request time.
"""

from __future__ import annotations

import hmac
import logging
import threading
import time
from collections import defaultdict, deque
from urllib.parse import parse_qs, urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.websockets import WebSocketClose

from . import config

log = logging.getLogger("cut.guard")

LOOPBACK = {"localhost", "127.0.0.1", "::1"}


# --------------------------------------------------------------------------- sliding-window counters

class SlidingWindow:
    """Counts weighted events per key over a time window. Thread-safe, in memory."""

    def __init__(self) -> None:
        self._events: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _total(self, key: str, window: float, now: float) -> float:
        events = self._events[key]
        while events and events[0][0] <= now - window:
            events.popleft()
        if not events:
            self._events.pop(key, None)
            return 0.0
        return sum(cost for _, cost in events)

    def count(self, key: str, window: float) -> float:
        with self._lock:
            return self._total(key, window, time.monotonic())

    def can(self, key: str, limit: float, window: float, cost: float = 1.0) -> bool:
        with self._lock:
            return self._total(key, window, time.monotonic()) + cost <= limit

    def add(self, key: str, cost: float = 1.0) -> None:
        with self._lock:
            self._events[key].append((time.monotonic(), cost))

    def hit(self, key: str, limit: float, window: float, cost: float = 1.0) -> bool:
        """Record one event unless it would go over `limit` within `window` seconds."""
        with self._lock:
            now = time.monotonic()
            if self._total(key, window, now) + cost > limit:
                return False
            self._events[key].append((now, cost))
            if len(self._events) > 5000:  # many one-off clients: drop the ones that have gone quiet
                for k in [k for k in self._events if k != key and self._events[k][-1][0] <= now - 3600]:
                    del self._events[k]
            return True

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


limiter = SlidingWindow()   # requests per client
budget = SlidingWindow()    # paid provider calls
_spend_lock = threading.Lock()


def reset() -> None:
    """Forget all counters (tests)."""
    limiter.reset()
    budget.reset()


# --------------------------------------------------------------------------- spend limits for paid providers

def spend(kind: str, minutes: float = 0.0) -> str | None:
    """Reserve budget for one paid call (Backboard / OpenAI).

    Returns None when the call may go ahead, or a short reason when it must not, in which case the
    caller falls back to a free path (local whisper, keyword search) or skips the call.
    """
    with _spend_lock:
        if kind == "stt":
            if minutes > config.PAID_STT_MAX_MINUTES_PER_CLIP:
                return (f"the clip is {minutes:.0f} min, over the {config.PAID_STT_MAX_MINUTES_PER_CLIP:g} min "
                        "paid-transcription limit")
            if not budget.can("stt:calls", config.PAID_STT_CALLS_PER_HOUR, 3600):
                return "the hourly paid-transcription limit is reached"
            if not budget.can("stt:minutes", config.PAID_STT_MINUTES_PER_DAY, 86400, minutes):
                return "today's paid-transcription minutes are used up"
            budget.add("stt:calls")
            budget.add("stt:minutes", minutes)
            return None
        if kind == "llm":
            if not budget.can("llm:calls", config.PAID_LLM_CALLS_PER_HOUR, 3600):
                return "the hourly model-call limit is reached"
            budget.add("llm:calls")
            return None
        if kind == "memory":
            if not budget.can("memory:writes", config.PAID_MEMORY_WRITES_PER_HOUR, 3600):
                return "the hourly memory-write limit is reached"
            budget.add("memory:writes")
            return None
    raise ValueError(f"unknown spend kind {kind!r}")


def scrub(text: str) -> str:
    """Remove API keys and the API token from text that is about to leave the process."""
    for secret in config.secrets():
        text = text.replace(secret, "[hidden]")
    return text


# --------------------------------------------------------------------------- startup safety

def check_exposure() -> None:
    """Refuse to start an API that strangers could reach without a token."""
    if config.API_TOKEN and len(config.API_TOKEN) < 16:
        raise RuntimeError("CUT_API_TOKEN must be at least 16 characters. Generate one with: "
                           "python -c \"import secrets; print(secrets.token_urlsafe(32))\"")
    remote = [h for h in config.ALLOWED_HOSTS if h not in LOOPBACK]
    remote += [o for o in config.CORS_ORIGINS if (urlsplit(o).hostname or "") not in LOOPBACK]
    if remote and not config.API_TOKEN and not config.ALLOW_INSECURE:
        raise RuntimeError(
            f"CUT_ALLOWED_HOSTS / CUT_CORS_ORIGINS allow {', '.join(remote)}, so anyone who can reach this API "
            "could use your Backboard credits and disk. Set CUT_API_TOKEN (>= 16 characters) in backend/.env, "
            "or remove those hosts. (CUT_ALLOW_INSECURE=1 overrides this; don't.)")
    # Logs only whether a token is set, never its value.
    # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure
    log.info("API token: %s", "required" if config.API_TOKEN else "off (local-only mode)")


# --------------------------------------------------------------------------- the middleware

HEAVY_COMMANDS = {"export", "open_url", "open_video", "autopilot", "make_short"}
MAX_VOICE_BYTES = 10_000_000  # a push-to-talk recording; /api/voice enforces the same cap


def _client(scope) -> str:
    return (scope.get("client") or ("unknown", 0))[0]


def _is_heavy(method: str, path: str) -> bool:
    if method != "POST":
        return False
    if path in ("/api/upload", "/api/import", "/api/sample", "/api/transcribe"):
        return True
    return path.startswith("/api/cmd/") and path.rsplit("/", 1)[-1] in HEAVY_COMMANDS


def _supplied_token(headers: Headers, scope) -> str:
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    if headers.get("x-cut-token"):
        return headers["x-cut-token"].strip()
    # Browsers can't set headers on WebSockets or <video src>, so those pass it in the query string.
    query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
    return (query.get("token") or [""])[0]


def token_ok(supplied: str) -> bool:
    return bool(config.API_TOKEN) and hmac.compare_digest(supplied.encode(), config.API_TOKEN.encode())


# For the editor this backend serves. Inline script and style are what Next's static export emits; the
# microphone stays allowed for push-to-talk.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                                "media-src 'self' blob:; connect-src 'self'; object-src 'none'; "
                                "base-uri 'self'; form-action 'self'; frame-ancestors 'none'"),
    "Permissions-Policy": "camera=(), geolocation=(), payment=(), usb=()",
}


class _TooLarge(Exception):
    pass


class Guard:
    """ASGI middleware: rate limits, API token, body-size caps, safe response headers."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        is_ws = scope["type"] == "websocket"
        method = scope.get("method", "GET")
        path = scope.get("path", "")
        if not is_ws and method == "OPTIONS":  # CORS preflight carries no credentials
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        client = _client(scope)
        denied = self._deny(scope, headers, client, method, path)
        if denied:
            status, message = denied
            await self._refuse(scope, receive, send, status, message)
            return
        if is_ws:
            await self.app(scope, receive, send)
            return

        limit = self._body_limit(method, path)
        if limit is not None:
            try:
                declared = int(headers.get("content-length", "0") or 0)
            except ValueError:
                await self._refuse(scope, receive, send, 400, "Bad Content-Length.")
                return
            if declared > limit:
                await self._refuse(scope, receive, send, 413, self._too_large(path))
                return

        received = 0
        overflowed = False

        async def counted():
            nonlocal received, overflowed
            message = await receive()
            if limit is not None and message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:  # chunked body that lied about, or hid, its size
                    overflowed = True
                    raise _TooLarge()
            return message

        started = False
        replaced = False

        async def safe_send(message):
            nonlocal started, replaced
            if overflowed and not started:
                # The framework may have turned our exception into a 400/500; the real answer is 413.
                if not replaced:
                    replaced = True
                    await self._refuse(scope, receive, send, 413, self._too_large(path))
                return
            if message["type"] == "http.response.start":
                started = True
                out = MutableHeaders(scope=message)
                out.update(SECURITY_HEADERS)
                if path.startswith("/api/"):
                    out["Cache-Control"] = "no-store"
            await send(message)

        try:
            await self.app(scope, counted, safe_send)
        except _TooLarge:
            if not started and not replaced:
                replaced = True
                await self._refuse(scope, receive, send, 413, self._too_large(path))

    # ----------------------------------------------------------------- decisions

    def _deny(self, scope, headers: Headers, client: str, method: str, path: str) -> tuple[int, str] | None:
        if not (path.startswith(("/api/", "/ws", "/files/"))):
            return None  # the editor's own static pages: nothing to protect, and a page load can't send a token
        if not path.startswith("/files/") and not limiter.hit(f"req:{client}", config.RATE_LIMIT_PER_MIN, 60):
            return 429, "Too many requests. Slow down and try again in a minute."
        if _is_heavy(method, path) and not limiter.hit(f"heavy:{client}", config.RATE_LIMIT_HEAVY_PER_MIN, 60):
            return 429, "Too many uploads, imports or exports at once. Wait a minute."
        if config.API_TOKEN:
            if limiter.count(f"authfail:{client}", 60) >= config.AUTH_FAILS_PER_MIN:
                return 429, "Too many wrong tokens. Locked out for a minute."
            if not token_ok(_supplied_token(headers, scope)):
                limiter.add(f"authfail:{client}")
                return 401, "Missing or wrong API token."
        return None

    @staticmethod
    def _body_limit(method: str, path: str) -> int | None:
        if method not in ("POST", "PUT", "PATCH", "DELETE"):
            return None
        if path == "/api/upload":
            return int(config.MAX_UPLOAD_MB * 1024 * 1024) + 64 * 1024  # multipart framing
        if path == "/api/voice":
            return MAX_VOICE_BYTES + 64 * 1024
        return int(config.MAX_BODY_KB * 1024)

    @staticmethod
    def _too_large(path: str) -> str:
        if path == "/api/upload":
            return f"That file is over the {config.MAX_UPLOAD_MB:g} MB upload limit."
        return "Request body too large."

    @staticmethod
    async def _refuse(scope, receive, send, status: int, message: str) -> None:
        if scope["type"] == "websocket":
            await WebSocketClose(code=1008 if status in (401, 403) else 1013)(scope, receive, send)
            return
        extra = {"Retry-After": "60"} if status == 429 else None
        await JSONResponse({"ok": False, "error": message}, status_code=status, headers=extra)(scope, receive, send)
