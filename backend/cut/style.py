"""Style learning: 'Do my usual'.

The VoiceOS `turnComplete` hook sends every finished turn (transcript +
tools used). We count the whole-video tools a user keeps repeating across
sessions; once a habit repeats, Cut! offers to save it as a named style.
If Backboard is configured, observations also go to a Backboard assistant
with memory "Auto" so preferences persist across devices.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time

import httpx

from . import config, guard

log = logging.getLogger("cut.style")
STYLE_FILE = config.DATA_DIR / "styles.json"
GLOBAL_TOOLS = {"remove_fillers", "set_caption_style", "reframe", "make_hook"}
_lock = threading.Lock()

COLORS = {
    "white": "#FFFFFF", "yellow": "#FFD400", "red": "#FF3B30", "green": "#34C759", "blue": "#0A84FF",
    "pink": "#FF2D92", "purple": "#AF52DE", "orange": "#FF9500", "black": "#000000", "cyan": "#32D2FF",
}


def color_hex(value: str | None) -> str:
    if not value:
        return "#FFFFFF"
    v = value.strip().lower()
    if re.fullmatch(r"#?[0-9a-f]{6}", v):
        return "#" + v.lstrip("#").upper()
    for name, hx in COLORS.items():
        if name in v:
            return hx
    return "#FFFFFF"


def _load() -> dict:
    try:
        return json.loads(STYLE_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {"observations": [], "styles": {}, "assistant_id": None, "offered": []}


def _save(data: dict) -> None:
    STYLE_FILE.write_text(json.dumps(data, indent=2))


def style_from_editlist(el: dict) -> dict:
    cuts = [e for e in el.get("edits", []) if e["type"] == "cut"]
    cs = el.get("captionStyle", {}) or {}
    return {
        "remove_fillers": any(e.get("reason") in ("filler", "dead air") for e in cuts),
        "include_silence": any(e.get("reason") == "dead air" for e in cuts),
        "captionStyle": {
            "auto": bool(cs.get("auto")),
            "preset": cs.get("preset", "pop"),
            "color": cs.get("color", "#FFFFFF"),
            "highlight": cs.get("highlight", "#FFD400"),
            "punchlines_on": bool(cs.get("punchlines")),
        },
        "aspect": el.get("aspect", "source"),
        "saved_at": time.time(),
    }


def describe(st: dict) -> list[tuple[str, str]]:
    cs = st.get("captionStyle", {})
    rows = []
    rows.append(("Dead air", "removed" if st.get("remove_fillers") else "kept"))
    if cs.get("auto"):
        rows.append(("Captions", f"{cs.get('preset', 'pop')}, highlight {cs.get('highlight')}"))
        if cs.get("punchlines_on"):
            rows.append(("Punchlines", "highlighted"))
    rows.append(("Aspect", st.get("aspect", "source")))
    return rows


def save_style(name: str, el: dict) -> dict:
    st = style_from_editlist(el)
    with _lock:
        data = _load()
        data["styles"][name] = st
        _save(data)
    _remember(f"The user saved an editing style called '{name}': " + "; ".join(f"{k}: {v}" for k, v in describe(st)))
    return st


def get_style(name: str) -> dict | None:
    return _load()["styles"].get(name)


def list_styles() -> dict:
    return _load()["styles"]


def observe(transcript: str, tools: list[dict]) -> dict:
    """Record a finished VoiceOS turn; return a suggestion when a habit repeats."""
    used = []
    for t in tools or []:
        name = str(t.get("tool", "")).split(".")[-1]
        if t.get("status", "done") == "done" and name in GLOBAL_TOOLS:
            used.append(name)
    with _lock:
        data = _load()
        data["observations"].append({"at": time.time(), "transcript": transcript[:300], "tools": used})
        data["observations"] = data["observations"][-500:]
        counts: dict[str, int] = {}
        for obs in data["observations"]:
            for name in set(obs["tools"]):
                counts[name] = counts.get(name, 0) + 1
        habits = sorted(n for n, c in counts.items() if c >= 2)
        suggestion = None
        if len(habits) >= 2 and "usual" not in data["styles"] and tuple(habits) not in map(tuple, data["offered"]):
            nice = {"remove_fillers": "no dead air", "set_caption_style": "your caption look",
                    "reframe": "vertical framing", "make_hook": "a hook up front"}
            suggestion = ("You keep asking for " + ", ".join(nice[h] for h in habits)
                          + ". Say “save my style” and next time just say “do my usual”.")
            data["offered"].append(habits)
        _save(data)
    if transcript:
        _remember(f"Editing command: {transcript[:300]}")
    return {"habits": habits, "suggestion": suggestion}


def _remember(note: str) -> None:
    """Best-effort Backboard memory write, off the request path. Only if the user chose Backboard."""
    if config.LLM != "backboard" or not config.BACKBOARD_API_KEY:
        return
    blocked = guard.spend("memory")
    if blocked:
        log.info("Backboard memory write skipped: %s", blocked)
        return

    def run():
        try:
            data = _load()
            body = {"content": note, "llm_provider": "openai", "model_name": config.BACKBOARD_MODEL,
                    "memory": "Auto", "stream": False, "send_to_llm": False}
            if data.get("assistant_id"):
                body["assistant_id"] = data["assistant_id"]
            r = httpx.post(f"{config.BACKBOARD_URL}/threads/messages",
                           headers={"X-API-Key": config.BACKBOARD_API_KEY}, json=body, timeout=10)
            r.raise_for_status()
            aid = r.json().get("assistant_id")
            if aid and not data.get("assistant_id"):
                with _lock:
                    d2 = _load()
                    d2["assistant_id"] = aid
                    _save(d2)
        except Exception as exc:
            log.info("Backboard memory write skipped: %s", exc)

    threading.Thread(target=run, daemon=True).start()
