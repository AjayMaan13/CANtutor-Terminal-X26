"""Semantic commands ("find where I talk about the price", punchlines).

With a Backboard.io key in backend/.env (or CUT_LLM=backboard), Backboard answers; with only an
OpenAI key, OpenAI does. Without a key: a deterministic local keyword matcher (free, private).
A service receives the transcript text it is asked about, so it is used only once a key is added.
Model output is untrusted: callers validate indices before using them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict

import httpx

from . import config, guard, search
from .timeline import norm_word

log = logging.getLogger("cut.llm")

CACHE_SIZE = 256
_cache: OrderedDict[str, dict] = OrderedDict()  # the last answers, so asking again costs nothing
_cache_lock = threading.Lock()


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()

STOP = set("a an the and or but so to of in on at for with is are was were be it this that i you we my our "
           "me your they them he she his her its about just really like um uh what where when how".split())


def _parse_json(text: str) -> dict | None:
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _why(exc: Exception) -> str:
    """What went wrong, without echoing request details (the key travels in a header)."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return f"{type(exc).__name__}{f' {status}' if status else ''}"


def ask_json(system_prompt: str, content: str) -> dict | None:
    """One paid model call. None means "no answer": no key, over budget, or the provider failed.

    The same question to the same model is answered from memory: no call, no budget spent. Only
    answers are remembered, so a failed call is tried again next time.

    Callers then use their keyword/heuristic fallback, so a spent budget degrades quality, not function.
    """
    backboard = config.LLM == "backboard" and bool(config.BACKBOARD_API_KEY)
    if not (backboard or (config.LLM == "openai" and config.OPENAI_API_KEY)):
        return None
    content = content[: config.MAX_LLM_CHARS]  # footage speech is untrusted and can be arbitrarily long
    model = f"backboard:{config.BACKBOARD_MODEL}" if backboard else f"openai:{config.OPENAI_MODEL}"
    key = hashlib.sha256("\0".join((model, system_prompt, content)).encode()).hexdigest()
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return copy.deepcopy(_cache[key])
    blocked = guard.spend("llm")
    if blocked:
        log.warning("model call skipped: %s", blocked)
        return None
    answer = _call_model(backboard, system_prompt, content)
    if answer is not None:
        with _cache_lock:
            _cache[key] = copy.deepcopy(answer)
            while len(_cache) > CACHE_SIZE:
                _cache.popitem(last=False)
    return answer


def _call_model(backboard: bool, system_prompt: str, content: str) -> dict | None:
    if backboard:
        started = time.monotonic()
        try:
            r = httpx.post(
                f"{config.BACKBOARD_URL}/threads/messages",
                headers={"X-API-Key": config.BACKBOARD_API_KEY},
                json={
                    "content": content,
                    "system_prompt": system_prompt,
                    "llm_provider": "openai",
                    "model_name": config.BACKBOARD_MODEL,
                    "json_output": True,
                    "memory": "off",
                    "stream": False,
                },
                timeout=8,
            )
            r.raise_for_status()
            body = r.json()
            parsed = _parse_json(body.get("content", "")) if isinstance(body, dict) else None
            if parsed is not None:
                log.info("[llm] Backboard (%s) answered in %.1fs", config.BACKBOARD_MODEL, time.monotonic() - started)
                return parsed
            log.warning("[llm] Backboard answered without JSON; using the local matcher")
        except Exception as exc:
            log.warning("[llm] Backboard failed (%s); using the local matcher", _why(exc))
    if config.LLM == "openai" and config.OPENAI_API_KEY:
        try:
            r = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"},
                json={
                    "model": config.OPENAI_MODEL,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content},
                    ],
                },
                timeout=8,
            )
            r.raise_for_status()
            log.info("[llm] OpenAI (%s) answered", config.OPENAI_MODEL)
            return _parse_json(r.json()["choices"][0]["message"]["content"])
        except Exception as exc:
            log.warning("[llm] OpenAI failed (%s); using the local matcher", _why(exc))
    return None


def _tokens(text: str) -> list[str]:
    toks = [norm_word(t) for t in text.split()]
    out = []
    for t in toks:
        if not t or t in STOP:
            continue
        out.append(t[:-1] if t.endswith("s") and len(t) > 3 else t)
    return out


def keyword_sentence(query: str, sents: list[dict]) -> int | None:
    q = set(_tokens(query))
    if not q:
        return None
    best, best_score = None, 0.0
    for s in sents:
        toks = _tokens(s["text"])
        if not toks:
            continue
        hits = sum(1 for t in toks if t in q or any(t.startswith(x) or x.startswith(t) for x in q if len(x) > 3))
        score = hits / (len(q) ** 0.5)
        if score > best_score:
            best, best_score = s["index"], score
    return best


def find_sentence(query: str, sents: list[dict]) -> tuple[int | None, str]:
    """Return (sentence index, method)."""
    if not sents:
        return None, "none"
    listing = "\n".join(f"[{s['index']}] ({s['start']:.1f}s) {s['text']}" for s in sents)
    parsed = ask_json(
        "You locate moments in a video transcript. Reply with JSON {\"sentence\": <index>} for the "
        "sentence that best matches the user's request, or {\"sentence\": null} if nothing matches.",
        f"Request: {query}\n\nTranscript sentences:\n{listing}",
    )
    if parsed is not None:
        idx = parsed.get("sentence")
        if isinstance(idx, int) and 0 <= idx < len(sents):
            return idx, "llm"
    if config.ELASTICSEARCH_URL:
        try:
            return search.best(query, sents), "search"
        except Exception as exc:
            log.warning("search unavailable (%s); using the local matcher", type(exc).__name__)
    return keyword_sentence(query, sents), "keyword"


def punchline_words(words: list[dict], sents: list[dict]) -> tuple[list[int], str]:
    """Pick the words worth highlighting (the punchline of each sentence)."""
    if not words:
        return [], "none"
    listing = "\n".join(f"{i}: {w['text']}" for i, w in enumerate(words))
    parsed = ask_json(
        "You are a short-form video editor. Pick the punchline words a TikTok editor would highlight "
        "in yellow: the key payoff word or two of each sentence (the surprising or emphatic words). "
        "Reply with JSON {\"words\": [indices]}. Pick one or two words per sentence, never filler words.",
        f"Words (index: text):\n{listing}",
    )
    if parsed is not None and isinstance(parsed.get("words"), list):
        idx = sorted({i for i in parsed["words"] if isinstance(i, int) and 0 <= i < len(words)})
        if idx:
            return idx, "llm"
    # Fallback: the last meaningful word of every sentence.
    picks = []
    for s in sents:
        for i in range(s["i1"], s["i0"] - 1, -1):
            if norm_word(words[i]["text"]) not in STOP and len(norm_word(words[i]["text"])) > 2:
                picks.append(i)
                break
    return picks, "heuristic"
