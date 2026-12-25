"""Remember transcripts in Redis, keyed by what the audio is, so the same clip is transcribed once.

Off unless REDIS_URL is set. Several backends (or queue workers) pointed at one Redis share it.
A transcript is the words spoken in a clip: point REDIS_URL only at a Redis you trust with that.
If Redis is down, Cut! just transcribes.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from . import config

log = logging.getLogger("cut.transcript_cache")

TTL_S = 30 * 24 * 3600


def key(audio: Path, *settings: object) -> str:
    """The audio's content plus everything that changes what would be heard in it."""
    digest = hashlib.sha256()
    with audio.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    digest.update(json.dumps(settings).encode())
    return f"cut:transcript:{digest.hexdigest()}"


def _redis():
    from redis import Redis

    return Redis.from_url(config.REDIS_URL, socket_connect_timeout=1, socket_timeout=3)


def get(cache_key: str) -> list[dict] | None:
    try:
        stored = _redis().get(cache_key)
        return json.loads(stored) if stored else None
    except Exception as exc:  # a cache that fails is a miss, never a failed transcription
        log.warning("transcript cache unavailable (%s)", type(exc).__name__)
        return None


def put(cache_key: str, words: list[dict]) -> None:
    try:
        _redis().set(cache_key, json.dumps(words), ex=TTL_S)
    except Exception as exc:
        log.warning("transcript cache unavailable (%s)", type(exc).__name__)
