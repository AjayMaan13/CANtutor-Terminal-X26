"""Footage transcription with word timestamps.

Default: local faster-whisper on the CPU (free, offline once the model is
downloaded). Backboard.io or OpenAI are used only when CUT_TRANSCRIBER names
them, and never as a silent fallback, so footage stays on this computer unless
the user chose otherwise. With "none", Cut! still works: cuts snap to pauses and
dead air is removed from silence detection; word-level features are disabled.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable

import httpx

from . import config, guard, transcript_cache

log = logging.getLogger("cut.transcribe")


class TranscriptionError(RuntimeError):
    pass


# Whisper drops disfluencies unless the prompt contains some; we need the "um"s.
FILLER_PROMPT = "Umm, let me think like, hmm... Okay, here's what I'm, like, thinking. Uh, so, um, yeah."


VERSION = 2  # 2: hesitations recovered and fitted to the audio; timing from WAV, not MP3


def _mime(audio: Path) -> str:
    return "audio/wav" if audio.suffix.lower() == ".wav" else "audio/mpeg"


def _clean(words: list[dict]) -> list[dict]:
    out = []
    for w in words:
        text = str(w.get("word", w.get("text", ""))).strip()
        try:
            start, end = float(w["start"]), float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if text and end >= start:
            out.append({"text": text, "start": round(start, 3), "end": round(max(end, start + 0.02), 3)})
    out.sort(key=lambda x: x["start"])
    # Whisper splits hyphenated words into tokens ("read", "-after", "-write"): join them back.
    joined: list[dict] = []
    for w in out:
        if joined and w["text"].startswith("-") and len(w["text"]) > 1 and w["start"] - joined[-1]["end"] < 0.3:
            joined[-1]["text"] += w["text"]
            joined[-1]["end"] = max(joined[-1]["end"], w["end"])
        else:
            joined.append(w)
    return joined


def _find_words(obj: Any) -> list[dict] | None:
    """Backboard nests the provider's verbose_json; find the first word list anywhere in it."""
    if isinstance(obj, dict):
        words = obj.get("words")
        if isinstance(words, list) and words and isinstance(words[0], dict) and "start" in words[0]:
            return words
        for v in obj.values():
            found = _find_words(v)
            if found:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_words(v)
            if found:
                return found
    elif isinstance(obj, str) and obj.strip().startswith("{"):
        try:
            return _find_words(json.loads(obj))
        except json.JSONDecodeError:
            return None
    return None


def punctuate(words: list[dict], text: str) -> list[dict]:
    """Whisper's word list drops punctuation; copy it back from the punctuated transcript
    so sentence boundaries (delete this part, make this the hook, find) are accurate."""
    if not text or any(re.search(r"[.!?,]$", w["text"]) for w in words):
        return words
    tokens = text.split()
    norm = lambda t: re.sub(r"[^a-z0-9']", "", t.lower())
    j = 0
    for w in words:
        target = norm(w["text"])
        for k in range(j, min(j + 4, len(tokens))):  # tolerate small mismatches
            if norm(tokens[k]) == target:
                trail = re.search(r"[.!?,;:]+$", tokens[k])
                if trail:
                    w["text"] = w["text"].rstrip() + trail.group(0)
                j = k + 1
                break
    return words


class NoTimings(TranscriptionError):
    """The provider returned text but no word timestamps."""

    def __init__(self, message: str, text: str):
        super().__init__(message)
        self.text = text


def _find_transcript(obj: Any) -> str:
    if isinstance(obj, dict):
        t = obj.get("transcript")
        if isinstance(t, str) and t.strip():
            return t.strip()
        for v in obj.values():
            found = _find_transcript(v)
            if found:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_transcript(v)
            if found:
                return found
    return ""


def _backboard(audio: Path) -> list[dict]:
    # Provider options must be nested under provider_options.<provider>; options placed
    # directly on `stt` are ignored and Backboard then returns provider_output: null.
    voice = {"stt": {
        "provider": "openai",
        "model": "whisper-1",
        "provider_options": {"openai": {
            "response_format": "verbose_json",
            "timestamp_granularities": ["word"],
            "prompt": FILLER_PROMPT,
        }},
    }}
    if config.TRANSCRIBE_LANGUAGE:
        voice["stt"]["language"] = config.TRANSCRIBE_LANGUAGE
    with audio.open("rb") as fh:
        r = httpx.post(
            f"{config.BACKBOARD_URL}/threads/messages",
            headers={"X-API-Key": config.BACKBOARD_API_KEY},
            data={"voice": json.dumps(voice), "send_to_llm": "false", "content": "Transcribe this footage."},
            files={"audio_file": (audio.name, fh, _mime(audio))},
            timeout=180,
        )
    if r.status_code >= 400:
        raise TranscriptionError(f"Backboard STT returned {r.status_code}: {r.text[:200]}")
    body = r.json()
    words = _find_words(body)
    if not words:
        raise NoTimings("Backboard STT returned a transcript without word timestamps.", _find_transcript(body))
    return punctuate(_clean(words), _find_transcript(body))


def estimate_words(text: str, audio: Path) -> list[dict]:
    """Last resort: spread a plain transcript over the non-silent parts of the audio.

    Timing is approximate (cuts still snap to real pauses), but fillers, find,
    hooks and word captions keep working when no provider returns timestamps.
    """
    from . import media

    tokens = text.split()
    if not tokens:
        return []
    proc = subprocess.run([config.FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                           str(audio)], capture_output=True, text=True, timeout=60)
    duration = float(proc.stdout.strip() or 0)
    if duration <= 0:
        return []
    silences = media.detect_silences(audio, min_duration=0.35)
    speech, cur = [], 0.0
    for a, b in silences:
        if a - cur > 0.05:
            speech.append([cur, a])
        cur = max(cur, b)
    if duration - cur > 0.05:
        speech.append([cur, duration])
    total = sum(b - a for a, b in speech)
    weights = [len(t) + 2 for t in tokens]
    per = total / sum(weights)
    words, seg, pos = [], 0, speech[0][0]
    for tok, w in zip(tokens, weights):
        length = w * per
        while seg < len(speech) - 1 and pos + length * 0.5 > speech[seg][1]:
            seg += 1
            pos = speech[seg][0]
        start = max(pos, speech[seg][0])
        end = min(start + length, speech[seg][1])
        words.append({"text": tok, "start": round(start, 3), "end": round(max(end, start + 0.05), 3)})
        pos = end
    return words


def _openai(audio: Path) -> list[dict]:
    with audio.open("rb") as fh:
        r = httpx.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"},
            data={"model": "whisper-1", "response_format": "verbose_json", "timestamp_granularities[]": "word",
                  "prompt": FILLER_PROMPT},
            files={"file": (audio.name, fh, _mime(audio))},
            timeout=180,
        )
    if r.status_code >= 400:
        raise TranscriptionError(f"OpenAI STT returned {r.status_code}: {r.text[:200]}")
    body = r.json()
    words = body.get("words") or []
    if not words:
        raise NoTimings("OpenAI STT returned no word timestamps.", body.get("text", ""))
    return punctuate(_clean(words), body.get("text", ""))


_MODEL_CACHE: dict = {}


_model_lock = threading.Lock()


def local_model():
    """Load the local model once per process (a few seconds); downloads it the first time."""
    from . import models

    name = config.LOCAL_WHISPER_MODEL
    with _model_lock:
        if name not in _MODEL_CACHE:
            try:
                from faster_whisper import WhisperModel  # type: ignore
            except ImportError as exc:
                raise TranscriptionError(
                    "The local speech engine isn't installed. Run scripts/dev.ps1 (or dev.sh) once.") from exc
            try:
                folder = models.ensure(name)
            except RuntimeError as exc:
                raise TranscriptionError(str(exc)) from exc
            _MODEL_CACHE[name] = WhisperModel(str(folder), device="cpu", compute_type="int8",
                                              cpu_threads=max(1, min(8, (os.cpu_count() or 4) - 1)))
        return _MODEL_CACHE[name]


def pcm16k(path: Path):
    """Decode any audio/video file to 16 kHz mono float32 with ffmpeg."""
    import numpy as np

    # Decode with ffmpeg ourselves: faster-whisper's PyAV path breaks across `av` releases.
    pcm = subprocess.run(
        [config.FFMPEG, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True, check=True, timeout=300,
    ).stdout
    return np.frombuffer(pcm, dtype=np.float32)


def _language() -> str | None:
    return "en" if config.LOCAL_WHISPER_MODEL.endswith(".en") else (config.TRANSCRIBE_LANGUAGE or None)


def decode_snippet(samples) -> str:
    """What the local model hears in a short stretch of audio, on its own (no timings)."""
    # Temperature 0 only, so the same sound always gets the same answer (the fallback samples at
    # random), with a small beam: greedy decoding alone misreads some held sounds ("Aha!").
    segments, _ = local_model().transcribe(samples, language=_language(), beam_size=3, vad_filter=False,
                                           without_timestamps=True, condition_on_previous_text=False,
                                           initial_prompt=FILLER_PROMPT, temperature=0.0)
    return " ".join(s.text.strip() for s in segments).strip()


def decode_words(samples) -> list[tuple[str, float, float]]:
    """Like decode_snippet, with each word's start and end (seconds into the snippet)."""
    segments, _ = local_model().transcribe(samples, language=_language(), beam_size=1, vad_filter=False,
                                           word_timestamps=True, condition_on_previous_text=False,
                                           initial_prompt=FILLER_PROMPT, temperature=0.0)
    return [(w.word.strip(), float(w.start), float(w.end)) for s in segments for w in (s.words or [])]


Progress = Callable[..., None]  # progress(done 0..1 or None when it can't be measured, label=None)


def transcribe_samples(samples, progress: Progress | None = None,
                       recover: bool = True) -> tuple[list[dict], dict]:
    """16 kHz mono samples -> (words, filler-recovery report).

    progress(done) is called as the model works through the audio (done = how far it has got);
    the hesitation check that follows can't be measured, so it reports done=None.
    """
    from . import filler_model, fillers

    model = local_model()
    duration = max(samples.size / 16000, 0.001)
    segments, _ = model.transcribe(samples, language=_language(),
                                   word_timestamps=True, initial_prompt=FILLER_PROMPT,
                                   # Skip non-speech before decoding: stops invented words in long pauses
                                   # and keeps word edges out of the silence (fillers are voiced, so they stay).
                                   vad_filter=True, vad_parameters={"min_silence_duration_ms": 500},
                                   condition_on_previous_text=False)
    words = []
    for seg in segments:  # a generator: each segment is decoded as we ask for it
        for w in seg.words or []:
            words.append({"word": w.word, "start": w.start, "end": w.end})
        if progress:
            progress(min(1.0, seg.end / duration))
    words = _clean(words)
    report: dict = {}
    if recover and config.RECOVER_FILLERS and words:
        if progress:
            progress(None, "Checking for hesitations the first pass missed")
        classify = None
        if config.FILLER_CLASSIFIER and config.LOCAL_WHISPER_MODEL == filler_model.MODEL:
            classify = lambda snippet: filler_model.is_hesitation(model, snippet)
        words, report = fillers.recover(samples, words, decode_snippet, decode_words=decode_words,
                                        classify=classify)
        if report.get("found"):
            log.info("recovered %s hesitation(s) the first pass merged into other words", len(report["found"]))
    return words, report


def _local(audio: Path, progress: Progress | None = None) -> list[dict]:
    return transcribe_samples(pcm16k(audio), progress)[0]


SPEECH_RMS = 0.012  # 10 ms frames louder than this count as voice


def transcribe_command(path: Path) -> tuple[str, float, float]:
    """A short spoken command -> (text, speech onset in s, recording length in s).

    Uses the same local model as footage. Recordings with under 0.25 s of voice
    return "" instead of letting Whisper invent words for silence.
    """
    import numpy as np

    samples = pcm16k(path)
    length = samples.size / 16000
    hop = 160
    n = samples.size // hop
    if n == 0:
        return "", 0.0, length
    rms = np.sqrt(np.mean(np.square(samples[: n * hop].reshape(n, hop)), axis=1))
    voiced = np.flatnonzero(rms > SPEECH_RMS)
    if voiced.size < 25:
        return "", 0.0, length
    onset = float(voiced[0]) * hop / 16000
    model = local_model()
    segments, _ = model.transcribe(samples, language="en", beam_size=5, vad_filter=False,
                                   condition_on_previous_text=False, without_timestamps=True,
                                   initial_prompt="Cut, clean up, pauses, filler words, captions, export, "
                                                  "TikTok, Reels, Shorts, undo.")
    text = " ".join(s.text.strip() for s in segments).strip()
    return text, round(onset, 3), round(length, 3)


def available_providers() -> list[str]:
    """The engine that will be used, then any cloud provider the user explicitly chose."""
    from . import models

    order = []
    if config.TRANSCRIBER in ("backboard", "openai"):
        if (config.TRANSCRIBER == "backboard" and config.BACKBOARD_API_KEY) or \
                (config.TRANSCRIBER == "openai" and config.OPENAI_API_KEY):
            order.append(config.TRANSCRIBER)
    if config.TRANSCRIBER != "none" and models.engine_installed():
        order.append("local")
    return order


PAID_PROVIDERS = {"backboard", "openai"}


def transcribe(audio: Path, progress: Progress | None = None,
               duration: float | None = None) -> tuple[list[dict], str]:
    """Returns (words, provider).

    Uses the local engine unless the user explicitly chose a cloud provider
    (CUT_TRANSCRIBER); a chosen cloud provider falls back to local, never the
    other way round. If a provider produced text but no timings, the text is
    spread over the speech to estimate them ("<provider>~").
    A paid provider is skipped, not failed, once its spend limit is reached (see
    guard.spend), so local whisper still gets a turn. `duration` is the clip
    length in seconds; it is what the paid-minutes budget is charged.
    Raises TranscriptionError when nothing at all could be transcribed.
    """
    if config.TRANSCRIBER == "none":
        return [], "none"
    providers = available_providers()
    if not providers:
        raise TranscriptionError("The local speech engine isn't installed. Run scripts/dev.ps1 (or dev.sh) once.")
    cache_key = None
    if config.REDIS_URL:  # the same audio, heard the same way, was maybe transcribed before
        cache_key = transcript_cache.key(audio, providers[0], VERSION, config.LOCAL_WHISPER_MODEL,
                                         config.TRANSCRIBE_LANGUAGE, config.RECOVER_FILLERS,
                                         config.FILLER_CLASSIFIER)
        cached = transcript_cache.get(cache_key)
        if cached:
            log.info("transcript of %s words came from the cache", len(cached))
            return cached, providers[0]
    fns = {"backboard": _backboard, "openai": _openai, "local": _local}
    errors: list[str] = []
    text_only: tuple[str, str] | None = None
    for name in providers:
        if name in PAID_PROVIDERS:
            blocked = guard.spend("stt", (duration or 0) / 60)
            if blocked:
                log.warning("skipping %s: %s", name, blocked)
                errors.append(f"{name}: skipped, {blocked} (see CUT_PAID_* in backend/.env)")
                continue
        try:
            words = fns[name](audio, progress) if name == "local" and progress else fns[name](audio)
            log.info("transcribed %s words via %s", len(words), name)
            if cache_key and words and name == providers[0]:  # a fallback's answer isn't kept
                transcript_cache.put(cache_key, words)
            return words, name
        except NoTimings as exc:
            log.warning("%s returned no word timestamps; trying the next provider", name)
            errors.append(f"{name}: {exc}")
            if exc.text and text_only is None:
                text_only = (exc.text, name)
        except Exception as exc:  # try the next provider
            log.warning("transcription via %s failed: %s", name, exc)
            errors.append(f"{name}: {exc}")
    if text_only:
        words = estimate_words(text_only[0], audio)
        if words:
            log.info("estimated timings for %s words from %s text", len(words), text_only[1])
            return words, f"{text_only[1]}~"
    if errors:
        raise TranscriptionError("; ".join(errors))
    return [], "none"
