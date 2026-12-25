"""Find hesitations ("uhhh", "umm") the speech model left out or folded into a word.

Whisper's beam search prefers fluent text. In "my name is, uhhh, Sam" it can emit
"Sam" with a span that also covers the "uhhh", so nothing marks the hesitation and
nothing cuts it. Its own "um" words also often end before the sound does.

A hesitation has a sound of its own: one steady, voiced vowel or hum held for a
quarter of a second or more, where real words change sound every few hundredths of a
second. We look for exactly that in the audio, then ask the same local model what the
stretch says on its own. Only a stretch that reads as nothing but a hesitation becomes
a filler word. Words are never deleted or renamed here; a word whose rough timing
overlapped the hesitation is moved off it.
"""
from __future__ import annotations

import re
from typing import Callable

import numpy as np

from .timeline import is_filler, norm_word

SR = 16000
HOP = 160                 # 10 ms frames
WIN = 400                 # 25 ms analysis window
MIN_HOLD = 0.25           # a sound held at least this long, steady and voiced, may be a hesitation
STEADY = 0.13             # spectral change per 30 ms below this counts as "held"
VOICED = 0.55             # pitch strength (0..1); breaths, hiss and clicks score lower
EDGE = 0.06               # the onset and fade of the sound around the steady part
MAX_DECODES = 12          # bounds the extra time on long or music-heavy recordings
EDGE_CHECKS = 16          # extra decodes allowed for checking where hesitations start


def frame_rms(samples: np.ndarray) -> np.ndarray:
    n = samples.size // HOP
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    return np.sqrt(np.mean(np.square(samples[: n * HOP].reshape(n, HOP), dtype=np.float32), axis=1))


def voice_threshold(rms: np.ndarray, under_room: float = 4.0, under_speech: float = 0.03) -> float:
    """Loudness above which a 10 ms frame counts as sound, adapted to each recording.

    Above the room's noise floor (quietest 5% of frames), and no lower than 30 dB under the
    loudest speech, since hesitations are often much quieter than words. In a recording
    with almost no silence the "floor" is really quiet speech, so it is capped at 16 dB
    under the loudest speech.
    """
    if rms.size == 0:
        return 1.0
    floor = float(np.percentile(rms, 5))
    loud = float(np.percentile(rms, 95))
    return max(min(under_room * floor, 0.15 * loud), under_speech * loud, 1e-5)


def features(samples: np.ndarray, block: int = 3000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per 10 ms frame: loudness, pitch strength (0..1) and spectral change over 30 ms."""
    samples = np.asarray(samples, dtype=np.float32)
    n = max(0, (samples.size - WIN) // HOP)
    rms = np.zeros(n, np.float32)
    pitch = np.zeros(n, np.float32)
    change = np.ones(n, np.float32)
    window = np.hanning(WIN).astype(np.float32)
    unbias = (1 - np.arange(40, 200) / WIN).astype(np.float32)  # lags for 80-400 Hz
    tail = None
    for b0 in range(0, n, block):  # in blocks, so a long video doesn't need gigabytes
        b1 = min(n, b0 + block)
        frames = samples[np.arange(WIN)[None, :] + HOP * np.arange(b0, b1)[:, None]]
        rms[b0:b1] = np.sqrt(np.mean(np.square(frames), axis=1))
        centred = frames - frames.mean(axis=1, keepdims=True)
        ac = np.fft.irfft(np.abs(np.fft.rfft(centred, 1024, axis=1)) ** 2, axis=1)[:, :WIN]
        pitch[b0:b1] = (ac[:, 40:200] / unbias).max(axis=1) / np.maximum(ac[:, 0], 1e-9)
        logs = np.log(np.abs(np.fft.rfft(frames * window, 512, axis=1))[:, :129] + 1e-4)  # 0-4 kHz
        logs -= logs.mean(axis=1, keepdims=True)
        unit = logs / np.maximum(np.linalg.norm(logs, axis=1, keepdims=True), 1e-9)
        joined = unit if tail is None else np.vstack([tail, unit])
        sims = 1 - np.sum(joined[3:] * joined[:-3], axis=1)
        change[b1 - sims.size:b1] = sims
        tail = unit[-3:]
    return rms, pitch, change


def held_sounds(samples: np.ndarray, feats: tuple | None = None) -> list[list[float]]:
    """Stretches (seconds) where one voiced sound is held steady for at least MIN_HOLD.

    Each stretch is widened by up to EDGE on both sides to take in the sound's onset and
    fade, but never past silence or into a different sound (the next word).
    """
    rms, pitch, change = feats or features(samples)
    if rms.size < 30:
        return []
    k = np.ones(5, np.float32) / 5
    thr = voice_threshold(rms)
    change = np.convolve(change, k, "same")
    steady = (rms > thr) & (np.convolve(pitch, k, "same") > VOICED) & (change < STEADY)
    runs: list[list[int]] = []
    i, n = 0, steady.size
    while i < n:
        if steady[i]:
            j = i
            while j < n and steady[j]:
                j += 1
            if j - i >= 8:  # 80 ms of one sound
                runs.append([i, j])
            i = j
        else:
            i += 1
    # "Um" is two held sounds ("u", then "m") joined by a short voiced glide: one hesitation.
    voiced = (rms > thr) & (np.convolve(pitch, k, "same") > 0.4)
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= 10 and voiced[merged[-1][1]:a].all():
            merged[-1][1] = b
        else:
            merged.append([a, b])
    runs = merged
    edge = int(round(EDGE * SR / HOP))
    same_sound = lambda f: rms[f] > thr and change[f] < 2 * STEADY
    out = []
    for a, b in runs:
        if (b - a) * HOP / SR < MIN_HOLD:
            continue
        lo = a
        while lo > 0 and a - lo < edge and same_sound(lo - 1):
            lo -= 1
        hi = b
        while hi < n and hi - b < edge and same_sound(hi):
            hi += 1
        centre = WIN / 2 / SR
        out.append([round(lo * HOP / SR + centre - HOP / SR / 2, 3), round(hi * HOP / SR + centre - HOP / SR / 2, 3)])
    return out


REACH = 0.35              # how far before / after a held sound its onset and fade may run
GLIDE = 0.17              # longest voiced glide into a hesitation when no pause comes before it


def _t(frame: int) -> float:
    return round(frame * HOP / SR + WIN / 2 / SR, 3)


def onset(feats: tuple, a: float, b: float | None = None) -> float:
    """Where the sound held from `a` may really start.

    Within GLIDE before `a`, the deepest valley in loudness (silence counts as the deepest)
    is where the previous word meets the hesitation's glide in; failing that, a pause up to
    REACH earlier. It starts just after the bottom of that valley. An unvoiced burst right
    after it is the previous word's last consonant ("tha-t") and is skipped: the
    hesitation starts where the voice does. No valley, no change.
    """
    rms, pitch = feats[0], feats[1]
    thr = voice_threshold(rms)
    fa = int(round((a - WIN / 2 / SR) * SR / HOP))
    near = max(1, fa - int(round(GLIDE * SR / HOP)))
    far = max(1, fa - int(REACH * SR / HOP))

    def depth(i: int) -> float | None:
        """0 for silence, else how deep a valley frame i is (lower is deeper); None if it isn't one."""
        if rms[i] <= thr:
            return 0.0
        if i + 1 >= rms.size or rms[i] > rms[i - 1] or rms[i] > rms[i + 1]:
            return None
        around = min(float(rms[max(0, i - 6):i].max()), float(rms[i + 1:i + 7].max()))
        ratio = float(rms[i]) / max(around, 1e-9)
        return ratio if ratio <= 0.7 else None

    valleys = [(d, -i) for i in range(near, fa) if (d := depth(i)) is not None]
    if valleys:
        f = -min(valleys)[1]  # deepest; the latest of equally deep ones
    else:
        pauses = [i for i in range(far, near) if rms[i] <= thr]
        if not pauses:
            return a
        f = pauses[-1]
    f += 1
    while f < fa and (pitch[f] < 0.6 or rms[f] <= thr):
        f += 1
    return _t(f)


def release(feats: tuple, a: float, b: float) -> float:
    """Where the sound held over [a, b] has really faded out: it can ring on for a while
    after the steady part ends. Stops at silence, or where a new sound starts to rise."""
    rms = feats[0]
    thr = voice_threshold(rms)
    fa = max(0, int(round((a - WIN / 2 / SR) * SR / HOP)))
    fb = min(rms.size - 1, int(round((b - WIN / 2 / SR) * SR / HOP)))
    if fb <= fa:
        return b
    level = float(np.median(rms[fa:fb]))
    floor = max(thr, 0.08 * level)
    end = min(rms.size, fb + int(REACH * SR / HOP))
    change = np.convolve(feats[2], np.ones(5, np.float32) / 5, "same")
    f, low = fb, float(rms[fb])
    while f < end and rms[f] > floor:
        # A word starting rises back towards speaking level, or changes sound while still
        # loud. A breathy bump in a fading "uhhh" does neither.
        rising = rms[f] > 1.3 * low and rms[f] > 0.5 * level
        if f > fb + 1 and (rising or (change[f] > 0.22 and rms[f] > 0.3 * level)):
            # A new sound out of the fade (a word glued on): stop at the dip before it.
            return max(b, _t(fb + int(np.argmin(rms[fb:f + 1]))))
        low = min(low, float(rms[f]))
        f += 1
    return max(b, _t(f))


def _quietest(rms: np.ndarray, t: float, lo: float, hi: float, within: float = 0.05) -> float:
    """The quietest moment within `within` of t, kept inside [lo, hi]."""
    to_frame = lambda x: int(round((x - WIN / 2 / SR) * SR / HOP))
    a, b = max(to_frame(lo), to_frame(t - within)), min(to_frame(hi), to_frame(t + within))
    if b <= a:
        return min(max(t, lo), hi)
    return _t(a + int(np.argmin(rms[a:b + 1])))


def silent_frames(samples: np.ndarray) -> np.ndarray:
    rms = frame_rms(samples)
    return rms <= voice_threshold(rms)


def split_point(change: np.ndarray, a: float, b: float) -> float | None:
    """Where the sound changes most inside [a, b], away from its edges: the join between a
    hesitation and a word glued onto it ("umm" + "one")."""
    lo, hi = int(round((a + 0.12) * 100)), int(round((b - 0.12) * 100))
    if hi - lo < 3:
        return None
    k = np.ones(5, np.float32) / 5
    window = np.convolve(change, k, "same")[lo:hi]
    return (lo + int(np.argmax(window))) / 100 + WIN / 2 / SR


def _tokens(text: str) -> list[str]:
    return [t for t in (norm_word(x) for x in re.split(r"[\s,.!?…-]+", text)) if t]


def filler_only(text: str) -> bool:
    tokens = _tokens(text)
    return bool(tokens) and all(is_filler(t) for t in tokens)


def _overlap(a: float, b: float, c: float, d: float) -> float:
    return max(0.0, min(b, d) - max(a, c))


def recover(samples: np.ndarray, words: list[dict], decode: Callable[[np.ndarray], str],
            max_decodes: int = MAX_DECODES,
            decode_words: Callable[[np.ndarray], list[tuple[str, float, float]]] | None = None,
            classify: Callable[[np.ndarray], bool] | None = None) -> tuple[list[dict], dict]:
    """Return words with recovered hesitations added (and cut-short ones lengthened), plus a report.

    `classify`, if given, decides whether a held sound is a hesitation instead of decoding it."""
    words = [dict(w) for w in words]
    report = {"held": 0, "decodes": 0, "extended": 0, "edge_checks": 0, "found": []}
    if samples.size < SR // 2:
        return words, report
    length = samples.size / SR
    feats = features(samples)
    held = held_sounds(samples, feats)
    report["held"] = len(held)
    found: list[dict] = []
    spans: list[dict] = []  # every hesitation whose span now comes from the audio
    for a, b in held:
        a, b = max(0.0, a), min(length, b)
        known = [w for w in words if is_filler(w["text"]) and _overlap(a, b, w["start"], w["end"]) > 0]
        if known:
            # Whisper heard this hesitation, but its span is a guess: often too short (the
            # rest of the "uhhh" is left in), sometimes over a real word. The audio decides.
            w = known[0]
            w["held"] = [a, b]
            spans.append(w)
            continue
        if report["decodes"] >= max_decodes:
            continue
        report["decodes"] += 1
        if classify is not None:
            hesitation = classify(samples[int(a * SR): int(b * SR)])
        else:
            text = decode(samples[int(a * SR): int(b * SR)])  # just the sound: padding lets the next word in
            tokens = _tokens(text)
            if not filler_only(text) and len(tokens) >= 2 and report["decodes"] < max_decodes and \
                    (is_filler(tokens[0]) != is_filler(tokens[-1])):
                # "Um, a wh-": the hesitation ran straight into a word. Split where the sound
                # changes and listen to the hesitation's side alone.
                cut = split_point(feats[2], a, b)
                if cut is not None:
                    a, b = (a, cut) if is_filler(tokens[0]) else (cut, b)
                    if b - a >= MIN_HOLD:
                        report["decodes"] += 1
                        text = decode(samples[int(a * SR): int(b * SR)])
            hesitation = filler_only(text)
        if hesitation:
            f = {"text": "uh,", "start": round(a, 3), "end": round(b, 3), "recovered": True, "held": [a, b]}
            found.append(f)
            spans.append(f)

    # Whole hesitations, not just their steady middle: take in the onset (a hesitation
    # usually starts with a glide out of the word before) when the model confirms that
    # onset plus the held sound is still nothing but a hesitation, and the fade after it.
    for f in spans:
        a, b = f.pop("held")
        start, end = a, release(feats, a, b)
        early = onset(feats, a, b)
        if a - early >= 0.03 and report["decodes"] < max_decodes + EDGE_CHECKS:
            report["decodes"] += 1
            report["edge_checks"] += 1
            snippet = samples[int(early * SR): int(end * SR)]
            if filler_only(decode(snippet)):
                start = early
            elif decode_words is not None and report["decodes"] < max_decodes + EDGE_CHECKS:
                # "That, uh...": the model heard the end of the word before, then the
                # hesitation. Start where the model's hesitation starts (at the quietest
                # moment near there), never later than the held sound. Anything the model
                # "hears" after the hesitation is the fade being misread, and is ignored.
                report["decodes"] += 1
                report["edge_checks"] += 1
                heard = [h for h in decode_words(snippet) if _tokens(h[0])]
                marks = [i for i, h in enumerate(heard) if filler_only(h[0])]
                if marks:
                    first = marks[-1]
                    while first > 0 and filler_only(heard[first - 1][0]):
                        first -= 1
                    start = early if first == 0 else _quietest(feats[0], early + heard[first][1], early, a)
        if abs(start - f["start"]) > 0.02 or abs(end - f["end"]) > 0.02:
            report["extended"] += 1
        f["start"], f["end"] = round(start, 3), round(end, 3)

    # Hesitations Whisper heard that aren't one steady sound ("u-m" changes from a vowel to a
    # hum): their end is still often too early, so follow the fade to where it really stops.
    # Only ever later, never into louder sound (the next word), and at most REACH.
    rms = feats[0]
    thr = voice_threshold(rms)
    for w in words:
        if w in spans or not is_filler(w["text"]) or w.get("recovered"):
            continue
        fa = max(0, int(round((w["start"] - WIN / 2 / SR) * SR / HOP)))
        fb = min(rms.size - 1, int(round((w["end"] - WIN / 2 / SR) * SR / HOP)))
        if fb - fa < 3 or rms[fb] <= thr:
            continue  # nothing is still sounding where Whisper ends it
        # Whisper's span often includes the pause before the sound: measure the sound itself.
        sound = fb
        while sound > fa and rms[sound - 1] > thr:
            sound -= 1
        level = float(np.median(rms[sound:fb])) if fb - sound >= 3 else 0.0
        if fb - sound < 3 or rms[fb] > 1.5 * level:
            continue  # louder at the end than the hesitation: a word, not a fade
        end = release(feats, _t(sound), w["end"])
        fe = min(rms.size, int(round((end - WIN / 2 / SR) * SR / HOP)))
        if fe + 5 > rms.size or rms[fe:fe + 5].max() > max(thr, 0.08 * level):
            continue  # it doesn't fade into a pause: it may run into a word, so leave Whisper's end
        if end - w["end"] > 0.02:
            report["extended"] += 1
            w["end"] = round(end, 3)
            spans.append(w)

    for f in spans:  # move words whose rough timing overlapped the hesitation off it
        for w in words:
            if w is f or is_filler(w["text"]) or _overlap(f["start"], f["end"], w["start"], w["end"]) <= 0:
                continue
            before, after = f["start"] - w["start"], w["end"] - f["end"]
            if before >= after and before > 0:
                w["end"] = round(f["start"], 3)
            elif after > 0:
                w["start"] = round(f["end"], 3)
            else:  # the word's timing sat entirely inside the hesitation: put it just after
                w["start"], w["end"] = round(f["end"], 3), round(f["end"] + 0.05, 3)
    report["found"] = [{"start": f["start"], "end": f["end"]} for f in found]
    return sorted(words + found, key=lambda w: w["start"]), report
