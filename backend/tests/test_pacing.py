"""Pause shaping and hesitation recovery on synthetic audio with known answers."""
import numpy as np
import pytest

from cut import filler_model, fillers, pacing

SR = 16000


def env_of(segments, total):
    """10 ms loudness frames: speech (0.1) inside segments, room noise (0.0005) elsewhere."""
    env = np.full(int(round(total * 100)), 0.0005, np.float32)
    for a, b in segments:
        env[int(round(a * 100)):int(round(b * 100))] = 0.1
    return env


def kept_between(cuts, a, b):
    return (b - a) - sum(max(0.0, min(b, y) - max(a, x)) for x, y, _ in cuts)


def speech_cut(cuts, segments):
    return sum(max(0.0, min(b, y) - max(a, x)) for a, b in segments for x, y, _ in cuts)


WORDS = [{"text": "Hello", "start": 0.0, "end": 0.5}, {"text": "there.", "start": 0.5, "end": 1.0},
         {"text": "Next,", "start": 3.0, "end": 4.0}, {"text": "and", "start": 6.0, "end": 6.5},
         {"text": "then", "start": 8.0, "end": 9.0}]
SPEECH = [[0.0, 1.0], [3.0, 4.0], [6.0, 6.5], [8.0, 9.0]]


def test_pauses_are_shortened_not_removed_and_speech_is_never_cut():
    env = env_of(SPEECH, 9.0)
    cuts = pacing.plan_cuts(env, WORDS, 9.0)
    assert speech_cut(cuts, SPEECH) == 0
    after_sentence = kept_between(cuts, 1.0, 3.0)
    after_comma = kept_between(cuts, 4.0, 6.0)
    between_words = kept_between(cuts, 6.5, 8.0)
    assert 0.4 <= after_sentence <= 0.6
    assert 0.25 <= after_comma <= 0.4
    assert 0.15 <= between_words <= 0.3
    assert after_sentence > after_comma > between_words
    assert all(r == "dead air" for *_, r in cuts)


@pytest.mark.parametrize("slow,fast", [("relaxed", "natural"), ("natural", "fast")])
def test_pace_scales_every_pause(slow, fast):
    env = env_of(SPEECH, 9.0)
    a = pacing.plan_cuts(env, WORDS, 9.0, pace=pacing.PACES[slow])
    b = pacing.plan_cuts(env, WORDS, 9.0, pace=pacing.PACES[fast])
    for x, y in ((1.0, 3.0), (4.0, 6.0), (6.5, 8.0)):
        assert kept_between(a, x, y) > kept_between(b, x, y)


def test_short_pauses_are_left_alone():
    segs = [[0.0, 1.0], [1.2, 2.0]]
    words = [{"text": "one", "start": 0.0, "end": 1.0}, {"text": "two", "start": 1.2, "end": 2.0}]
    assert pacing.plan_cuts(env_of(segs, 2.0), words, 2.0) == []


def test_hesitation_inside_a_pause_goes_and_the_pause_is_reshaped():
    # "is ... uhhh ... Sam": speech, 0.3 s quiet, 0.8 s hesitation (voiced), 0.3 s quiet, speech.
    segs = [[0.0, 1.0], [1.3, 2.1], [2.4, 3.0]]
    words = [{"text": "is", "start": 0.0, "end": 1.0}, {"text": "uh,", "start": 1.3, "end": 2.1},
             {"text": "Sam", "start": 2.4, "end": 3.0}]
    cuts = pacing.plan_cuts(env_of(segs, 3.0), words, 3.0)
    assert speech_cut(cuts, [[0.0, 1.0], [2.4, 3.0]]) == 0
    assert speech_cut(cuts, [[1.3, 2.1]]) == pytest.approx(0.8, abs=0.011)
    assert 0.2 <= kept_between(cuts, 1.0, 2.4) <= 0.45  # one natural clause-length pause remains


def test_hesitation_glued_to_words_is_cut_exactly():
    segs = [[0.0, 2.0]]
    words = [{"text": "an", "start": 0.0, "end": 0.6}, {"text": "umm", "start": 0.6, "end": 1.3},
             {"text": "instruction", "start": 1.3, "end": 2.0}]
    cuts = pacing.plan_cuts(env_of(segs, 2.0), words, 2.0)
    assert cuts == [(0.6, 1.3, "filler")]


def test_fillers_only_leaves_pauses():
    env = env_of(SPEECH, 9.0)
    words = WORDS[:2] + [{"text": "um", "start": 3.0, "end": 4.0}] + WORDS[3:]
    cuts = pacing.plan_cuts(env, words, 9.0, pauses=False)
    assert cuts == [(3.0, 4.0, "filler")]


def test_lead_in_and_tail_are_trimmed_to_a_beat():
    segs = [[2.0, 3.0]]
    words = [{"text": "Hi.", "start": 2.0, "end": 3.0}]
    cuts = pacing.plan_cuts(env_of(segs, 6.0), words, 6.0)
    assert cuts[0][0] == 0.0 and 0.15 <= 2.0 - cuts[0][1] <= 0.3
    assert cuts[-1][1] == 6.0 and 0.15 <= cuts[-1][0] - 3.0 <= 0.3


# --------------------------------------------------------------------------- hesitation recovery

def vowel(seconds, f0=120.0, formants=(700, 1200)):
    """A held vowel: harmonics of f0 shaped by two fixed formants."""
    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros_like(t)
    for k in range(1, 30):
        f = k * f0
        x += np.exp(-((f - formants[0]) / 300) ** 2) * np.sin(2 * np.pi * f * t)
        x += 0.5 * np.exp(-((f - formants[1]) / 300) ** 2) * np.sin(2 * np.pi * f * t)
    return (0.1 * x / np.abs(x).max()).astype(np.float32)


def wordlike(seconds):
    """Speech-like syllables: a short vowel (its sound different each time), then a hiss."""
    parts, rng = [], np.random.default_rng(1)
    for i in range(int(seconds / 0.1)):
        parts.append(vowel(0.07, f0=110 + 40 * rng.random(), formants=(300 + 600 * rng.random(), 900 + 1500 * rng.random())))
        parts.append((rng.standard_normal(int(0.03 * SR)) * 0.02).astype(np.float32))
    return np.concatenate(parts)


def quiet(seconds):
    return (np.random.default_rng(2).standard_normal(int(seconds * SR)) * 0.0005).astype(np.float32)


def take():
    # word (0-1 s), hesitation glued to it (1-1.8 s), pause, word (2.2-3.2 s)
    return np.concatenate([wordlike(1.0), vowel(0.8), quiet(0.4), wordlike(1.0), quiet(0.3)])


def test_held_sound_is_found_and_words_are_not():
    held = fillers.held_sounds(take())
    assert len(held) == 1
    a, b = held[0]
    assert a == pytest.approx(1.0, abs=0.08) and b == pytest.approx(1.8, abs=0.08)


def test_recovered_only_when_the_model_hears_a_hesitation():
    x = take()
    # Whisper's first pass folded the hesitation into the next word's timing.
    words = [{"text": "so", "start": 0.0, "end": 1.0}, {"text": "today", "start": 1.0, "end": 3.2}]
    # A stand-in for the model: it hears the word before whenever the snippet reaches into it.
    model = lambda s: "Umm..." if s.size / SR <= 0.86 else "So, umm..."
    out, report = fillers.recover(x, words, model)
    assert len(report["found"]) == 1 and report["decodes"] - report["edge_checks"] == 1
    f = next(w for w in out if w.get("recovered"))
    assert f["start"] == pytest.approx(1.0, abs=0.08) and f["end"] == pytest.approx(1.8, abs=0.08)
    today = next(w for w in out if w["text"] == "today")
    assert today["start"] >= f["end"] and today["end"] == 3.2  # moved off the hesitation, text unchanged
    assert [w["text"] for w in out if not w.get("recovered")] == ["so", "today"]

    out, report = fillers.recover(x, words, lambda s: "So...")  # a drawn-out word: keep it
    assert report["found"] == [] and out == words


def test_whisper_filler_is_fitted_to_the_sound():
    x = take()
    words = [{"text": "so", "start": 0.0, "end": 1.0}, {"text": "um", "start": 1.0, "end": 1.2},
             {"text": "today", "start": 2.2, "end": 3.2}]
    calls = []
    out, report = fillers.recover(x, words, lambda s: calls.append(s) or "")
    assert report["decodes"] == report["edge_checks"]  # already known: only its start is checked
    um = next(w for w in out if w["text"] == "um")
    assert um["end"] >= 1.75  # the whole held sound and its fade, not Whisper's short guess
    assert um["end"] <= 2.2  # and never into the next word
    assert um["start"] >= 0.93  # the model didn't hear the word before as part of it: not taken


def test_a_hesitation_runs_from_the_end_of_the_pause_to_the_end_of_its_fade():
    # The vowel glides in for 0.12 s before it settles: that glide is part of the "uhhh".
    glide = np.concatenate([vowel(0.04, f0=100 + 15 * k, formants=(300 + 200 * k, 800 + 400 * k)) for k in range(3)])
    x = np.concatenate([quiet(0.5), wordlike(0.6), quiet(0.08), glide, vowel(0.7), quiet(0.6), wordlike(0.6)])
    words = [{"text": "is", "start": 0.5, "end": 1.1}, {"text": "uh", "start": 1.3, "end": 1.9},
             {"text": "Sam", "start": 2.5, "end": 3.1}]
    heard = []

    def model(seg):
        heard.append(seg.size / SR)
        return "Uhh..."
    out, _ = fillers.recover(x, words, model)
    uh = next(w for w in out if w["text"] == "uh")
    assert uh["start"] == pytest.approx(1.09, abs=0.03)  # from the end of the pause, glide included
    assert uh["end"] == pytest.approx(1.9, abs=0.05)  # not Whisper's guess of 1.9 by luck: see below
    assert uh["end"] - uh["start"] > 0.75


@pytest.mark.parametrize("text,ok", [("Umm...", True), ("Uhh, um.", True), ("Ahhh.", True), ("Mmm.", True),
                                     ("Umm, but...", False), ("So...", False), ("Okay, so, um, yeah.", False),
                                     ("", False), ("Thank you.", False)])
def test_only_pure_hesitations_count(text, ok):
    assert fillers.filler_only(text) is ok


def test_trims_too_small_to_be_worth_a_jump_cut_are_skipped():
    segs = [[0.0, 1.0], [1.45, 2.5]]
    words = [{"text": "one", "start": 0.0, "end": 1.0}, {"text": "two", "start": 1.45, "end": 2.5}]
    env = env_of(segs, 2.5)
    assert pacing.plan_cuts(env, words, 2.5) == []  # would save ~0.2 s for a visible jump
    fast = pacing.plan_cuts(env, words, 2.5, pace=pacing.PACES["fast"])
    assert len(fast) == 1 and speech_cut(fast, segs) == 0


def test_a_hesitation_and_the_pause_after_it_go_in_one_cut():
    # "that, uhh [long pause] turns": two cuts here would be two jumps a moment apart.
    segs = [[0.0, 1.0], [1.0, 1.6], [2.8, 3.5]]
    words = [{"text": "that,", "start": 0.0, "end": 1.0}, {"text": "uh,", "start": 1.0, "end": 1.6},
             {"text": "turns", "start": 2.8, "end": 3.5}]
    cuts = pacing.plan_cuts(env_of(segs, 3.5), words, 3.5)
    assert len(cuts) == 1 and cuts[0][0] == pytest.approx(1.0, abs=0.011)
    assert 0.2 <= kept_between(cuts, 1.0, 2.8) <= 0.4


def test_a_hesitations_fade_is_taken_but_not_a_word_glued_after_it():
    fade = vowel(0.12) * np.linspace(1, 0.05, int(0.12 * SR), dtype=np.float32)
    x = np.concatenate([quiet(0.4), vowel(0.6), fade, quiet(0.4), wordlike(0.5)])
    f = fillers.features(x)
    (a, b), = fillers.held_sounds(x, f)
    assert fillers.release(f, a, b) == pytest.approx(1.12, abs=0.04)  # the fade goes with it

    glued = np.concatenate([quiet(0.4), vowel(0.6), wordlike(0.5), quiet(0.3)])
    f = fillers.features(glued)
    (a, b), = fillers.held_sounds(glued, f)
    # Stops as the next word's sound takes over (its first vowel can blend in for a few frames),
    # not 0.2 s into the word as the fade-follower did before.
    assert fillers.release(f, a, b) <= 1.1


def test_the_pause_left_is_the_pause_you_hear():
    # Whisper starts "turns" 0.14 s before its sound: that silence is kept as a margin next to the
    # word, and it counts towards the pause left after the hesitation, which is the target as heard.
    segs = [[0.0, 1.0], [1.0, 1.6], [2.8, 3.5]]
    words = [{"text": "that,", "start": 0.0, "end": 1.0}, {"text": "uh,", "start": 1.0, "end": 1.6},
             {"text": "turns", "start": 2.66, "end": 3.5}]
    cuts = pacing.plan_cuts(env_of(segs, 3.5), words, 3.5)
    assert len(cuts) == 1 and speech_cut(cuts, [[0.0, 1.0], [2.8, 3.5]]) == 0
    assert kept_between(cuts, 1.6, 2.8) == pytest.approx(pacing.TARGETS["clause"], abs=0.03)


def unsteady(seconds):
    """A hesitation that isn't one held sound ("u-m": the vowel slides into a hum)."""
    shapes = [(700, 1200), (300, 2200), (500, 900)]
    return np.concatenate([vowel(0.04, f0=110 + 3 * k, formants=shapes[k % 3]) for k in range(int(round(seconds / 0.04)))])


def test_a_whisper_filler_that_fades_into_a_pause_keeps_its_whole_fade():
    fade = vowel(0.1, formants=(300, 600)) * np.linspace(1, 0.01, int(0.1 * SR), dtype=np.float32)
    parts = [wordlike(0.6), quiet(0.4), unsteady(0.48), fade, quiet(0.5), wordlike(0.6)]
    edges = np.cumsum([p.size / SR for p in parts])  # where each part ends
    x = np.concatenate(parts)
    assert fillers.held_sounds(x) == []  # not one steady sound: only Whisper knows it's there
    # Whisper's span starts in the pause before it and ends where the fade begins.
    words = [{"text": "is", "start": 0.0, "end": edges[0]}, {"text": "um,", "start": edges[0], "end": edges[2]},
             {"text": "Sam", "start": edges[4], "end": edges[5]}]
    out, report = fillers.recover(x, words, lambda s: "")
    um = next(w for w in out if w["text"] == "um,")
    assert report["extended"] == 1 and um["end"] == pytest.approx(edges[3], abs=0.04)  # the whole fade

    # Running straight into a word, it isn't stretched: the sound after may be the word.
    glued = np.concatenate(parts[:3] + [wordlike(0.6), quiet(0.3)])
    out, report = fillers.recover(glued, words[:2] + [{"text": "Sam", "start": edges[2], "end": edges[2] + 0.5}],
                                  lambda s: "")
    assert next(w for w in out if w["text"] == "um,")["end"] == edges[2] and report["extended"] == 0


def test_a_classifier_can_judge_held_sounds_instead_of_decoding_them():
    x = take()
    words = [{"text": "so", "start": 0.0, "end": 1.0}, {"text": "today", "start": 1.0, "end": 3.2}]

    def decode(snippet):  # only asked where a filler starts, never whether the sound is one
        return ""
    heard = []
    out, report = fillers.recover(x, words, decode, classify=lambda s: heard.append(s.size / SR) or True)
    assert heard == [pytest.approx(0.8, abs=0.1)] and len(report["found"]) == 1
    out, report = fillers.recover(x, words, decode, classify=lambda s: False)
    assert report["found"] == [] and out == words


def test_the_shipped_classifier_weights_fit_the_network():
    w = filler_model._weights()
    width = w["mean"].shape[0]
    assert w["w1"].shape == (w["b1"].shape[0], width) and w["w2"].shape == (1, w["b1"].shape[0])
    assert np.isfinite(filler_model.score(np.zeros(width, np.float32)))
