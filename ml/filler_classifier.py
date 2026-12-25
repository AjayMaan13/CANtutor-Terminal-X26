"""Train and score a small "is this held sound a hesitation?" classifier.

The current detector (cut/fillers.py) asks Whisper to decode each held sound. This trains a small
PyTorch network on Whisper's encoder output for the same sound, and compares the two on voices
the network never heard. All audio is synthesized with macOS `say` and slowed down, so the results say nothing
about real speakers until scored on real recordings.

    backend/.venv/bin/python ml/filler_classifier.py [--save]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from cut import config, filler_model, fillers, transcribe  # noqa: E402

SR = 16000
CACHE = Path(tempfile.gettempdir()) / "cut-say-cache"
TRAIN_VOICES = ["Samantha", "Fred", "Kathy", "Ralph", "Junior", "Karen", "Rishi", "Aman", "Eddy (English (US))",
                "Flo (English (US))", "Grandma (English (US))", "Grandpa (English (US))", "Reed (English (US))",
                "Rocko (English (US))", "Sandy (English (US))", "Shelley (English (US))"]
# No training voice has a variant here (the US and UK "Flo", "Reed" and so on are near-twins).
TEST_VOICES = ["Daniel", "Moira", "Tessa", "Tara"]
FILLERS = ["uhhh", "ummm", "uhh", "umm", "um", "uh", "errr", "erm", "hmmm", "mmmm"]
WORDS = ["so", "now", "who", "moon", "see", "the", "a", "I", "no", "okay", "yeah", "two", "more", "all", "are", "low",
         "my name is Sam", "hello everyone", "today we are going", "to show you", "how this works", "really well",
         "the main reason", "on the screen", "editing video", "alone", "away", "arrow", "open", "over", "easy"]


# The test takes wrap the hesitations in words the network never saw.
TEST_WORDS = ["well", "then", "you", "how", "be", "go", "or", "our", "me", "new", "show", "there", "four", "into",
              "thanks for watching", "let me explain", "the next step", "press the button", "it is ready",
              "a long time ago", "over here", "okay then", "ahead", "around", "other", "only", "even"]


# System voices say "uh" too briefly to be a held sound, so every piece (words and hesitations alike,
# so slowness gives nothing away) is slowed by a random amount.
TEMPOS = [0.5, 0.6, 0.7, 0.8]


@lru_cache(maxsize=None)
def say(voice: str, text: str, tempo: float = 1.0) -> np.ndarray:
    """One synthesized piece, silence trimmed and slowed; the `say` output is cached on disk."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (hashlib.sha256(f"{voice}|{text}".encode()).hexdigest() + ".aiff")
    if not path.exists():
        subprocess.run(["say", "-v", voice, "-o", str(path), text], check=True, timeout=60)
    audio = transcribe.pcm16k(path)
    loud = np.flatnonzero(np.abs(audio) > 0.01)
    audio = audio[loud[0]:loud[-1] + 1] if loud.size else audio[:0]
    if tempo == 1.0 or not audio.size:
        return audio
    slowed = subprocess.run([config.FFMPEG, "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                             "-af", f"atempo={tempo}", "-f", "f32le", "-"],
                            input=audio.tobytes(), capture_output=True, check=True, timeout=60).stdout
    return np.frombuffer(slowed, np.float32)


def takes(voice: str, count: int, seed: int, words: list[str] = WORDS) -> list[tuple[np.ndarray, list[tuple[float, float]]]]:
    """Sentences glued from pieces, so where each hesitation sits is known exactly."""
    r = random.Random(f"{seed}-{voice}")
    out = []
    for _ in range(count):
        texts = []
        for _ in range(4):
            texts.append(r.choice(words))
            if r.random() < 0.8:
                texts.append(r.choice(FILLERS))
        audio, spans, at = [np.zeros(SR // 4, np.float32)], [], 0.25
        for text in texts:
            piece = say(voice, text, r.choice(TEMPOS))
            if not piece.size:  # this voice says nothing for that spelling
                continue
            if text in FILLERS:
                spans.append((at, at + piece.size / SR))
            gap = np.zeros(int(SR * r.choice([0.0, 0.05, 0.15, 0.35])), np.float32)
            audio += [piece, gap]
            at += (piece.size + gap.size) / SR
        out.append((np.concatenate(audio), spans))
    return out


def candidates(voices: list[str], count: int, seed: int, words: list[str] = WORDS) -> list[tuple[np.ndarray, int]]:
    """(snippet, is_hesitation) for every held sound the detector would have to judge."""
    with ThreadPoolExecutor(6) as pool:
        batches = list(pool.map(lambda v: takes(v, count, seed, words), voices))
    out = []
    for batch in batches:
        for audio, spans in batch:
            for a, b in fillers.held_sounds(audio):
                inside = sum(max(0.0, min(b, y) - max(a, x)) for x, y in spans) / max(b - a, 1e-6)
                if inside >= 0.5 or inside <= 0.1:
                    out.append((audio[int(a * SR): int(b * SR)], int(inside >= 0.5)))
    return out


def embed(snippet: np.ndarray) -> np.ndarray:
    return filler_model.embed(transcribe.local_model(), snippet)


def scores(truth: list[int], guess: list[bool]) -> dict:
    hit = sum(1 for t, g in zip(truth, guess) if t and g)
    precision, recall = hit / max(1, sum(guess)), hit / max(1, sum(truth))
    return {"precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3)}


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--save", action="store_true", help="write the weights the app uses")
    args.add_argument("--takes", type=int, default=30)
    opts = args.parse_args()

    train, test = candidates(TRAIN_VOICES, opts.takes, 1), candidates(TEST_VOICES, 2 * opts.takes, 2, TEST_WORDS)
    print(f"{len(train)} training sounds, {len(test)} test sounds", flush=True)
    # Everything that runs Whisper happens before PyTorch is imported: with both loaded, the
    # encoder deadlocked on macOS.
    train_x = np.stack([embed(s) for s, _ in train])
    began = time.perf_counter()
    test_x = np.stack([embed(s) for s, _ in test])
    embed_ms = (time.perf_counter() - began) * 1000 / len(test)
    began = time.perf_counter()
    old = [fillers.filler_only(transcribe.decode_snippet(s)) for s, _ in test]
    old_ms = (time.perf_counter() - began) * 1000 / len(test)

    import torch

    torch.manual_seed(0)
    x = torch.tensor(train_x)
    y = torch.tensor([float(t) for _, t in train])
    truth = [t for _, t in test]

    mean, std = x.mean(0), x.std(0) + 1e-5
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                              torch.nn.Linear(64, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    for _ in range(100):
        for batch in torch.randperm(len(y)).split(64):
            optimizer.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net((x[batch] - mean) / std)[:, 0], y[batch]).backward()
            optimizer.step()
    net.eval()

    with torch.no_grad():
        new = [bool(v > 0) for v in net((torch.tensor(test_x) - mean) / std)[:, 0]]

    report = {"audio": "synthetic (macOS say, slowed)", "train_sounds": len(train), "test_sounds": len(test),
              "test_hesitations": sum(truth), "train_voices": len(TRAIN_VOICES), "test_voices": len(TEST_VOICES),
              "whisper_decode": {**scores(truth, old), "ms_per_sound": round(old_ms)},
              "classifier": {**scores(truth, new), "ms_per_sound": round(embed_ms)}}
    print(json.dumps(report, indent=2))
    (ROOT / "ml" / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    if opts.save:
        np.savez_compressed(filler_model.WEIGHTS, mean=mean.numpy(), std=std.numpy(),
                            w1=net[0].weight.detach().numpy(), b1=net[0].bias.detach().numpy(),
                            w2=net[3].weight.detach().numpy(), b2=net[3].bias.detach().numpy())


if __name__ == "__main__":
    main()
