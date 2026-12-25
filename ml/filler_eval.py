"""End to end: what the app finds with the Whisper check and with the classifier, on unheard voices.

Same takes, same first pass; only the hesitation check differs. Synthesized speech (macOS `say`).

    backend/.venv/bin/python ml/filler_eval.py [takes per voice]
"""
from __future__ import annotations

import json
import sys
import time

from filler_classifier import ROOT, TEST_VOICES, TEST_WORDS, takes  # sets up the import path

from cut import filler_model, fillers, transcribe  # noqa: E402
from cut.timeline import is_filler  # noqa: E402


def overlap(a, b) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    model = transcribe.local_model()
    checks = {"whisper_decode": None, "classifier": lambda s: filler_model.is_hesitation(model, s)}
    tally = {name: {"found": 0, "right": 0, "said": 0, "seconds": 0.0} for name in ("first_pass", *checks)}
    truth = 0
    for voice in TEST_VOICES:
        for audio, spans in takes(voice, count, 3, TEST_WORDS):
            truth += len(spans)
            first, _ = transcribe.transcribe_samples(audio, recover=False)
            results = {"first_pass": (first, 0.0)}
            for name, classify in checks.items():
                began = time.perf_counter()
                words, _ = fillers.recover(audio, first, transcribe.decode_snippet,
                                           decode_words=transcribe.decode_words, classify=classify)
                results[name] = (words, time.perf_counter() - began)
            for name, (words, seconds) in results.items():
                marked = [(w["start"], w["end"]) for w in words if is_filler(w["text"])]
                t = tally[name]
                t["found"] += sum(1 for a in spans if sum(overlap(a, m) for m in marked) >= 0.5 * (a[1] - a[0]))
                t["right"] += sum(1 for m in marked if sum(overlap(a, m) for a in spans) >= 0.5 * (m[1] - m[0]))
                t["said"] += len(marked)
                t["seconds"] += seconds
    report = {"audio": "synthetic (macOS say, slowed)", "voices": len(TEST_VOICES), "takes": count * len(TEST_VOICES),
              "hesitations": truth}
    for name, t in tally.items():
        report[name] = {"recall": round(t["found"] / truth, 3), "precision": round(t["right"] / max(1, t["said"]), 3),
                        "check_seconds": round(t["seconds"], 1)}
    print(json.dumps(report, indent=2))
    (ROOT / "ml" / "end_to_end.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
