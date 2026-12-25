"""How often a command is understood, before and after the fallback, on labelled requests.

    CUT_LLM=local backend/.venv/bin/python bench/intent_eval.py

"Before" is the rule parser. "After" also counts a correct "Did you mean" suggestion for a request
the parser didn't understand: the person still has to accept it. No language model is called, so
this scores retrieval alone. The phrasings were written by one author for this test.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["CUT_LLM"] = "local"
sys.path.insert(0, str(ROOT / "backend"))
from cut import intent, intent_fallback  # noqa: E402


def steps(text: str):
    plan = intent.parse(text)
    return [(s.name, s.args) for s in plan.steps] if plan.ok else None


def score(requests: list, threshold: float) -> dict:
    intent_fallback.MIN_SIMILARITY = threshold
    understood = suggested = wrong_run = wrong_suggestion = 0
    for text, meant in requests:
        did = steps(text)
        if did is not None:
            understood += did == steps(meant)
            wrong_run += did != steps(meant)
            continue
        offer = intent_fallback.suggest(text)
        suggested += offer is not None and steps(offer) == steps(meant)
        wrong_suggestion += offer is not None and steps(offer) != steps(meant)
    n = len(requests)
    return {"requests": n, "before": round(understood / n, 3), "after": round((understood + suggested) / n, 3),
            "parser_ran_something_else": wrong_run, "wrong_suggestions": wrong_suggestion}


def main() -> None:
    data = json.loads((ROOT / "bench" / "intent_requests.json").read_text())
    chosen = intent_fallback.MIN_SIMILARITY
    if "--tune" in sys.argv:
        for threshold in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6):
            inside = score([r for r in data["development"] if r[1]], threshold)
            false = sum(intent_fallback.suggest(t) is not None for t, meant in data["development"] if not meant)
            print(threshold, inside, "out of scope suggested:", false)
        return
    report = {"test": score(data["test"], chosen)}
    report["out_of_scope"] = {
        "requests": len(data["out_of_scope"]),
        "given_a_suggestion": sum(steps(t) is None and intent_fallback.suggest(t) is not None for t in data["out_of_scope"]),
        "run_by_the_parser": sum(steps(t) is not None for t in data["out_of_scope"])}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
