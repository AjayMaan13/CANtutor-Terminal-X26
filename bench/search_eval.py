"""Score sentence search on labelled requests: keyword matching, Elasticsearch alone, and with re-ranking.

    ELASTICSEARCH_URL=http://localhost:9200 backend/.venv/bin/python bench/search_eval.py

The transcript and labels (bench/search_queries.json) were written for this test, by one person, so
treat the numbers as a check on this set, not on real footage.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from cut import llm, search  # noqa: E402


def ndcg(ranked: list[int], grades: dict[int, int], k: int = 5) -> float:
    gain = lambda order: sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(order[:k]))
    return gain([grades.get(n, 0) for n in ranked]) / gain(sorted(grades.values(), reverse=True))


def keyword_rank(query: str, sents: list[dict]) -> list[int]:
    """The matcher Cut! uses without a model: repeatedly take its pick."""
    left, order = list(sents), []
    while left and len(order) < 5:
        pick = llm.keyword_sentence(query, left)
        if pick is None:
            break
        order.append(pick)
        left = [s for s in left if s["index"] != pick]
    return order


def main() -> None:
    data = json.loads((ROOT / "bench" / "search_queries.json").read_text())
    sents = [{"index": i, "start": float(i), "text": t} for i, t in enumerate(data["sentences"])]
    rankers = {
        "keyword": lambda q: keyword_rank(q, sents),
        "elasticsearch": lambda q: search.matches(q, sents),
        "elasticsearch+rerank": lambda q: [i for i, _ in search.rank(q, sents)],
    }
    report = {"sentences": len(sents), "queries": len(data["queries"]), "not_in_video": len(data["not_in_video"])}
    search.rank("warm up", sents)  # load the model and index before timing
    for name, ranker in rankers.items():
        scores, first, began = [], 0, time.perf_counter()
        for query, grades in data["queries"]:
            grades = {int(k): v for k, v in grades.items()}
            ranked = ranker(query)
            scores.append(ndcg(ranked, grades))
            first += bool(ranked) and grades.get(ranked[0]) == 2
        report[name] = {"ndcg@5": round(sum(scores) / len(scores), 3), "top1": round(first / len(scores), 3),
                        "ms_per_query": round((time.perf_counter() - began) * 1000 / len(scores), 1)}
    report["wrongly_found"] = {
        "keyword": sum(llm.keyword_sentence(q, sents) is not None for q in data["not_in_video"]),
        "elasticsearch+rerank": sum(search.best(q, sents) is not None for q in data["not_in_video"]),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
