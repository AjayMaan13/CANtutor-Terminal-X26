"""Find the sentence someone means: Elasticsearch narrows the transcript, a cross-encoder orders it.

Optional. Needs `pip install -r requirements-search.txt`, an Elasticsearch 9 at ELASTICSEARCH_URL,
and the re-ranking model (downloaded once, about 90 MB). Point it only at an Elasticsearch you trust:
it stores the transcript's sentences. Any failure here leaves the keyword matcher in charge.
"""
from __future__ import annotations

import hashlib
import logging
from functools import lru_cache

from . import config

log = logging.getLogger("cut.search")

INDEX = "cut-sentences"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
CANDIDATES = 50          # sentences the re-ranker reads
MIN_SCORE = -8.0         # below this the best sentence is treated as "not in the video"


@lru_cache(maxsize=1)
def _client(url: str):
    from elasticsearch import Elasticsearch

    return Elasticsearch(url, request_timeout=5, max_retries=0)


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER)


def _index(es, sents: list[dict]) -> str:
    """Index this transcript's sentences once; returns the id that picks them out."""
    from elasticsearch import helpers

    transcript = hashlib.sha256("\n".join(s["text"] for s in sents).encode()).hexdigest()
    if not es.indices.exists(index=INDEX):
        es.options(ignore_status=400).indices.create(index=INDEX, mappings={"properties": {
            "transcript": {"type": "keyword"}, "n": {"type": "integer"},
            "text": {"type": "text", "analyzer": "english"}}})
    elif es.count(index=INDEX, query={"term": {"transcript": transcript}})["count"] == len(sents):
        return transcript
    helpers.bulk(es, ({"_index": INDEX, "_id": f"{transcript}:{i}", "transcript": transcript, "n": i,
                       "text": s["text"]} for i, s in enumerate(sents)), refresh="wait_for")
    return transcript


def matches(query: str, sents: list[dict], size: int = CANDIDATES) -> list[int]:
    """Positions in `sents` that share words with the query, best first (BM25)."""
    es = _client(config.ELASTICSEARCH_URL)
    transcript = _index(es, sents)
    found = es.search(index=INDEX, size=size, query={"bool": {
        "filter": {"term": {"transcript": transcript}}, "must": {"match": {"text": query}}}})
    return [hit["_source"]["n"] for hit in found["hits"]["hits"]]


def rank(query: str, sents: list[dict]) -> list[tuple[int, float]]:
    """(position in `sents`, score) for the likeliest sentences, best first."""
    candidates = matches(query, sents)
    # A request often shares no word with the sentence it means, so fill up with the rest.
    seen = set(candidates)
    candidates += [i for i in range(len(sents)) if i not in seen][: max(0, CANDIDATES - len(candidates))]
    scores = _reranker().predict([(query, sents[i]["text"]) for i in candidates], show_progress_bar=False)
    return sorted(zip(candidates, map(float, scores)), key=lambda pair: -pair[1])


def best(query: str, sents: list[dict]) -> int | None:
    """The sentence's index, or None if nothing in the transcript is about that."""
    ranked = rank(query, sents)
    return sents[ranked[0][0]]["index"] if ranked and ranked[0][1] >= MIN_SCORE else None
