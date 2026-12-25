"""Sentence search: used when configured, and never able to break finding a sentence."""

import os

import pytest

from cut import config, llm, search

SENTS = [{"index": i, "start": float(i), "text": t}
         for i, t in enumerate(["Hi, I am Sam.", "The bread needs an hour to rest.", "It costs seven dollars."])]


def test_search_answers_when_it_is_configured(monkeypatch):
    monkeypatch.setattr(config, "ELASTICSEARCH_URL", "http://search")
    monkeypatch.setattr(search, "best", lambda query, sents: 2)
    assert llm.find_sentence("the price", SENTS) == (2, "search")


def test_a_search_that_fails_leaves_the_keyword_matcher(monkeypatch):
    def down(query, sents):
        raise ConnectionError("offline")
    monkeypatch.setattr(config, "ELASTICSEARCH_URL", "http://search")
    monkeypatch.setattr(search, "best", down)
    assert llm.find_sentence("how long does the bread rest", SENTS) == (1, "keyword")


def test_without_an_address_search_is_never_touched(monkeypatch):
    monkeypatch.setattr(config, "ELASTICSEARCH_URL", "")
    monkeypatch.setattr(search, "best", lambda *a: (_ for _ in ()).throw(AssertionError("searched")))
    assert llm.find_sentence("how long does the bread rest", SENTS) == (1, "keyword")


def test_a_weak_best_match_counts_as_not_found(monkeypatch):
    monkeypatch.setattr(search, "rank", lambda query, sents: [(1, search.MIN_SCORE - 1)])
    assert search.best("electric cars", SENTS) is None
    monkeypatch.setattr(search, "rank", lambda query, sents: [(1, 0.5)])
    assert search.best("resting the dough", SENTS) == 1


@pytest.mark.skipif(not os.environ.get("CUT_TEST_ELASTICSEARCH_URL"), reason="no Elasticsearch to test against")
def test_elasticsearch_finds_the_sentences_of_this_transcript_only(monkeypatch):
    monkeypatch.setattr(config, "ELASTICSEARCH_URL", os.environ["CUT_TEST_ELASTICSEARCH_URL"])
    other = [{"index": 0, "start": 0.0, "text": "Resting is important for athletes."}]
    assert search.matches("rest", other) == [0]
    assert search.matches("resting", SENTS) == [1]  # stemmed, and nothing from the other transcript
    assert search.matches("resting", SENTS) == [1]  # indexing again adds no duplicates
