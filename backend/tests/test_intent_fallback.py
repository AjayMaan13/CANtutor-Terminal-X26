"""The "Did you mean" fallback suggests real commands, and never runs one."""

import pytest
from fastapi.testclient import TestClient

import main
from cut import config, intent, intent_fallback, llm

client = TestClient(main.app, base_url="http://localhost")


@pytest.fixture(autouse=True)
def no_editor(monkeypatch):
    """Other tests' editor connections leave an event loop behind that is already closed."""
    monkeypatch.setattr(main, "push_event", lambda *a, **k: None)


def near(monkeypatch, similarity=0.9):
    monkeypatch.setattr(intent_fallback, "retrieve", lambda text: [
        ("kill the gaps", "remove the pauses", similarity), ("subtitles", "add captions", 0.5)])


def test_every_suggestible_command_is_one_the_parser_runs():
    assert [c for c in intent_fallback.EXAMPLES if not intent.parse(c).ok] == []


def test_without_a_model_the_closest_example_is_suggested(monkeypatch):
    near(monkeypatch)
    assert intent_fallback.suggest("skip the waiting") == "remove the pauses"
    near(monkeypatch, similarity=intent_fallback.MIN_SIMILARITY - 0.01)
    assert intent_fallback.suggest("order a pizza") is None


def test_a_model_picks_only_from_what_was_retrieved(monkeypatch):
    near(monkeypatch)
    monkeypatch.setattr(llm, "ask_json", lambda *a: {"command": "add captions"})
    assert intent_fallback.suggest("write it out") == "add captions"
    monkeypatch.setattr(llm, "ask_json", lambda *a: {"command": "export it"})  # not among the retrieved
    assert intent_fallback.suggest("write it out") is None


def test_the_reply_asks_and_nothing_runs(monkeypatch):
    monkeypatch.setattr(config, "INTENT_FALLBACK", True)
    monkeypatch.setattr(intent_fallback, "suggest", lambda text: "remove the pauses")
    ran = []
    monkeypatch.setattr(main, "run_command", lambda *a: ran.append(a))
    reply = client.post("/api/say", json={"text": "skip the waiting"})
    assert reply.status_code == 400 and reply.json()["suggestion"] == "remove the pauses"
    assert "Did you mean “remove the pauses”?" in reply.json()["error"] and ran == []


def test_off_by_default_and_a_broken_fallback_changes_nothing(monkeypatch):
    def broken(text):
        raise ImportError("not installed")
    monkeypatch.setattr(intent_fallback, "suggest", broken)
    for on in (False, True):
        monkeypatch.setattr(config, "INTENT_FALLBACK", on)
        reply = client.post("/api/say", json={"text": "skip the waiting"})
        assert reply.status_code == 400 and reply.json()["suggestion"] is None
