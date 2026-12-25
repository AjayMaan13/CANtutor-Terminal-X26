"""Language requests: Backboard.io when a key is set, the local matcher otherwise or if it fails."""

from cut import config, llm


def test_a_backboard_key_turns_backboard_on_and_no_key_stays_local():
    assert config.llm_choice("auto", "bb-key", "") == "backboard"
    assert config.llm_choice("", "bb-key", "sk-key") == "backboard"  # Backboard first
    assert config.llm_choice("auto", "", "sk-key") == "openai"
    assert config.llm_choice("auto", "", "") == "local"  # no key: nothing leaves this computer
    assert config.llm_choice("local", "bb-key", "") == "local"  # a named choice wins


class _Reply:
    status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return {"content": '{"sentence": 2}'}


SENTS = [{"index": i, "start": float(i), "text": t} for i, t in enumerate(["Hi.", "I edit videos.", "It's free."])]


def test_backboard_is_asked_with_the_key_and_its_answer_is_used(monkeypatch):
    seen = {}

    def post(url, headers, json, timeout):
        seen.update(url=url, key=headers.get("X-API-Key"), model=json.get("model_name"), memory=json.get("memory"))
        return _Reply()
    monkeypatch.setattr(config, "LLM", "backboard")
    monkeypatch.setattr(config, "BACKBOARD_API_KEY", "bb-test")
    monkeypatch.setattr(llm.httpx, "post", post)
    assert llm.find_sentence("the part about the price", SENTS) == (2, "llm")
    assert seen == {"url": f"{config.BACKBOARD_URL}/threads/messages", "key": "bb-test",
                    "model": config.BACKBOARD_MODEL, "memory": "off"}


def test_if_backboard_is_unreachable_the_local_matcher_answers(monkeypatch):
    def down(*a, **k):
        raise llm.httpx.ConnectError("offline")
    monkeypatch.setattr(config, "LLM", "backboard")
    monkeypatch.setattr(config, "BACKBOARD_API_KEY", "bb-test")
    monkeypatch.setattr(llm.httpx, "post", down)
    assert llm.find_sentence("it's free", SENTS) == (2, "keyword")


def test_without_a_key_nothing_is_sent(monkeypatch):
    monkeypatch.setattr(config, "LLM", "local")
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: (_ for _ in ()).throw(AssertionError("sent")))
    assert llm.find_sentence("it's free", SENTS) == (2, "keyword")


def _count_calls(monkeypatch, reply=_Reply):
    calls = []
    monkeypatch.setattr(config, "LLM", "backboard")
    monkeypatch.setattr(config, "BACKBOARD_API_KEY", "bb-test")
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: calls.append(1) or reply())
    return calls


def test_asking_the_same_thing_again_makes_no_call_and_spends_no_budget(monkeypatch):
    calls, spent = _count_calls(monkeypatch), []
    monkeypatch.setattr(llm.guard, "spend", lambda kind: spent.append(kind))
    for _ in range(3):
        assert llm.find_sentence("the part about the price", SENTS) == (2, "llm")
    assert len(calls) == 1 and spent == ["llm"]
    llm.find_sentence("the introduction", SENTS)  # a different question is a new call
    assert len(calls) == 2


def test_a_changed_answer_in_the_callers_hands_does_not_change_the_cache(monkeypatch):
    _count_calls(monkeypatch)
    llm.ask_json("sys", "q")["sentence"] = 99
    assert llm.ask_json("sys", "q") == {"sentence": 2}


def test_a_failed_call_is_not_remembered(monkeypatch):
    def down():
        raise llm.httpx.ConnectError("offline")
    calls = _count_calls(monkeypatch, down)
    assert llm.ask_json("sys", "q") is None and llm.ask_json("sys", "q") is None
    assert len(calls) == 2


def test_the_cache_stays_small(monkeypatch):
    calls = _count_calls(monkeypatch)
    monkeypatch.setattr(llm, "CACHE_SIZE", 2)
    for question in ("a", "b", "c", "a"):  # "a" is the oldest, so asking "c" drops it
        llm.ask_json("sys", question)
    assert len(calls) == 4
