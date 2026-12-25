"""Abuse protection: rate limits, API token, body caps, spend budgets, startup safety."""

import os
from pathlib import Path

import pytest

os.environ.setdefault("CUT_DATA_DIR", f"/tmp/cut-test-guard-{os.getpid()}")
os.environ["CUT_TRANSCRIBER"] = "none"

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

import main  # noqa: E402
from cut import config, guard, llm, transcribe  # noqa: E402

TOKEN = "t" * 32


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    guard.reset()
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MIN", 1_000_000)
    monkeypatch.setattr(config, "RATE_LIMIT_HEAVY_PER_MIN", 1_000_000)
    yield
    guard.reset()


@pytest.fixture
def client():
    with TestClient(main.app, base_url="http://localhost") as c:
        yield c


# ------------------------------------------------------------------ rate limits

def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MIN", 5)
    codes = [client.get("/api/state").status_code for _ in range(8)]
    assert codes[:5] == [200] * 5 and codes[5:] == [429] * 3
    assert client.get("/api/state").headers["retry-after"] == "60"


def test_heavy_routes_have_a_tighter_limit(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_HEAVY_PER_MIN", 2)
    codes = [client.post("/api/import", json={"path": "nope.mp4"}).status_code for _ in range(4)]
    assert 429 not in codes[:2] and codes[2:] == [429, 429]
    assert client.get("/api/state").status_code == 200  # ordinary routes are unaffected


# ------------------------------------------------------------------ API token

def test_token_required_when_set(client, monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", TOKEN)
    assert client.get("/api/state").status_code == 401
    assert client.get("/api/state", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/state", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    assert client.get("/api/state", headers={"X-Cut-Token": TOKEN}).status_code == 200
    assert client.get(f"/api/state?token={TOKEN}").status_code == 200


def test_token_not_needed_for_preflight(client, monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", TOKEN)
    r = client.options("/api/state", headers={"Origin": "http://localhost:3000",
                                              "Access-Control-Request-Method": "GET"})
    assert r.status_code != 401


def test_wrong_tokens_lock_the_client_out(client, monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", TOKEN)
    monkeypatch.setattr(config, "AUTH_FAILS_PER_MIN", 3)
    codes = [client.get("/api/state").status_code for _ in range(4)]
    assert codes == [401, 401, 401, 429]
    # even the right token is refused while locked out
    assert client.get("/api/state", headers={"X-Cut-Token": TOKEN}).status_code == 429


def test_websocket_needs_token(client, monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", TOKEN)
    host = {"host": "localhost:8000"}  # the test client would otherwise say "testserver"
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers=host):
            pass
    with client.websocket_connect(f"/ws?token={TOKEN}", headers=host) as ws:
        ws.send_json({"type": "playhead", "t": 1.0})


def test_docs_are_not_exposed(client):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


# ------------------------------------------------------------------ body size

def test_oversized_json_is_refused(client):
    big = {"path": "x" * (int(config.MAX_BODY_KB * 1024) + 10)}
    assert client.post("/api/import", json=big).status_code == 413


def test_oversized_upload_is_refused(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0.01)  # ~10 KB
    r = client.post("/api/upload", files={"file": ("a.mp4", b"0" * 200_000, "video/mp4")})
    assert r.status_code == 413


def test_chunked_body_cannot_dodge_the_cap(client):
    def chunks():
        for _ in range(int(config.MAX_BODY_KB) + 4):
            yield b"x" * 1024
    r = client.post("/api/import", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_safe_headers(client):
    r = client.get("/api/state")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"


# ------------------------------------------------------------------ import is limited to library folders

def test_import_outside_library_is_forbidden(client, tmp_path, monkeypatch):
    monkeypatch.delenv("CUT_IMPORT_ANYWHERE", raising=False)
    monkeypatch.setenv("CUT_LIBRARY_DIRS", str(tmp_path / "library"))
    (tmp_path / "library").mkdir()
    outside = tmp_path / "elsewhere.mp4"
    outside.write_bytes(b"0")
    assert client.post("/api/import", json={"path": str(outside)}).status_code == 403


# ------------------------------------------------------------------ spend budgets

def test_paid_transcription_limits(monkeypatch):
    monkeypatch.setattr(config, "PAID_STT_CALLS_PER_HOUR", 2)
    assert guard.spend("stt", 1) is None
    assert guard.spend("stt", 1) is None
    assert "hourly" in guard.spend("stt", 1)


def test_long_clips_never_go_to_paid_stt(monkeypatch):
    monkeypatch.setattr(config, "PAID_STT_MAX_MINUTES_PER_CLIP", 10)
    assert "paid-transcription limit" in guard.spend("stt", 45)


def test_daily_minutes(monkeypatch):
    monkeypatch.setattr(config, "PAID_STT_MINUTES_PER_DAY", 10)
    assert guard.spend("stt", 6) is None
    assert "minutes" in guard.spend("stt", 6)


def test_llm_and_memory_budgets(monkeypatch):
    monkeypatch.setattr(config, "PAID_LLM_CALLS_PER_HOUR", 1)
    monkeypatch.setattr(config, "PAID_MEMORY_WRITES_PER_HOUR", 1)
    assert guard.spend("llm") is None and guard.spend("llm")
    assert guard.spend("memory") is None and guard.spend("memory")
    with pytest.raises(ValueError):
        guard.spend("bogus")


def test_blocked_budget_skips_paid_stt_and_falls_back(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(config, "PAID_STT_CALLS_PER_HOUR", 0)
    monkeypatch.setattr(transcribe, "available_providers", lambda: ["backboard", "local"])
    monkeypatch.setattr(transcribe, "_backboard", lambda *a, **k: calls.append("paid") or ([], ""))
    monkeypatch.setattr(transcribe, "_local", lambda *a, **k: ([{"text": "hi", "start": 0, "end": 1}], "en"))
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"0")
    result = transcribe.transcribe(audio, duration=60)
    assert calls == []  # the paid provider was never called
    assert result  # the free one still produced something


def test_llm_budget_blocks_the_call(monkeypatch):
    monkeypatch.setattr(config, "PAID_LLM_CALLS_PER_HOUR", 0)
    monkeypatch.setattr(config, "BACKBOARD_API_KEY", "k" * 20, raising=False)
    assert llm.ask_json("sys", "hello") is None


# ------------------------------------------------------------------ secrets and startup safety

def test_scrub_removes_keys(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", TOKEN)
    assert TOKEN not in guard.scrub(f"failed with token {TOKEN}")


def test_refuses_to_start_exposed_without_token(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "")
    monkeypatch.setattr(config, "ALLOW_INSECURE", False)
    monkeypatch.setattr(config, "ALLOWED_HOSTS", ["localhost", "cut.example.com"])
    with pytest.raises(RuntimeError, match="CUT_API_TOKEN"):
        guard.check_exposure()
    monkeypatch.setattr(config, "API_TOKEN", TOKEN)
    guard.check_exposure()  # fine once a token is set


def test_short_token_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "short")
    with pytest.raises(RuntimeError, match="16"):
        guard.check_exposure()


def test_loopback_only_needs_no_token(monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "")
    monkeypatch.setattr(config, "ALLOWED_HOSTS", ["localhost", "127.0.0.1"])
    monkeypatch.setattr(config, "CORS_ORIGINS", ["http://localhost:3000"])
    guard.check_exposure()


def test_routes_added_after_the_guard_are_covered():
    heavy, limit = guard._is_heavy, guard.Guard._body_limit
    assert heavy("POST", "/api/transcribe") and heavy("POST", "/api/cmd/make_short")
    assert limit("POST", "/api/voice") > limit("POST", "/api/say")  # a recording is bigger than a sentence


def test_typed_exports_count_against_the_heavy_limit(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_HEAVY_PER_MIN", 1)
    codes = [client.post("/api/say", json={"text": "export for tiktok"}).status_code for _ in range(2)]
    assert codes[1] == 429 and codes[0] != 429


def test_responses_carry_security_headers(client):
    headers = client.get("/api/health").headers
    assert headers["x-frame-options"] == "DENY" and "frame-ancestors 'none'" in headers["content-security-policy"]
    assert "microphone" not in headers["permissions-policy"]  # push-to-talk needs it
