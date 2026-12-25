"""The transcript cache against a real Redis. Skipped where Redis isn't installed."""

import shutil
import socket
import subprocess
import time

import pytest

from cut import config, transcribe, transcript_cache

pytestmark = pytest.mark.skipif(not shutil.which("redis-server"), reason="redis-server isn't installed")

WORDS = [{"text": "hello", "start": 0.0, "end": 0.4}]


@pytest.fixture(scope="module")
def redis_url(tmp_path_factory):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
                              cwd=tmp_path_factory.mktemp("redis"), stdout=subprocess.DEVNULL)
    time.sleep(0.5)
    yield f"redis://127.0.0.1:{port}/0"
    server.terminate()
    server.wait(10)


@pytest.fixture
def heard(monkeypatch, redis_url):
    """A stand-in speech engine that records each time it has to listen."""
    calls = []
    monkeypatch.setattr(config, "REDIS_URL", redis_url)
    monkeypatch.setattr(config, "TRANSCRIBER", "local")
    monkeypatch.setattr(transcribe, "available_providers", lambda: ["local"])
    monkeypatch.setattr(transcribe, "_local", lambda audio, progress=None: calls.append(audio) or WORDS)
    return calls


def clip(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    return path


def test_the_same_audio_is_transcribed_once_whatever_it_is_called(heard, tmp_path):
    first = transcribe.transcribe(clip(tmp_path, "a.wav", b"one take"))
    again = transcribe.transcribe(clip(tmp_path, "b.wav", b"one take"))
    assert first == again == (WORDS, "local") and len(heard) == 1
    transcribe.transcribe(clip(tmp_path, "c.wav", b"another take"))
    assert len(heard) == 2


def test_a_different_model_listens_again(heard, tmp_path, monkeypatch):
    audio = clip(tmp_path, "a.wav", b"model change")
    transcribe.transcribe(audio)
    monkeypatch.setattr(config, "LOCAL_WHISPER_MODEL", "small.en")
    transcribe.transcribe(audio)
    assert len(heard) == 2


def test_redis_being_down_does_not_stop_transcription(heard, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REDIS_URL", "redis://127.0.0.1:1/0")
    audio = clip(tmp_path, "a.wav", b"no redis")
    assert transcribe.transcribe(audio) == transcribe.transcribe(audio) == (WORDS, "local")
    assert len(heard) == 2


def test_a_cloud_failure_answered_locally_is_not_kept(heard, tmp_path, monkeypatch):
    def down(audio):
        raise RuntimeError("offline")
    monkeypatch.setattr(transcribe, "available_providers", lambda: ["openai", "local"])
    monkeypatch.setattr(transcribe, "_openai", down)
    audio = clip(tmp_path, "a.wav", b"cloud down")
    assert transcribe.transcribe(audio)[1] == transcribe.transcribe(audio)[1] == "local"
    assert len(heard) == 2 and transcript_cache.get(transcript_cache.key(audio)) is None
