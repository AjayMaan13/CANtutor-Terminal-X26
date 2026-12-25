"""End to end: import a generated clip, drive commands like VoiceOS would, export with ffmpeg."""

import json
import os
import subprocess
import time
from pathlib import Path

import pytest
from starlette.websockets import WebSocketDisconnect

TMP = Path(os.environ.setdefault("CUT_DATA_DIR", f"/tmp/cut-test-{os.getpid()}"))
os.environ["CUT_TRANSCRIBER"] = "none"

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from cut.commands import live  # noqa: E402
from cut.project import store  # noqa: E402

WORDS = [
    {"text": "Hey", "start": 0.2, "end": 0.5}, {"text": "um", "start": 0.6, "end": 0.9},
    {"text": "the", "start": 1.0, "end": 1.1}, {"text": "price", "start": 1.15, "end": 1.5},
    {"text": "is", "start": 1.55, "end": 1.65}, {"text": "wild.", "start": 1.7, "end": 2.1},
    {"text": "Check", "start": 4.2, "end": 4.5}, {"text": "this", "start": 4.55, "end": 4.8},
    {"text": "out.", "start": 4.85, "end": 5.2},
]


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("media") / "clip.mp4"
    # 6 s of test pattern; tone 0-2.2 s, silence 2.2-4.1 s, tone 4.1-6 s.
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=6",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
        "-filter_complex", "[1:a]volume='if(between(t,2.2,4.1),0,1)':eval=frame[a]",
        "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(path),
    ], check=True)
    os.environ["CUT_LIBRARY_DIRS"] = str(path.parent)  # /api/import only opens files from library folders
    return path


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app, base_url="http://localhost") as c:
        yield c


def wait_ready(client, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        st = client.get("/api/state").json()
        if st["project"] and st["project"]["status"] in ("ready", "error"):
            return st
        time.sleep(0.2)
    raise AssertionError("processing timed out")


def cmd(client, _cmd, **args):
    return client.post(f"/api/cmd/{_cmd}", json={"args": args})


def test_full_flow(client, clip):
    r = client.post("/api/import", json={"path": str(clip)})
    assert r.status_code == 200, r.text
    st = wait_ready(client)
    assert st["project"]["status"] == "ready", st["project"]
    assert any(2.0 < a < 2.6 and 3.8 < b < 4.3 for a, b in st["silences"]), st["silences"]

    proj = store.current()
    proj.transcript = {"status": "done", "words": WORDS, "provider": "test"}
    proj.save_transcript()

    # No playhead yet -> actionable error.
    r = cmd(client, "cut_here")
    assert r.status_code == 400 and "press play" in r.json()["error"]

    # Paused at 3.0 s: "cut" snaps into the pause.
    live.playhead = {"src": 3.0, "out": 3.0, "playing": False, "received": time.monotonic()}
    r = cmd(client, "cut_here")
    body = r.json()
    assert body["ok"], body
    assert body["card"][0]["type"] == "header"
    assert 2.0 <= body["result"]["cut_at"] <= 4.2

    r = cmd(client, "remove_fillers", include_silence=True)
    assert r.json()["ok"], r.json()
    assert r.json()["result"]["fillers_removed"] == 1
    assert r.json()["result"]["duration_after"] < 5.0

    live.playhead = {"src": 1.2, "out": 0.9, "playing": False, "received": time.monotonic()}
    assert cmd(client, "zoom_here").json()["ok"]
    assert cmd(client, "caption_here", text="bro what").json()["ok"]
    assert cmd(client, "set_caption_style", preset="tiktok", highlight="yellow", punchlines=True).json()["ok"]
    assert cmd(client, "make_hook", query="check this out").json()["ok"]
    assert cmd(client, "reframe", aspect="9:16").json()["ok"]

    # Undo / redo round-trip.
    before = client.get("/api/state").json()["editlist"]
    assert cmd(client, "undo").json()["ok"]
    assert client.get("/api/state").json()["editlist"]["aspect"] == "source"
    assert cmd(client, "redo").json()["ok"]
    assert client.get("/api/state").json()["editlist"] == before

    # Style learning: save, then apply on the same project is idempotent-ish but must succeed.
    assert cmd(client, "save_style", name="usual").json()["ok"]
    assert cmd(client, "apply_style", name="usual").json()["ok"]

    st = client.get("/api/state").json()
    planned = st["plan"]["out_duration"]

    r = cmd(client, "export", platform="tiktok")
    body = r.json()
    assert body["ok"], body
    out = Path(body["result"]["path"])
    assert out.exists()
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(out)],
        capture_output=True, text=True, check=True).stdout)
    v = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert (int(v["width"]), int(v["height"])) == (1080, 1920)
    assert abs(float(probe["format"]["duration"]) - planned) < 0.35


def test_style_observe_suggests_after_repeats(client):
    for _ in range(2):
        r = client.post("/api/style/observe", json={"transcript": "remove the dead air and add yellow captions",
                                                     "tools": [{"tool": "com.cantutor.cut.remove_fillers", "status": "done"},
                                                               {"tool": "set_caption_style", "status": "done"}]})
        assert r.json()["ok"]
    assert "remove_fillers" in r.json()["habits"]


def test_other_websites_are_refused(client):
    evil = {"origin": "https://evil.example"}
    assert client.get("/api/state", headers=evil).status_code == 403
    assert client.post("/api/upload", headers=evil, files={"file": ("a.mp4", b"x")}).status_code == 403
    assert client.get("/api/state", headers={"origin": "null"}).status_code == 403
    assert client.get("/api/state", headers={"host": "evil.example:8000"}).status_code == 403
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"host": "localhost", **evil}):
            pass


def test_editor_origin_is_allowed(client):
    ours = {"origin": "http://localhost:3000"}
    r = client.get("/api/state", headers=ours)
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == ours["origin"]
    with client.websocket_connect("/ws", headers={"host": "localhost:8000", **ours}) as ws:
        assert ws.receive_json()["type"] == "state"


def test_non_videos_are_never_copied(client, tmp_path):
    projects = lambda: set(TMP.glob("*/source.*"))  # noqa: E731
    before = projects()
    for name, expected in (("secret.txt", 400), ("secret", 400), ("fake.mp4", 403)):  # 403: outside the library
        (tmp_path / name).write_text("not a video")
        assert client.post("/api/import", json={"path": str(tmp_path / name)}).status_code == expected, name
    # Inside a library folder it gets as far as being probed, and a fake video is still refused.
    os.environ["CUT_LIBRARY_DIRS"] = str(tmp_path)
    assert client.post("/api/import", json={"path": str(tmp_path / "fake.mp4")}).status_code == 400
    assert client.post("/api/upload", files={"file": ("a.txt", b"x")}).status_code == 400
    assert projects() == before

    # An upload that turns out not to be a video is deleted once probing fails.
    pid = client.post("/api/upload", files={"file": ("bad.mp4", b"not a video")}).json()["id"]
    assert wait_ready(client)["project"]["status"] == "error"
    assert not (TMP / pid / "source.mp4").exists()


def test_sample_endpoint_imports_the_demo_clip(client, clip, monkeypatch):
    import main as app_main
    monkeypatch.setattr(app_main, "SAMPLE_CLIP", clip)
    r = client.post("/api/sample")
    assert r.status_code == 200, r.text
    st = wait_ready(client)
    assert st["project"]["filename"] == clip.name


def test_sample_endpoint_without_a_clip(client, tmp_path, monkeypatch):
    import main as app_main
    monkeypatch.setattr(app_main, "SAMPLE_CLIP", tmp_path / "missing.mp4")
    monkeypatch.setattr(app_main.sys, "platform", "linux")  # don't try to generate one
    r = client.post("/api/sample")
    assert r.status_code == 404 and "own video" in r.json()["detail"]
