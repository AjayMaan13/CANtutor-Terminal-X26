"""Export progress is measured, never reaches 100% before the file is checked, and can be stopped."""

import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

os.environ.setdefault("CUT_DATA_DIR", f"/tmp/cut-test-{os.getpid()}")
os.environ["CUT_TRANSCRIBER"] = "none"

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from cut import progress  # noqa: E402
from cut.project import store  # noqa: E402


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("progress") / "long take.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=960x540:rate=30:duration=20",
                    "-f", "lavfi", "-i", "sine=frequency=300:duration=20", "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def client(clip):
    os.environ["CUT_LIBRARY_DIRS"] = str(clip.parent)  # /api/import only opens files from library folders
    with TestClient(main.app, base_url="http://localhost") as c:
        assert c.post("/api/import", json={"path": str(clip)}).status_code == 200
        end = time.time() + 60
        while store.current().meta.get("status") != "ready" and time.time() < end:
            time.sleep(0.2)
        yield c


@pytest.fixture
def seen(monkeypatch):
    log: list = []
    real = progress.listener
    monkeypatch.setattr(progress, "listener", lambda pid, info: (log.append(info), real(pid, info)))
    return log


def test_export_reports_real_progress_then_checks_the_file(client, seen):
    body = client.post("/api/cmd/export", json={"args": {"platform": "original"}}).json()
    assert body["ok"], body
    reports = [r for r in seen if r and r["stage"] == "export"]
    measured = [r["done"] for r in reports if r["done"] is not None]
    assert len(measured) >= 2 and measured == sorted(measured)  # moves forward, from ffmpeg's own counter
    assert max(measured) < 1.0  # never "100%" while the file is unchecked
    assert reports[-1]["label"] == "Checking the file" and reports[-1]["done"] is None
    assert seen[-1] is None  # finished: the bar goes away only after the check
    assert all(r["eta"] is None or r["eta"] >= 0 for r in reports)
    assert body["result"]["verified"]


def test_export_can_be_stopped_and_leaves_nothing_behind(client, seen):
    before = {p.name for p in (store.current().dir / "exports").glob("*")}
    result = {}
    t = threading.Thread(target=lambda: result.update(
        client.post("/api/cmd/export", json={"args": {"platform": "youtube"}}).json()))
    t.start()
    end = time.time() + 30
    while not (progress.current(store.current().id) or {}).get("done") and time.time() < end:
        time.sleep(0.05)
    assert client.post("/api/export/cancel").json()["ok"]
    t.join(60)
    assert not result["ok"] and "stopped" in result["error"].lower()
    assert {p.name for p in (store.current().dir / "exports").glob("*")} == before
    assert progress.current(store.current().id) is None
    assert client.post("/api/export/cancel").status_code == 409  # nothing running now
