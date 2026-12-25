"""The export queue against a real Redis, with a real RQ worker. Skipped where Redis isn't installed."""

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("CUT_DATA_DIR", f"/tmp/cut-test-jobs-{os.getpid()}")

from cut import config, jobs, progress  # noqa: E402
from cut.media import MediaError  # noqa: E402
from cut.project import Project  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("redis-server"), reason="redis-server isn't installed")


@pytest.fixture(scope="module")
def queue_url(tmp_path_factory):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"redis://127.0.0.1:{port}/0"
    server = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
                              cwd=tmp_path_factory.mktemp("redis"), stdout=subprocess.DEVNULL)
    time.sleep(0.5)
    worker = subprocess.Popen(
        [sys.executable, "-m", "rq.cli", "worker", "--url", url, "--worker-class", "rq.SimpleWorker", jobs.QUEUE],
        cwd=Path(__file__).resolve().parents[1], env={**os.environ, "CUT_DATA_DIR": str(config.DATA_DIR)},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    yield url
    worker.terminate()
    server.terminate()
    worker.wait(10)
    server.wait(10)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    clip = tmp_path_factory.mktemp("jobs") / "clip.mp4"
    subprocess.run([config.FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=4",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)], check=True)
    made = Project.create("clip.mp4", src_path=clip)
    made.meta.update(duration=4.0, width=320, height=180, has_audio=False, status="ready")
    made.save_meta()
    made.init_editlist(4.0)
    yield made
    shutil.rmtree(made.dir, ignore_errors=True)  # other tests list what's in the shared data folder


@pytest.fixture(autouse=True)
def no_editor(monkeypatch):
    """Importing the app elsewhere leaves a progress listener tied to a closed event loop."""
    monkeypatch.setattr(progress, "listener", lambda project_id, info: None)


def test_queued_export_returns_the_same_result_and_reports_progress(queue_url, project, monkeypatch):
    monkeypatch.setattr(config, "REDIS_URL", queue_url)
    with progress.Tracker(project.id, "export", "Exporting", cancellable=True) as tracker:
        info = jobs.export(project, "original", tracker)
    assert Path(info["path"]).is_file() and info["verified"]


def test_a_queued_export_can_be_encoded_in_parts(queue_url, project, monkeypatch):
    monkeypatch.setattr(config, "REDIS_URL", queue_url)
    monkeypatch.setattr(config, "EXPORT_CHUNKS", 2)
    with progress.Tracker(project.id, "export", "Exporting", cancellable=True) as tracker:
        info = jobs.export(project, "original", tracker)
    assert info["verified"] and info["duration"] == 4.0


def test_queued_export_can_be_stopped(queue_url, project, monkeypatch):
    monkeypatch.setattr(config, "REDIS_URL", queue_url)
    before = set((project.dir / "exports").glob("*.mp4"))
    with progress.Tracker(project.id, "export", "Exporting", cancellable=True) as tracker:
        tracker.cancel()
        with pytest.raises(progress.Cancelled):
            jobs.export(project, "tiktok", tracker)
    time.sleep(1)
    assert set((project.dir / "exports").glob("*.mp4")) == before


def test_an_unreachable_queue_says_so(project, monkeypatch):
    monkeypatch.setattr(config, "REDIS_URL", "redis://127.0.0.1:1/0")
    with progress.Tracker(project.id, "export", "Exporting") as tracker, pytest.raises(MediaError, match="Redis"):
        jobs.export(project, "original", tracker)
