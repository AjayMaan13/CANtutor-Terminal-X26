"""An export encoded in parts and joined must match the same export encoded in one go."""

import os
import re
import shutil
import subprocess

import numpy as np
import pytest

os.environ.setdefault("CUT_DATA_DIR", f"/tmp/cut-test-chunks-{os.getpid()}")

from cut import config, progress, render, transcribe  # noqa: E402
from cut.project import Project  # noqa: E402

SECONDS = 12.0


@pytest.fixture(autouse=True)
def no_editor(monkeypatch):
    monkeypatch.setattr(progress, "listener", lambda project_id, info: None)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    clip = tmp_path_factory.mktemp("chunks") / "clip.mp4"
    subprocess.run([config.FFMPEG, "-y", "-v", "error",
                    "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=30:duration={SECONDS}",
                    "-f", "lavfi", "-i", f"aevalsrc=sin(2*PI*(200+40*t)*t):d={SECONDS}",  # rising tone: shifts show
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)], check=True)
    made = Project.create("clip.mp4", src_path=clip)
    made.meta.update(duration=SECONDS, width=320, height=180, has_audio=True, status="ready")
    made.save_meta()
    made.init_editlist(SECONDS)
    made.mutate("edit", lambda el: el["edits"].extend([
        {"id": "c1", "type": "cut", "start": 2.0, "end": 3.0, "reason": "deleted"},
        {"id": "c2", "type": "cut", "start": 6.0, "end": 6.5, "reason": "deleted"},
        {"id": "t1", "type": "caption", "start": 3.5, "end": 9.0, "text": "across the join"},
        {"id": "z1", "type": "zoom", "at": 8.0, "duration": 2.0, "scale": 1.4}]))
    yield made
    shutil.rmtree(made.dir, ignore_errors=True)


def test_parts_cover_the_plan_exactly_once():
    pieces = [{"src_start": 0.0, "src_end": 50.0, "rate": 1.0, "zoom": 1.0},
              {"src_start": 60.0, "src_end": 70.0, "rate": 2.0, "zoom": 1.0}]
    parts = render.split_pieces(pieces, 4)
    assert len(parts) == 4
    flat = [p for _, group in parts for p in group]
    assert sum(render._length(p) for p in flat) == pytest.approx(55.0)
    assert [offset for offset, _ in parts] == pytest.approx([0.0, 13.75, 27.5, 41.25], abs=0.05)
    for a, b in zip(flat, flat[1:]):
        assert b["src_start"] == pytest.approx(a["src_end"]) or (a["src_end"], b["src_start"]) == (50.0, 60.0)
    # joins made by splitting aren't faded; the real cut between the two pieces still is
    assert flat[0]["fade_out"] is False and flat[1]["fade_in"] is False
    assert flat[-2].get("fade_out", True) and flat[-1].get("fade_in", True)


def test_a_short_plan_is_not_split_into_slivers():
    piece = {"src_start": 0.0, "src_end": 1.5, "rate": 1.0, "zoom": 1.0}
    assert len(render.split_pieces([piece], 8)) == 1


def psnr(a: str, b: str) -> float:
    out = subprocess.run([config.FFMPEG, "-i", a, "-i", b, "-lavfi", "psnr", "-f", "null", "-"],
                         capture_output=True, text=True, check=True).stderr
    value = re.search(r"average:(\S+)", out).group(1)
    return float("inf") if value == "inf" else float(value)


def test_split_export_looks_and_sounds_like_the_single_pass_one(project, tmp_path):
    whole = render.export(project, "original")
    kept = shutil.copy(whole["path"], tmp_path / "whole.mp4")
    seen = []

    class Tracker:
        def update(self, done=None, label=None):
            seen.append(done)

    parts = render.export(project, "original", Tracker(), chunks=3)
    assert parts["verified"] and parts["duration"] == whole["duration"]
    assert psnr(str(kept), parts["path"]) > 35  # same frames, captions and zoom at the same moments
    a, b = transcribe.pcm16k(kept), transcribe.pcm16k(parts["path"])
    n = min(a.size, b.size)
    assert abs(a.size - b.size) < 0.1 * 16000 and np.corrcoef(a[:n], b[:n])[0, 1] > 0.98
    done = [d for d in seen if d is not None]
    assert done == sorted(done) and done[-1] > 0.8
    assert not list((project.dir / "render").glob("*"))  # the parts are cleaned up
