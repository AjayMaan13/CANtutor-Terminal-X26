"""Time one export encoded in one pass, then in 4 parts across 4 workers.

Usage, from the repo root: backend/.venv/bin/python bench/chunk_bench.py [seconds]
On one computer the workers share its cores, so this shows the cost or gain of splitting there, not
what separate machines would do.
"""
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

backend = Path("backend").resolve()
seconds = int(sys.argv[1]) if len(sys.argv) > 1 else 120
with tempfile.TemporaryDirectory() as tmp:
    os.environ["CUT_DATA_DIR"] = f"{tmp}/data"
    sys.path.insert(0, str(backend))
    from cut import config, jobs, progress
    from cut.project import Project

    clip = Path(tmp) / "clip.mp4"
    subprocess.run([config.FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate=30:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=duration={seconds}", "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)], check=True)
    project = Project.create("clip.mp4", src_path=clip)
    project.meta.update(duration=float(seconds), width=1920, height=1080, has_audio=True, status="ready")
    project.save_meta()
    project.init_editlist(float(seconds))

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config.REDIS_URL = f"redis://127.0.0.1:{port}/0"
    server = subprocess.Popen(["redis-server", "--port", str(port), "--save", ""], cwd=tmp, stdout=subprocess.DEVNULL)
    time.sleep(0.5)
    workers = [subprocess.Popen([sys.executable, "-m", "rq.cli", "worker", "--url", config.REDIS_URL, "--worker-class",
                                 "rq.SimpleWorker", jobs.QUEUE], cwd=backend,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(4)]
    try:
        time.sleep(2)
        for parts in (1, 4, 1, 4):  # twice each, to show how much a run varies
            config.EXPORT_CHUNKS = parts
            with progress.Tracker(project.id, "export", "Exporting") as tracker:
                began = time.perf_counter()
                jobs.export(project, "original", tracker)
            print(f"{seconds} s 1080p, {parts} part{'s' if parts > 1 else ''}, 4 workers: {time.perf_counter() - began:.1f} s")
    finally:
        for w in workers:
            w.terminate()
            w.wait(10)
        server.terminate()
        server.wait(10)
