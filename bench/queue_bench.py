"""Time 4 exports through the queue with 1 worker and with 2.

Usage, from the repo root: backend/.venv/bin/python bench/queue_bench.py
"""
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

backend = Path("backend").resolve()
with tempfile.TemporaryDirectory() as tmp:
    os.environ["CUT_DATA_DIR"] = f"{tmp}/data"
    sys.path.insert(0, str(backend))
    from redis import Redis
    from rq import Queue

    from cut import config, jobs
    from cut.project import Project

    clip = Path(tmp) / "clip.mp4"
    subprocess.run([config.FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=30",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(clip)], check=True)
    project = Project.create("clip.mp4", src_path=clip)
    project.meta.update(duration=30.0, width=1920, height=1080, has_audio=False, status="ready")
    project.save_meta()
    project.init_editlist(30.0)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"redis://127.0.0.1:{port}/0"
    server = subprocess.Popen(["redis-server", "--port", str(port), "--save", ""], cwd=tmp, stdout=subprocess.DEVNULL)
    time.sleep(0.5)
    queue = Queue(jobs.QUEUE, connection=Redis.from_url(url))
    try:
        for count in (1, 2):
            workers = [subprocess.Popen([sys.executable, "-m", "rq.cli", "worker", "--url", url, "--worker-class",
                                         "rq.SimpleWorker", jobs.QUEUE], cwd=backend,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(count)]
            time.sleep(2)  # let the workers register before the clock starts
            began = time.perf_counter()
            batch = [queue.enqueue(jobs.export_job, project.id, p, job_timeout=900)
                     for p in ("original", "tiktok", "youtube", "original")]
            while any(j.get_status(refresh=True) not in ("finished", "failed") for j in batch):
                time.sleep(0.05)
            took = time.perf_counter() - began
            assert all("info" in j.return_value() for j in batch), [j.return_value() for j in batch]
            print(f"4 exports of 30 s 1080p, {count} worker{'s' if count > 1 else ''}: {took:.1f} s")
            for w in workers:
                w.terminate()
                w.wait(10)
    finally:
        server.terminate()
        server.wait(10)
