"""Time a batch of exports with at most 1 worker and at most 4, and record how the workers scale.

Needs the cluster from deploy/README.md as the current kubectl context:
    python3 bench/k8s_scaling.py [jobs]
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

SETUP = """
import subprocess, tempfile
from pathlib import Path
from cut import config
from cut.project import Project
clip = Path(tempfile.mkdtemp()) / "clip.mp4"
subprocess.run([config.FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=30",
                "-f", "lavfi", "-i", "sine=duration=30", "-c:v", "libx264", "-preset", "ultrafast",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)], check=True)
p = Project.create("clip.mp4", src_path=clip)
p.meta.update(duration=30.0, width=1280, height=720, has_audio=True, status="ready")
p.save_meta()
p.init_editlist(30.0)
print(p.id)
"""

BATCH = """
import sys, time
from redis import Redis
from rq import Queue
from cut import config, jobs
queue = Queue(jobs.QUEUE, connection=Redis.from_url(config.REDIS_URL))
began = time.time()
batch = [queue.enqueue(jobs.export_job, sys.argv[1], "tiktok", job_timeout=900, result_ttl=3600) for _ in range(int(sys.argv[2]))]
while any(j.get_status(refresh=True) not in ("finished", "failed") for j in batch):
    time.sleep(0.2)
assert all("info" in (j.return_value() or {}) for j in batch), [j.return_value() for j in batch]
print(round(time.time() - began, 1))
"""


def kubectl(*args: str) -> str:
    return subprocess.run(["kubectl", "-n", "cut", *args], check=True, capture_output=True, text=True).stdout


def workers() -> int:
    return int(kubectl("get", "deploy", "worker", "-o", "jsonpath={.status.replicas}") or 0)


def wait_for_no_workers() -> None:
    while workers():
        time.sleep(2)


def main() -> None:
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    project = kubectl("exec", "deploy/api", "--", "python", "-c", SETUP).strip()
    report = {"jobs": jobs, "video": "30 s 720p, exported as 9:16", "cpu_limit_per_worker": 1}
    try:
        for most in (1, 4):
            kubectl("patch", "scaledobject", "worker", "--type=merge", "-p",
                    json.dumps({"spec": {"maxReplicaCount": most}}))
            wait_for_no_workers()
            run = subprocess.Popen(["kubectl", "-n", "cut", "exec", "deploy/api", "--", "python", "-c", BATCH,
                                    project, str(jobs)], stdout=subprocess.PIPE, text=True)
            seen, began = [(0.0, 0)], time.time()
            while run.poll() is None:
                count = workers()
                if count != seen[-1][1]:
                    seen.append((round(time.time() - began), count))
                time.sleep(1)
            if run.returncode:
                raise SystemExit("the batch failed")
            report[f"max_{most}_workers"] = {
                "seconds": float(run.stdout.read().strip()),
                "peak_workers": max(count for _, count in seen),
                "replicas_over_time": seen,
            }
    finally:
        kubectl("patch", "scaledobject", "worker", "--type=merge", "-p", json.dumps({"spec": {"maxReplicaCount": 4}}))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
