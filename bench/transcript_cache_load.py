"""Load-test the transcript cache with k6: upload-to-transcript latency and hit rate, cache off and on.

    backend/.venv/bin/python bench/transcript_cache_load.py [uploads]

Needs k6, redis-server, ffmpeg and the local speech model. Speech is made with macOS `say`.
The hit rate follows from the workload (3 distinct clips, uploaded over and over), so read the
latencies, not the rate, as the result.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINES = [
    "Hello everyone, today we are going to look at how this editor works. First we upload a video. "
    "Then we ask it to remove the pauses and add captions.",
    "The main reason people stop watching is a slow start. So cut the first few seconds, show the result, "
    "and only then explain how you made it.",
    "My name is Sam and I record short lessons about cooking. This one is about rice. Rinse it well, "
    "use less water than you think, and leave the lid on.",
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_clips(folder: Path) -> None:
    for n, line in enumerate(LINES, 1):
        speech = folder / f"clip{n}.aiff"
        subprocess.run(["say", "-o", str(speech), line], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30",
                        "-i", str(speech), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-shortest", str(folder / f"clip{n}.mp4")], check=True)


def run(label: str, work: Path, redis_url: str, uploads: int) -> dict:
    port = free_port()
    env = {**os.environ, "CUT_DATA_DIR": str(work / f"data-{label}"), "CUT_LLM": "local",
           "CUT_TRANSCRIBER": "local", "REDIS_URL": redis_url, "CUT_MIN_FREE_MB": "0",
           "CUT_RATE_LIMIT_PER_MIN": "1000000", "CUT_RATE_LIMIT_HEAVY_PER_MIN": "1000000",
           "CUT_MAX_PENDING_JOBS": "1000"}
    log = work / f"{label}.log"
    with log.open("w") as out:
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(port),
                                   "--log-level", "info"], cwd=ROOT / "backend", env=env, stdout=out, stderr=out)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        summary = work / f"{label}.json"
        subprocess.run(["k6", "run", "--quiet", str(ROOT / "bench" / "transcript_cache.k6.js")], check=True,
                       env={**os.environ, "BASE": f"http://127.0.0.1:{port}", "CLIPS": str(work),
                            "UPLOADS": str(uploads), "OUT": str(summary)})
        hits = log.read_text().count("came from the cache")
        return {"ms": {k: round(v) for k, v in json.loads(summary.read_text()).items()},
                "cache_hits": hits, "hit_rate": round(hits / uploads, 2)}
    finally:
        server.terminate()
        server.wait(30)


def main() -> None:
    uploads = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        make_clips(work)
        port = free_port()
        redis = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
                                 cwd=work, stdout=subprocess.DEVNULL)
        try:
            time.sleep(0.5)
            report = {"uploads": uploads, "distinct_clips": len(LINES),
                      "cache_off": run("off", work, "", uploads),
                      "cache_on": run("on", work, f"redis://127.0.0.1:{port}/0", uploads)}
        finally:
            redis.terminate()
            redis.wait(10)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
