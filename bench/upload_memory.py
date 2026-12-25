"""Peak server memory while uploading a large file.

Usage, from the repo root: backend/.venv/bin/python bench/upload_memory.py [backend_dir] [size_mb]
"""
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx

backend = Path(sys.argv[1] if len(sys.argv) > 1 else "backend").resolve()
size_mb = int(sys.argv[2]) if len(sys.argv) > 2 else 300
python = Path("backend/.venv/bin/python").absolute()
port = 8765

with tempfile.TemporaryDirectory() as tmp:
    clip = Path(tmp) / "big.mp4"
    with clip.open("wb") as out:
        for _ in range(size_mb):
            out.write(os.urandom(1024 * 1024))
    env = {**os.environ, "CUT_DATA_DIR": f"{tmp}/data", "CUT_MIN_FREE_MB": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    server = subprocess.Popen([python, "-m", "uvicorn", "main:app", "--port", str(port)], cwd=backend, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    peak = [0.0]

    def watch():
        while server.poll() is None:
            rss = subprocess.run(["ps", "-o", "rss=", "-p", str(server.pid)], capture_output=True, text=True).stdout
            peak[0] = max(peak[0], int(rss or 0) / 1024)
            time.sleep(0.02)

    try:
        for _ in range(100):
            try:
                httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=1).raise_for_status()
                break
            except httpx.HTTPError:
                time.sleep(0.2)
        threading.Thread(target=watch, daemon=True).start()
        time.sleep(0.2)
        with clip.open("rb") as body:
            status = httpx.post(f"http://127.0.0.1:{port}/api/upload", files={"file": ("big.mp4", body)},
                                timeout=300).status_code
        time.sleep(0.5)
        print(f"{size_mb} MB upload: HTTP {status}, peak server memory {peak[0]:.0f} MB")
    finally:
        server.terminate()
        server.wait(10)
