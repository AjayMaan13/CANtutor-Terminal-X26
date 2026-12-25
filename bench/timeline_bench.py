"""Time compute_plan on long edit lists. Run from backend/: .venv/bin/python ../bench/timeline_bench.py"""
import sys
import time

sys.path.insert(0, ".")
from cut.timeline import compute_plan

for label, seconds, count in (("10 min", 600, 200), ("1 hour", 3600, 1000), ("10 hours", 36000, 10000)):
    words = [{"text": "word" + ("." if i % 12 == 11 else ""), "start": i * 0.4, "end": i * 0.4 + 0.3}
             for i in range(int(seconds / 0.4))]
    edits = []
    for i in range(count):
        a, n = i * seconds / count, str(i)
        edits.append([{"id": n, "type": "cut", "start": a, "end": a + 0.5},
                      {"id": n, "type": "zoom", "at": a + 1, "duration": 1.0, "scale": 1.3},
                      {"id": n, "type": "slowmo", "start": a + 1, "end": a + 1.5, "rate": 0.5},
                      {"id": n, "type": "split", "at": a + 2}][i % 4])
    el = {"duration": float(seconds), "edits": edits, "captionStyle": {"auto": True, "preset": "pop"}, "aspect": "9:16"}
    began = time.perf_counter()
    compute_plan(el, words)
    print(f"{label}, {count} edits: {(time.perf_counter() - began) * 1000:.0f} ms", flush=True)
