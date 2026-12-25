"""Projects on disk: the upload, its derived media, and the edit list with undo history.

Layout: data/<project_id>/{source.<ext>, proxy.mp4, audio.wav (audio.mp3 in older projects), meta.json,
transcript.json, silences.json, editlist.json, history.json, exports/}
"""

from __future__ import annotations

import copy
import json
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from . import config

DEFAULT_CAPTION_STYLE = {"preset": "pop", "color": "#FFFFFF", "highlight": "#FFD400", "auto": False, "punchlines": []}
HISTORY_LIMIT = 200


def _read(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return copy.deepcopy(default)


def _write(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


class Project:
    def __init__(self, pid: str):
        self.id = pid
        self.dir = config.DATA_DIR / pid
        self.lock = threading.RLock()
        self.meta: dict = _read(self.dir / "meta.json", {})
        self.editlist: dict = _read(self.dir / "editlist.json", {})
        hist = _read(self.dir / "history.json", {"stack": [], "pointer": -1, "labels": []})
        self.stack: list[dict] = hist["stack"]
        self.labels: list[str] = hist.get("labels", [""] * len(hist["stack"]))
        self.pointer: int = hist["pointer"]
        self.transcript: dict = _read(self.dir / "transcript.json", {"status": "pending", "words": [], "provider": None})
        self.silences: list = _read(self.dir / "silences.json", [])

    # ------------------------------------------------------------------ creation
    @classmethod
    def create(cls, filename: str, data: bytes | None = None, src_path: Path | None = None,
               fileobj=None) -> "Project":
        pid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        d = config.DATA_DIR / pid
        (d / "exports").mkdir(parents=True)
        ext = Path(filename).suffix.lower() or ".mp4"
        src = d / f"source{ext}"
        if data is not None:
            src.write_bytes(data)
        elif fileobj is not None:  # stream it: clips can be large
            with src.open("wb") as out:
                shutil.copyfileobj(fileobj, out, 1024 * 1024)
        elif src_path is not None:
            shutil.copyfile(src_path, src)
        meta = {"id": pid, "filename": filename, "source": src.name, "created": time.time(),
                "status": "uploaded", "proxy": None, "error": None}
        _write(d / "meta.json", meta)
        return cls(pid)

    # ------------------------------------------------------------------ paths
    @property
    def audio_path(self) -> Path:
        """The extracted audio all timing comes from: audio.wav, or audio.mp3 in older projects."""
        wav = self.dir / "audio.wav"
        return wav if wav.exists() or not (self.dir / "audio.mp3").exists() else self.dir / "audio.mp3"

    @property
    def source_path(self) -> Path:
        return self.dir / self.meta["source"]

    @property
    def media_path(self) -> Path:
        """What the browser plays: the seek-friendly proxy once it exists."""
        if self.meta.get("proxy") and (self.dir / self.meta["proxy"]).exists():
            return self.dir / self.meta["proxy"]
        return self.source_path

    @property
    def words(self) -> list[dict]:
        return self.transcript.get("words", [])

    # ------------------------------------------------------------------ persistence
    def save_meta(self) -> None:
        with self.lock:
            _write(self.dir / "meta.json", self.meta)

    def save_transcript(self) -> None:
        with self.lock:
            _write(self.dir / "transcript.json", self.transcript)

    def save_silences(self) -> None:
        with self.lock:
            _write(self.dir / "silences.json", self.silences)

    def _save_editlist(self) -> None:
        _write(self.dir / "editlist.json", self.editlist)
        _write(self.dir / "history.json", {"stack": self.stack, "pointer": self.pointer, "labels": self.labels})

    def init_editlist(self, duration: float) -> None:
        with self.lock:
            if self.editlist:
                return
            self.editlist = {
                "source": self.meta["source"],
                "duration": duration,
                "aspect": "source",
                "captionStyle": copy.deepcopy(DEFAULT_CAPTION_STYLE),
                "edits": [],
                "markers": [],
            }
            self.stack = [copy.deepcopy(self.editlist)]
            self.labels = ["Original"]
            self.pointer = 0
            self._save_editlist()

    # ------------------------------------------------------------------ edits
    @staticmethod
    def _content(editlist: dict) -> dict:
        """The edit list without generated ids, so re-running the same request isn't a new step."""
        return {**editlist, "edits": [{k: v for k, v in e.items() if k != "id"} for e in editlist.get("edits", [])]}

    def mutate(self, label: str, fn: Callable[[dict], object]):
        """Apply fn to a copy of the edit list; commit it as one undo step (unless nothing changed)."""
        with self.lock:
            draft = copy.deepcopy(self.editlist)
            result = fn(draft)
            if self._content(draft) == self._content(self.editlist):
                return result
            self.stack = self.stack[: self.pointer + 1]
            self.labels = self.labels[: self.pointer + 1]
            self.stack.append(copy.deepcopy(draft))
            self.labels.append(label)
            if len(self.stack) > HISTORY_LIMIT:
                self.stack.pop(0)
                self.labels.pop(0)
            self.pointer = len(self.stack) - 1
            self.editlist = draft
            self._save_editlist()
            return result

    @contextmanager
    def batch(self, label: str):
        """Collapse every mutate() inside the block into a single undo step."""
        with self.lock:
            base = self.stack[self.pointer]
            try:
                yield
            except BaseException:
                self._collapse(base, None)
                raise
            self._collapse(base, label)

    def _collapse(self, base: dict, label: str | None) -> None:
        """Replace the steps after base with the latest one (label), or drop them (None)."""
        start = next((i for i, state in enumerate(self.stack) if state is base), 0)
        if self.pointer <= start:
            return
        final = self.stack[self.pointer]
        self.stack, self.labels = self.stack[: start + 1], self.labels[: start + 1]
        if label is not None:
            self.stack.append(final)
            self.labels.append(label)
        self.pointer = len(self.stack) - 1
        self.editlist = copy.deepcopy(self.stack[self.pointer])
        self._save_editlist()

    def undo(self) -> str | None:
        with self.lock:
            if self.pointer <= 0:
                return None
            label = self.labels[self.pointer]
            self.pointer -= 1
            self.editlist = copy.deepcopy(self.stack[self.pointer])
            self._save_editlist()
            return label

    def redo(self) -> str | None:
        with self.lock:
            if self.pointer >= len(self.stack) - 1:
                return None
            self.pointer += 1
            self.editlist = copy.deepcopy(self.stack[self.pointer])
            self._save_editlist()
            return self.labels[self.pointer]

    def goto(self, index: int) -> str | None:
        """Restore the edit as it was after history step `index` (0 = original). Redo still works."""
        with self.lock:
            if not 0 <= index < len(self.stack) or index == self.pointer:
                return None
            self.pointer = index
            self.editlist = copy.deepcopy(self.stack[index])
            self._save_editlist()
            return self.labels[index]

    def history(self) -> dict:
        return {"labels": list(self.labels), "pointer": self.pointer}

    @property
    def can_undo(self) -> bool:
        return self.pointer > 0

    @property
    def can_redo(self) -> bool:
        return self.pointer < len(self.stack) - 1

    def exports(self) -> list[dict]:
        out = []
        for p in sorted((self.dir / "exports").glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.name.startswith("."):
                continue  # a render still in progress
            info = {"name": p.name, "url": f"/files/{self.id}/exports/{p.name}", "bytes": p.stat().st_size,
                    "path": str(p)}
            side = _read(p.with_suffix(".json"), {})
            if side.get("verified"):
                info["verified"] = side["verified"]
            out.append(info)
        return out


def new_id() -> str:
    return uuid.uuid4().hex[:8]


class Store:
    """Tracks which project is 'current' — the one voice commands act on."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cache: dict[str, Project] = {}
        self._current_file = config.DATA_DIR / "current.json"

    def get(self, pid: str) -> Project | None:
        with self._lock:
            if pid in self._cache:
                return self._cache[pid]
            if not (config.DATA_DIR / pid / "meta.json").exists():
                return None
            proj = Project(pid)
            self._cache[pid] = proj
            return proj

    def add(self, proj: Project) -> None:
        with self._lock:
            self._cache[proj.id] = proj
        self.set_current(proj.id)

    def set_current(self, pid: str) -> None:
        _write(self._current_file, {"id": pid})

    def current(self) -> Project | None:
        pid = _read(self._current_file, {}).get("id")
        return self.get(pid) if pid else None


store = Store()
