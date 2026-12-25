"""Where videos come from: folders on this Mac (including synced cloud drives), earlier
projects, and direct links.

Voice can only open what a scan of the library folders found, never an arbitrary path.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import socket
import tempfile
import time
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlsplit, urlunsplit

import httpx

from . import config, media
from .project import Project, store

SKIP_DIRS = {"node_modules", "Library", "__pycache__"}
MAX_DEPTH = 3
MAX_FILES = 4000
CONTENT_TYPES = {"video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm",
                 "video/x-matroska": ".mkv", "video/x-m4v": ".m4v"}

# Set by the API layer: transcribe, build the preview and tell the editor.
start_processing: Callable[[Project], None] = lambda project: None
# Set by the API layer: bring an earlier project's transcript up to date when it's reopened.
on_reopen: Callable[[Project], object] = lambda project: None


class LibraryError(ValueError):
    """An actionable failure; the message is what the user hears."""


# --------------------------------------------------------------------------- local + synced cloud folders

def roots() -> list[tuple[str, Path]]:
    """(label, folder) pairs. CUT_LIBRARY_DIRS replaces the defaults."""
    custom = os.environ.get("CUT_LIBRARY_DIRS", "").strip()
    if custom:
        found = [(Path(p).name or p, Path(p).expanduser()) for p in custom.split(os.pathsep) if p.strip()]
    else:
        home = Path.home()
        onedrive = home / "OneDrive"  # Windows often moves Desktop/Pictures/Videos here
        found = [("Movies", home / "Movies"), ("Videos", home / "Videos"), ("Downloads", home / "Downloads"),
                 ("Desktop", home / "Desktop"), ("Pictures", home / "Pictures"),  # Windows Camera → Camera Roll
                 ("Desktop", onedrive / "Desktop"), ("Videos", onedrive / "Videos"),
                 ("Pictures", onedrive / "Pictures"), ("Samples", config.BACKEND_DIR.parent / "samples"),
                 ("iCloud", home / "Library" / "Mobile Documents" / "com~apple~CloudDocs")]
        cloud = home / "Library" / "CloudStorage"  # Google Drive, Dropbox, OneDrive
        if cloud.is_dir():
            found += [(p.name.split("-")[0], p) for p in sorted(cloud.iterdir()) if p.is_dir()]
    return [(label, path) for label, path in found if path.is_dir()]


def in_library(path: Path) -> bool:
    """Is this file inside one of the library folders? Symlinks and `..` are resolved first.

    CUT_IMPORT_ANYWHERE=1 turns the check off (development only).
    """
    if os.environ.get("CUT_IMPORT_ANYWHERE") == "1":
        return True
    try:
        resolved = path.resolve()
        return any(resolved.is_relative_to(root.resolve()) for _, root in roots())
    except (OSError, ValueError):
        return False


def scan() -> list[dict]:
    """Every video in the library folders, newest first."""
    out: list[dict] = []
    seen: set[Path] = set()
    visited = 0
    for label, root in roots():
        base_depth = len(root.parts)
        for folder, dirs, files in os.walk(root, onerror=lambda _e: None):
            here = Path(folder)
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS
                       and (here / d).resolve() != config.DATA_DIR]
            if len(here.parts) - base_depth >= MAX_DEPTH:
                dirs[:] = []
            for name in files:
                visited += 1
                if name.startswith(".") or Path(name).suffix.lower() not in config.VIDEO_EXTENSIONS:
                    continue
                path = (here / name).resolve()
                if path in seen:
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                seen.add(path)
                out.append({"name": name, "path": str(path), "where": label, "bytes": stat.st_size,
                            "modified": stat.st_mtime})
            if visited >= MAX_FILES:
                break
    return sorted(out, key=lambda v: v["modified"], reverse=True)


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def search(query: str | None, videos: list[dict]) -> list[dict]:
    """Videos whose name or folder matches the words in query, best first."""
    ignore = {"the", "a", "my", "video", "clip", "file", "one", "from", "in", "on", "open",
              "latest", "newest", "recent", "last", "most", "recording", "recordings", "footage", "take"}
    wanted = [t for t in _tokens(query or "") if t not in ignore]
    if not wanted:
        return videos
    scored = []
    for v in videos:
        hay = " ".join(_tokens(f"{v['name']} {v['where']}"))
        hits = sum(1 for t in wanted if t in hay)
        if hits:
            scored.append((hits, v["modified"], v))
    best = max((s[0] for s in scored), default=0)
    return [v for hits, _, v in sorted(scored, key=lambda s: (s[0], s[1]), reverse=True) if hits == best]


# Folders where your own recordings land. Downloads mostly holds other people's files
# (meeting recordings, saved clips), so "my latest recording" looks there only if
# nothing else exists. Anything in Downloads still opens by name or from the list.
NOT_RECORDINGS = {"Downloads"}


def uploads() -> list[dict]:
    """Clips added through the studio (dropped or picked), which live only in Cut!'s data folder."""
    out = []
    for meta_path in config.DATA_DIR.glob("*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("origin") or meta.get("status") == "error" or not meta.get("id"):
            continue  # came from a library folder (scan() lists it) or never loaded
        source = meta_path.parent / str(meta.get("source", ""))
        if not meta.get("source") or not source.is_file():
            continue
        out.append({"name": meta.get("filename", "video"), "project": meta["id"], "where": "Cut!",
                    "bytes": source.stat().st_size, "modified": float(meta.get("created") or source.stat().st_mtime)})
    return out


def latest() -> dict | None:
    """The recording "open my latest recording" means: newest of your own recordings and uploads."""
    videos = scan()
    own = [v for v in videos if v["where"] not in NOT_RECORDINGS] + uploads()
    pool = own or videos
    return max(pool, key=lambda v: v["modified"], default=None)


def _downloads_folder() -> Path | None:
    """Windows lets people move Downloads (to D:, OneDrive...). The shell knows where it is."""
    if os.name != "nt":
        return None
    try:
        import winreg  # noqa: PLC0415  (Windows only)
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                             r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders")
        value, _ = winreg.QueryValueEx(key, "{374DE290-123F-4565-9164-39C4925E467B}")
        return Path(os.path.expandvars(value))
    except OSError:
        return None


def folder_paths(label: str) -> list[Path]:
    """The real folders behind a name someone says ("Downloads", "Desktop"), whatever CUT_LIBRARY_DIRS says:
    naming a folder out loud is an explicit choice. Only these well-known folders, never an arbitrary path."""
    home = Path.home()
    names = {"Pictures": ["Pictures"], "Videos": ["Videos"], "Movies": ["Movies"], "Desktop": ["Desktop"],
             "Documents": ["Documents"], "Downloads": ["Downloads"], "OneDrive": []}.get(label)
    if names is None:
        return []
    found = [_downloads_folder()] if label == "Downloads" else []
    found += [home / n for n in names]
    onedrive = Path(os.environ.get("OneDrive", home / "OneDrive"))
    found += [onedrive] if label == "OneDrive" else [onedrive / n for n in names if label != "Downloads"]
    out: list[Path] = []
    for p in found:
        if p is not None and p.is_dir() and p.resolve() not in [q.resolve() for q in out]:
            out.append(p)
    return out


def arrived(stat: os.stat_result) -> float:
    """When a file got here: a download or a copy keeps the original "modified" time on Windows,
    but its creation time is when it arrived. Whichever is later."""
    born = getattr(stat, "st_birthtime", None)
    if born is None:
        born = stat.st_ctime if os.name == "nt" else 0.0
    return max(stat.st_mtime, born or 0.0)


def newest_in(label: str) -> dict | None:
    """The newest video in one named folder (and one level of subfolders), by when it arrived.
    Half-downloaded files (.crdownload, .part, empty placeholders) are skipped."""
    best: dict | None = None
    for root in folder_paths(label):
        for folder in [root] + [d for d in sorted(root.iterdir()) if d.is_dir() and not d.name.startswith(".")
                                and d.name not in SKIP_DIRS and d.resolve() != config.DATA_DIR]:
            try:
                entries = list(os.scandir(folder))
            except OSError:
                continue
            for e in entries:
                if e.name.startswith(".") or Path(e.name).suffix.lower() not in config.VIDEO_EXTENSIONS:
                    continue
                try:
                    if not e.is_file():
                        continue
                    stat = e.stat()
                except OSError:
                    continue
                if stat.st_size == 0 or Path(e.path + ".part").exists():
                    continue  # still downloading
                when = arrived(stat)
                if best is None or when > best["modified"]:
                    best = {"name": e.name, "path": str(Path(e.path).resolve()), "where": label,
                            "bytes": stat.st_size, "modified": when}
    return best


def latest_imported() -> dict | None:
    """The newest clip Cut! has: dropped in, picked, or opened from a folder earlier."""
    out = []
    for meta_path in config.DATA_DIR.glob("*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        source = meta_path.parent / str(meta.get("source", ""))
        if meta.get("status") == "error" or not meta.get("id") or not meta.get("source") or not source.is_file():
            continue
        out.append({"name": meta.get("filename", "video"), "project": meta["id"], "where": "Cut!",
                    "bytes": source.stat().st_size, "modified": float(meta.get("created") or source.stat().st_mtime)})
    return max(out, key=lambda v: v["modified"], default=None)


# --------------------------------------------------------------------------- opening

def _existing(origin: str, size: int) -> Project | None:
    """An earlier project made from the same file, so reopening keeps its edits."""
    for meta_path in sorted(config.DATA_DIR.glob("*/meta.json"), reverse=True):
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("origin") == origin and meta.get("origin_bytes") == size and meta.get("status") != "error":
            project = store.get(meta["id"])
            if project and project.source_path.exists():
                return project
    return None


def _new_project(name: str, source: Path, origin: str, size: int) -> Project:
    project = Project.create(name, src_path=source)
    project.meta.update(origin=origin, origin_bytes=size)
    project.save_meta()
    store.add(project)
    start_processing(project)
    return project


def open_upload(pid: str) -> tuple[Project, bool]:
    project = store.get(pid)
    if not project or not project.source_path.exists():
        raise LibraryError("That clip isn't there any more.")
    store.set_current(project.id)
    on_reopen(project)
    return project, True


def open_choice(video: dict) -> tuple[Project, bool]:
    return open_upload(video["project"]) if video.get("project") else open_file(video["path"])


def open_file(path: str) -> tuple[Project, bool]:
    """Make a local video the current project. Returns (project, reopened)."""
    source = Path(path)
    if source.suffix.lower() not in config.VIDEO_EXTENSIONS or not source.is_file():
        raise LibraryError(f"{source.name} isn't there any more.")
    size = source.stat().st_size
    project = _existing(str(source), size)
    if project:
        store.set_current(project.id)
        on_reopen(project)
        return project, True
    try:
        media.probe(source)
    except Exception as exc:
        raise LibraryError(f"Couldn't read {source.name} as a video.") from exc
    return _new_project(source.name, source, str(source), size), False


# --------------------------------------------------------------------------- cloud links

def direct_url(url: str) -> str:
    """Turn common share links into direct downloads."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host.endswith("dropbox.com"):
        query = dict(parse_qsl(parts.query))
        query["dl"] = "1"
        return urlunsplit(parts._replace(query=urlencode(query)))
    if host == "drive.google.com":
        match = re.search(r"/file/d/([\w-]+)", parts.path)
        file_id = match.group(1) if match else dict(parse_qsl(parts.query)).get("id")
        if file_id:
            return "https://drive.google.com/uc?" + urlencode({"export": "download", "id": file_id})
    return url


def check_url(url: str) -> None:
    """Only http(s) to public addresses, so a link can't be used to reach this machine or its network."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise LibraryError("Give me a full http or https link to a video.")
    if os.environ.get("CUT_ALLOW_PRIVATE_URLS") == "1":
        return
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except (socket.gaierror, ValueError) as exc:
        raise LibraryError(f"I couldn't find the server {parts.hostname}.") from exc
    if any(not ipaddress.ip_address(info[4][0].split("%")[0]).is_global for info in infos):
        raise LibraryError("That link points at this computer or a private network, so I won't fetch it.")


def _filename(url: str, headers: httpx.Headers) -> str:
    match = re.search(r"""filename\*?=(?:UTF-8'')?"?([^";]+)""", headers.get("content-disposition", ""), re.I)
    name = Path(unquote(match.group(1) if match else urlsplit(url).path)).name or "download"
    content_type = headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type == "text/html":
        raise LibraryError("That link opens a web page, not a video file. Use a direct download link.")
    if Path(name).suffix.lower() not in config.VIDEO_EXTENSIONS:
        ext = CONTENT_TYPES.get(content_type)
        if not ext:
            raise LibraryError("That link doesn't look like a video file.")
        name = f"{Path(name).stem or 'download'}{ext}"
    return name[-80:]


def open_url(url: str) -> tuple[Project, bool]:
    """Download a direct video link and make it the current project."""
    origin = url.strip()
    limit = int(os.environ.get("CUT_MAX_DOWNLOAD_MB", "1000")) * 1_000_000
    deadline = time.monotonic() + 12 * 60
    current = direct_url(origin)
    with tempfile.TemporaryDirectory() as tmp, httpx.Client(timeout=30, follow_redirects=False) as client:
        for _hop in range(6):
            check_url(current)  # every redirect is checked too
            try:
                with client.stream("GET", current) as response:
                    if response.is_redirect:
                        current = urljoin(current, response.headers.get("location", ""))
                        continue
                    if response.status_code != 200:
                        raise LibraryError(f"The link answered {response.status_code}. Is it shared publicly?")
                    name = _filename(current, response.headers)
                    target = Path(tmp) / f"download{Path(name).suffix.lower()}"
                    size = 0
                    with target.open("wb") as handle:
                        for chunk in response.iter_bytes():
                            size += len(chunk)
                            if size > limit:
                                raise LibraryError(f"That video is over {limit // 1_000_000} MB.")
                            if time.monotonic() > deadline:
                                raise LibraryError("The download took too long.")
                            handle.write(chunk)
            except httpx.HTTPError as exc:
                raise LibraryError(f"The download failed: {exc}") from exc
            existing = _existing(origin, size)
            if existing:
                store.set_current(existing.id)
                return existing, True
            try:
                media.probe(target)
            except Exception as exc:
                raise LibraryError("The download isn't a readable video.") from exc
            return _new_project(name, target, origin, size), False
    raise LibraryError("That link redirects too many times.")


def free_space_mb() -> int:
    return shutil.disk_usage(config.DATA_DIR).free // 1_000_000
