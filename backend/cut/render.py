"""Final export with ffmpeg.

The whole edit is one filter graph: every plan piece is trimmed from the
source, cropped (aspect + punch-in zoom), retimed (slow-mo / speed), and
concatenated. Captions are composited as transparent PNGs fed through the
concat demuxer, so no libass/freetype build of ffmpeg is required.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
import uuid
from typing import Callable
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import config
from .media import MediaError, verify_export
from .timeline import compute_plan

PLATFORMS = {
    "original": {"aspect": None, "label": "Original"},  # keeps the frame shape the edit has
    "tiktok": {"aspect": "9:16", "label": "TikTok"},
    "reels": {"aspect": "9:16", "label": "Reels"},
    "shorts": {"aspect": "9:16", "label": "Shorts"},
    "youtube": {"aspect": None, "label": "YouTube"},
}
ASPECT_SIZES = {"9:16": (1080, 1920), "1:1": (1080, 1080), "16:9": (1920, 1080)}

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Black.ttf",
    "C:/Windows/Fonts/ariblk.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def output_size(aspect: str, src_w: int, src_h: int) -> tuple[int, int]:
    if aspect in ASPECT_SIZES:
        return ASPECT_SIZES[aspect]
    scale = min(1.0, 1920 / max(src_w, src_h))
    return _even(src_w * scale), _even(src_h * scale)


def crop_box(src_w: int, src_h: int, out_w: int, out_h: int, zoom: float) -> tuple[int, int, int, int]:
    ar = out_w / out_h
    if src_w / src_h > ar:
        ch, cw = src_h, src_h * ar
    else:
        cw, ch = src_w, src_w / ar
    cw, ch = cw / zoom, ch / zoom
    cw, ch = min(_even(cw), src_w - src_w % 2), min(_even(ch), src_h - src_h % 2)
    x, y = _even((src_w - cw) / 2), _even((src_h - ch) / 2)
    x, y = min(x, src_w - cw), min(y, src_h - ch)
    return cw, ch, max(0, x), max(0, y)


def atempo_chain(rate: float) -> str:
    parts = []
    r = rate
    while r < 0.5:
        parts.append("atempo=0.5")
        r /= 0.5
    while r > 2.0:
        parts.append("atempo=2.0")
        r /= 2.0
    if abs(r - 1.0) > 1e-3:
        parts.append(f"atempo={r:.4f}")
    return ",".join(parts) if parts else "anull"


# --------------------------------------------------------------------------- captions

def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _hex(c: str) -> tuple[int, int, int, int]:
    c = (c or "#FFFFFF").lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    try:
        return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), 255
    except ValueError:
        return 255, 255, 255, 255


def _draw_event(draw: ImageDraw.ImageDraw, ev: dict, w: int, h: int) -> None:
    base = h * (0.05 if h > w else 0.075) * float(ev.get("size", 1.0))
    y_center = h * (0.42 if ev["kind"] == "manual" else 0.74)
    words = [p for p in ev["parts"] if p["text"]]
    if not words:
        return
    size = int(base)
    while size > 12:
        font = _font(size)
        space = draw.textlength(" ", font=font)
        widths = [draw.textlength(p["text"].upper(), font=font) for p in words]
        total = sum(widths) + space * (len(words) - 1)
        if total <= w * 0.9:
            break
        size = int(size * 0.9)
    stroke = max(2, size // 11)
    x = (w - total) / 2
    for p, pw in zip(words, widths):
        fill = _hex(ev["highlight"] if p["hl"] else ev["color"])
        draw.text((x, y_center), p["text"].upper(), font=font, fill=fill, anchor="lm",
                  stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
        x += pw + space


def build_caption_track(events: list[dict], out_duration: float, w: int, h: int, workdir: Path) -> Path | None:
    if not events or out_duration <= 0:
        return None
    workdir.mkdir(parents=True, exist_ok=True)
    cuts = sorted({0.0, out_duration, *[e["out_start"] for e in events], *[e["out_end"] for e in events]})
    cuts = [c for c in cuts if 0 <= c <= out_duration]
    blank = workdir / "blank.png"
    Image.new("RGBA", (w, h), (0, 0, 0, 0)).save(blank)
    cache: dict[tuple, Path] = {}
    lines = ["ffconcat version 1.0"]
    last_file = blank
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 1e-3:
            continue
        mid = (a + b) / 2
        active = [e for e in events if e["out_start"] <= mid < e["out_end"]]
        key = tuple((e["id"], tuple((p["text"], p["hl"]) for p in e["parts"]), e["color"], e["highlight"],
                     e.get("size")) for e in active)
        if not active:
            img_path = blank
        elif key in cache:
            img_path = cache[key]
        else:
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)
            for ev in active:
                _draw_event(draw, ev, w, h)
            img_path = workdir / f"cap{len(cache):04d}.png"
            img.save(img_path)
            cache[key] = img_path
        lines += [f"file '{img_path.name}'", f"duration {b - a:.4f}"]
        last_file = img_path
    lines.append(f"file '{last_file.name}'")
    listing = workdir / "captions.ffconcat"
    listing.write_text("\n".join(lines) + "\n")
    return listing


# --------------------------------------------------------------------------- export

TRANSITIONS = ("smooth", "cut")  # see timeline._alternate_framing


def export_name(source: str, platform: str, stamp: str) -> str:
    """"CutFootageRaw-edit-20261130-120103.mp4", "CutFootageRaw-tiktok-…": what it is, then when."""
    stem = re.sub(r"[^A-Za-z0-9 _.()-]+", "", Path(source).stem).strip(" .-")[:48] or "video"
    return f"{stem}-{'edit' if platform == 'original' else platform}-{stamp}.mp4"


def seams(plan: dict) -> list[int]:
    """Indexes i where piece i ends and piece i+1 starts somewhere else in the source (a cut)."""
    p = plan["pieces"]
    return [i for i in range(len(p) - 1) if abs(p[i]["src_end"] - p[i + 1]["src_start"]) > 0.02]


def _run_ffmpeg(args: list[str], work: Path, on_progress: Callable[[float], object]) -> None:
    """Run ffmpeg, reporting seconds of output written as it goes (its -progress feed).
    Stops ffmpeg if the user cancels (on_progress raises progress.Cancelled)."""
    work.mkdir(parents=True, exist_ok=True)
    errlog = work / "ffmpeg.log"
    with open(errlog, "w") as err:
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=err, text=True)
        try:
            for line in proc.stdout:  # "out_time_us=1234567" lines, several per second
                key, _, value = line.strip().partition("=")
                if key in ("out_time_us", "out_time_ms") and value.isdigit():
                    on_progress(int(value) / 1e6)
            proc.wait(timeout=1800)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    if proc.returncode != 0:
        tail = " | ".join(errlog.read_text(errors="replace").strip().splitlines()[-5:])
        raise MediaError(f"Export failed: {tail}")


def _video_args() -> list[str]:
    if config.VIDEO_ENCODER == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "21", "-b:v", "0", "-r", "30"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", "30"]


def _encode_args(source: Path, pieces: list[dict], caption_list: Path | None, has_audio: bool,
                 size: tuple[int, int, int, int], seek: float = 0.0) -> list[str]:
    """ffmpeg inputs, filter graph and maps that turn `pieces` of the source into video (and audio).
    `seek` skips to that source time first, so a later piece of a split export needn't decode what's before it."""
    src_w, src_h, out_w, out_h = size
    n = len(pieces)
    graph = [f"[0:v]split={n}" + "".join(f"[vs{i}]" for i in range(n)) if n > 1 else "[0:v]null[vs0]"]
    if has_audio:
        graph.append(f"[0:a]asplit={n}" + "".join(f"[as{i}]" for i in range(n)) if n > 1 else "[0:a]anull[as0]")
    for i, p in enumerate(pieces):
        cw, ch, cx, cy = crop_box(src_w, src_h, out_w, out_h, p["zoom"])
        a, b = p["src_start"] - seek, p["src_end"] - seek
        graph.append(
            f"[vs{i}]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS,"
            f"crop={cw}:{ch}:{cx}:{cy},scale={out_w}:{out_h},setsar=1,"
            f"setpts=PTS/{p['rate']:.4f},fps=30,format=yuv420p[v{i}]"
        )
        if has_audio:
            # 8 ms fades at every join so cuts don't click. A join made only by splitting the export
            # into parts isn't a cut, so it isn't faded.
            length = (p["src_end"] - p["src_start"]) / p["rate"]
            fades = ""
            if length > 0.05 and p.get("fade_in", True):
                fades += ",afade=t=in:st=0:d=0.008"
            if length > 0.05 and p.get("fade_out", True):
                fades += f",afade=t=out:st={max(0.0, length - 0.008):.3f}:d=0.008"
            graph.append(
                f"[as{i}]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS,"
                f"{atempo_chain(p['rate'])}{fades},aresample=48000[a{i}]"
            )
    streams = "".join(f"[v{i}]" + (f"[a{i}]" if has_audio else "") for i in range(n))
    graph.append(streams + f"concat=n={n}:v=1:a={1 if has_audio else 0}[cv]" + ("[ca]" if has_audio else ""))
    if caption_list:
        graph.append("[1:v]format=rgba[cap]")
        graph.append("[cv][cap]overlay=0:0:eof_action=pass:format=auto,format=yuv420p[outv]")
    else:
        graph.append("[cv]null[outv]")

    args = [config.FFMPEG, "-y", "-v", "error"] + (["-ss", f"{seek:.3f}"] if seek else []) + ["-i", str(source)]
    if caption_list:
        args += ["-f", "concat", "-safe", "0", "-i", str(caption_list)]
    args += ["-filter_complex", ";".join(graph), "-map", "[outv]"]
    if has_audio:
        args += ["-map", "[ca]"]
    return args


PROGRESS_ARGS = ["-progress", "pipe:1", "-stats_period", "0.1", "-nostats"]


def _length(piece: dict) -> float:
    return (piece["src_end"] - piece["src_start"]) / piece["rate"]


def split_pieces(pieces: list[dict], parts: int) -> list[tuple[float, list[dict]]]:
    """Share the plan's pieces into up to `parts` runs of similar output length, as (output start, pieces).
    A long piece is split on a whole frame, so an export with few cuts still divides."""
    target = max(2.0, sum(map(_length, pieces)) / max(1, parts))  # no slivers
    out: list[tuple[float, list[dict]]] = []
    current: list[dict] = []
    offset = filled = 0.0

    def close():
        nonlocal current, offset, filled
        if current:
            out.append((round(offset, 6), current))
            offset, filled, current = offset + filled, 0.0, []

    for piece in pieces:
        rest = dict(piece)
        while len(out) < parts - 1 and filled + _length(rest) > target + 1.0:  # worth splitting
            frames = round((target - filled) * 30)
            if frames < 30:  # less than a second of room: start the next part with this piece
                close()
                continue
            at = rest["src_start"] + frames / 30 * rest["rate"]
            head = {**rest, "src_end": at, "fade_out": False}
            current.append(head)
            filled += _length(head)
            rest = {**rest, "src_start": at, "fade_in": False}
            close()
        current.append(rest)
        filled += _length(rest)
        if filled >= target - 1e-6 and len(out) < parts - 1:
            close()
    close()
    return out


def render_chunk(spec: dict, tracker=None) -> None:
    """Encode one part of an export. `spec` is plain data, so a worker on another machine can run it
    (it needs the same project folder). Audio stays uncompressed, so parts join without gaps."""
    work = Path(spec["work"])
    work.mkdir(parents=True, exist_ok=True)
    pieces, size = spec["pieces"], spec["size"]
    length = sum(map(_length, pieces))
    events = [{**e, "out_start": e["out_start"] - spec["offset"], "out_end": e["out_end"] - spec["offset"]}
              for e in spec["captions"]
              if e["out_end"] > spec["offset"] and e["out_start"] < spec["offset"] + length]
    captions = build_caption_track(events, length, size[2], size[3], work)
    seek = min(p["src_start"] for p in pieces)
    args = _encode_args(Path(spec["source"]), pieces, captions, spec["has_audio"], size, seek)
    args += (["-c:a", "pcm_s16le"] if spec["has_audio"] else []) + _video_args()
    args += PROGRESS_ARGS + ["-f", "mov", spec["out"]]
    _run_ffmpeg(args, work, lambda written: tracker and tracker.update(written / max(length, 0.001)))


def _join(chunks: list[str], has_audio: bool, work: Path, partial: Path) -> None:
    """Put the parts together: video is copied as it is, audio is encoded once over the whole length."""
    listing = work / "parts.ffconcat"
    listing.write_text("ffconcat version 1.0\n" + "".join(f"file '{Path(c).name}'\n" for c in chunks))
    args = [config.FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c:v", "copy"]
    args += ["-c:a", "aac", "-b:a", "160k"] if has_audio else []
    args += ["-movflags", "+faststart"] + PROGRESS_ARGS + ["-f", "mp4", str(partial)]
    _run_ffmpeg(args, work, lambda written: None)


def _render_here(specs: list[dict], tracker=None) -> None:
    for i, spec in enumerate(specs):
        render_chunk(spec, _PartTracker(tracker, i, len(specs)) if tracker else None)


class _PartTracker:
    def __init__(self, tracker, index: int, count: int):
        self.tracker, self.index, self.count = tracker, index, count

    def update(self, done: float | None = None, label: str | None = None) -> None:
        self.tracker.update(None if done is None else (self.index + done) / self.count, label)


def export(project, platform: str, tracker=None, chunks: int = 1, run_chunks=None) -> dict:
    """Render the edit for a platform. With chunks > 1 it is encoded in parts, each handed to
    `run_chunks(specs, tracker)` (default: one after another here), and joined."""
    if platform not in PLATFORMS:
        raise ValueError(f"Unknown platform '{platform}'. Use original, tiktok, reels, shorts or youtube.")
    meta, el = project.meta, project.editlist
    plan = compute_plan(el, project.words)
    if not plan["pieces"]:
        raise ValueError("Nothing left to export: every part of the video has been cut.")
    aspect = PLATFORMS[platform]["aspect"] or el.get("aspect", "source")
    src_w, src_h = meta["width"], meta["height"]
    out_w, out_h = output_size(aspect, src_w, src_h)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = project.dir / "exports"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / export_name(meta.get("filename") or "video", platform, stamp)
    token = uuid.uuid4().hex[:6]  # workers may render the same project in the same second
    partial = out_dir / f".{out_path.stem}-{token}.partial.mp4"  # never listed as an export until it's verified
    work = project.dir / "render" / f"{stamp}-{token}"
    has_audio = bool(meta.get("has_audio"))
    size = (src_w, src_h, out_w, out_h)

    started = time.time()
    total = max(plan["out_duration"], 0.001)
    try:
        parts = split_pieces(plan["pieces"], chunks) if chunks > 1 else []
        if len(parts) > 1:
            specs = [{"source": str(project.source_path), "pieces": pieces, "offset": offset,
                      "captions": plan["captions"], "has_audio": has_audio, "size": size,
                      "work": str(work / f"part{i:02d}"), "out": str(work / f"part{i:02d}.mov")}
                     for i, (offset, pieces) in enumerate(parts)]
            work.mkdir(parents=True, exist_ok=True)
            (run_chunks or _render_here)(specs, tracker)
            if tracker:
                tracker.update(None, "Joining the parts")
            _join([spec["out"] for spec in specs], has_audio, work, partial)
        else:
            caption_list = build_caption_track(plan["captions"], plan["out_duration"], out_w, out_h, work)
            args = _encode_args(project.source_path, plan["pieces"], caption_list, has_audio, size)
            args += (["-c:a", "aac", "-b:a", "160k"] if has_audio else []) + _video_args()
            args += ["-t", f"{plan['out_duration']:.3f}", "-movflags", "+faststart"]
            args += PROGRESS_ARGS + ["-f", "mp4", str(partial)]
            _run_ffmpeg(args, work, lambda written: tracker and tracker.update(written / total))
        if tracker:
            tracker.update(None, "Checking the file")
        verified = verify_export(partial, plan["out_duration"], has_audio, out_w, out_h)
        partial.replace(out_path)
        out_path.with_suffix(".json").write_text(json.dumps({"verified": verified, "platform": platform}))
    finally:
        partial.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)
    return {
        "platform": platform,
        "label": PLATFORMS[platform]["label"],
        "path": str(out_path),
        "name": out_path.name,
        "url": f"/files/{project.id}/exports/{out_path.name}",
        "bytes": out_path.stat().st_size,
        "width": out_w,
        "height": out_h,
        "duration": plan["out_duration"],
        "render_seconds": round(time.time() - started, 1),
        "verified": verified,
    }


def copy_export(project, info: dict, platform: str) -> dict:
    """Another platform with the same frame shape: reuse the finished render instead of encoding it again."""
    src = Path(info["path"])
    out_path = src.with_name(export_name(project.meta.get("filename") or "video", platform,
                                         src.stem.rsplit("-", 2)[-2] + "-" + src.stem.rsplit("-", 2)[-1]))
    shutil.copyfile(src, out_path)
    if src.with_suffix(".json").exists():
        out_path.with_suffix(".json").write_text(json.dumps({"verified": info.get("verified"), "platform": platform}))
    return {**info, "platform": platform, "label": PLATFORMS[platform]["label"], "path": str(out_path),
            "name": out_path.name, "url": f"/files/{project.id}/exports/{out_path.name}", "render_seconds": 0.0}
