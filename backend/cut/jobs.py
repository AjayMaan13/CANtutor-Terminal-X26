"""Optional export queue. With REDIS_URL set, exports run in RQ workers; without it, in this process.

A worker needs the same CUT_DATA_DIR as the API (the same disk, or a shared volume):
    rq worker --url "$REDIS_URL" exports        (from backend/; on macOS add --worker-class rq.SimpleWorker)

The API still waits for the result and forwards progress, so the progress bar and Stop work as before.
"""

from __future__ import annotations

import time

from . import config, progress, render
from .media import MediaError
from .project import Project

QUEUE = "exports"
QUEUE_TIMEOUT_S = 300  # how long a job may wait for a worker (autoscaled workers take a moment to start)


def _cancel_key(job_id: str) -> str:
    return f"cut:cancel:{job_id}"


class _WorkerTracker:
    """What render.export expects of a tracker, reporting through the job instead of this process."""

    def __init__(self, job):
        self.job = job

    def update(self, done: float | None = None, label: str | None = None) -> None:
        self.job.meta.update(done=done, label=label or self.job.meta.get("label"))
        self.job.save_meta()
        if self.job.connection.exists(_cancel_key(self.job.id)):
            raise progress.Cancelled()


def export_job(project_id: str, platform: str) -> dict:
    """Runs in the worker. Expected failures come back as data so the API can show the same sentence."""
    from rq import get_current_job

    try:
        return {"info": render.export(Project(project_id), platform, _WorkerTracker(get_current_job()))}
    except progress.Cancelled:
        return {"cancelled": True}
    except (ValueError, MediaError) as exc:
        return {"error": str(exc), "invalid": isinstance(exc, ValueError)}


def chunk_job(spec: dict) -> dict:
    """One part of a split export, in a worker."""
    from rq import get_current_job

    try:
        render.render_chunk(spec, _WorkerTracker(get_current_job()))
        return {}
    except progress.Cancelled:
        return {"cancelled": True}
    except (ValueError, MediaError) as exc:
        return {"error": str(exc), "invalid": isinstance(exc, ValueError)}


def _run_on_workers(calls: list[tuple], report) -> list[dict]:
    """Queue (function, *args) calls, wait for all of them, and return what each returned.
    `report(metas)` hears how far they've got; progress.Cancelled from it stops every job."""
    from redis import Redis, RedisError
    from rq import Queue

    try:
        redis = Redis.from_url(config.REDIS_URL, socket_connect_timeout=3)
        queue = Queue(QUEUE, connection=redis)
        jobs = [queue.enqueue(fn, *args, job_timeout=1900, result_ttl=600) for fn, *args in calls]
    except RedisError as exc:
        raise MediaError(f"Can't reach the export queue ({type(exc).__name__}). Is Redis running?") from exc
    queued_since = time.monotonic()
    try:
        while True:
            statuses = [job.get_status(refresh=True) for job in jobs]
            if any(st in ("failed", "stopped", "canceled") for st in statuses):
                raise MediaError("Export failed in the worker. Check the worker's log.")
            if all(st == "finished" for st in statuses):
                break
            if all(st == "queued" for st in statuses) and time.monotonic() - queued_since > QUEUE_TIMEOUT_S:
                raise MediaError("No export worker picked up the job. Start one, or unset REDIS_URL.")
            report([{**job.get_meta(refresh=True), "status": st} for job, st in zip(jobs, statuses)])
            time.sleep(0.1)
    except (progress.Cancelled, MediaError):
        for job in jobs:
            redis.set(_cancel_key(job.id), 1, ex=3600)
            if job.get_status(refresh=True) == "queued":
                job.cancel()
        for _ in range(100):  # give the workers a moment to delete their partial files
            if not any(job.get_status(refresh=True) == "started" for job in jobs):
                break
            time.sleep(0.1)
        raise
    results = [job.return_value() for job in jobs]
    for result in results:
        if result.get("cancelled"):
            raise progress.Cancelled()
        if "error" in result:
            raise (ValueError if result["invalid"] else MediaError)(result["error"])
    return results


def _render_parts(specs: list[dict], tracker) -> None:
    def report(metas):
        done = sum(1.0 if m["status"] == "finished" else (m.get("done") or 0.0) for m in metas) / len(metas)
        tracker.update(done, f"Encoding {len(metas)} parts")

    _run_on_workers([(chunk_job, spec) for spec in specs], report)


def export(project, platform: str, tracker) -> dict:
    """render.export, through the queue when one is configured."""
    if not config.REDIS_URL:
        return render.export(project, platform, tracker)
    if config.EXPORT_CHUNKS > 1:  # this process plans and joins; the workers encode the parts
        return render.export(project, platform, tracker, chunks=config.EXPORT_CHUNKS, run_chunks=_render_parts)

    def report(metas):
        tracker.update(metas[0].get("done"), metas[0].get("label"))  # raises Cancelled if the user pressed Stop

    return _run_on_workers([(export_job, project.id, platform)], report)[0]["info"]
