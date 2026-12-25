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


def export(project, platform: str, tracker) -> dict:
    """render.export, through the queue when one is configured."""
    if not config.REDIS_URL:
        return render.export(project, platform, tracker)

    from redis import Redis, RedisError
    from rq import Queue

    try:
        redis = Redis.from_url(config.REDIS_URL, socket_connect_timeout=3)
        job = Queue(QUEUE, connection=redis).enqueue(export_job, project.id, platform,
                                                     job_timeout=1900, result_ttl=600)
    except RedisError as exc:
        raise MediaError(f"Can't reach the export queue ({type(exc).__name__}). Is Redis running?") from exc
    queued_since = time.monotonic()
    try:
        while True:
            status = job.get_status(refresh=True)
            if status == "finished":
                break
            if status in ("failed", "stopped", "canceled"):
                raise MediaError("Export failed in the worker. Check the worker's log.")
            if status == "queued" and time.monotonic() - queued_since > QUEUE_TIMEOUT_S:
                job.cancel()
                raise MediaError("No export worker picked up the job. Start one, or unset REDIS_URL.")
            meta = job.get_meta(refresh=True)
            tracker.update(meta.get("done"), meta.get("label"))  # raises Cancelled if the user pressed Stop
            time.sleep(0.1)
    except progress.Cancelled:
        redis.set(_cancel_key(job.id), 1, ex=3600)
        if job.get_status(refresh=True) == "queued":
            job.cancel()
        for _ in range(100):  # give the worker a moment to delete its partial file
            if job.get_status(refresh=True) != "started":
                break
            time.sleep(0.1)
        raise
    result = job.return_value()
    if result.get("cancelled"):
        raise progress.Cancelled()
    if "error" in result:
        raise (ValueError if result["invalid"] else MediaError)(result["error"])
    return result["info"]
