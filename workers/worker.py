"""Background worker.

Polls the database for analyses with pending work and advances them one stage
at a time. Runs either as a standalone process (`python -m workers.worker`) or
as a daemon thread inside the API process (INLINE_WORKER=true). Restart-safe:
stage idempotency keys prevent duplicate work and completed stages are skipped.
"""
from __future__ import annotations

import logging
import threading
import time

from sqlalchemy import select

from packages.db.models import Analysis, LibraryVideo
from packages.db.session import get_session, init_db
from packages.settings import Settings, get_settings

from .pipeline import PipelineContext, advance_analysis
from .library_pipeline import advance_library_video

log = logging.getLogger("sentinai.worker")


def process_once(ctx: PipelineContext) -> bool:
    """Advance every active analysis and library video by at most one unit of work."""
    progressed = False
    session = get_session()
    try:
        active = session.execute(
            select(Analysis.id).where(Analysis.status.in_(("PROCESSING", "ASSOCIATING")))
        ).scalars().all()
        for analysis_id in active:
            try:
                if advance_analysis(session, ctx, analysis_id):
                    progressed = True
            except Exception:
                log.exception("worker error while advancing analysis %s", analysis_id)
                session.rollback()

        pending_library = session.execute(
            select(LibraryVideo.id).where(
                LibraryVideo.stage.notin_(("READY", "FAILED"))
            )
        ).scalars().all()
        for video_id in pending_library:
            try:
                if advance_library_video(session, ctx, video_id):
                    progressed = True
            except Exception:
                log.exception("worker error while advancing library video %s", video_id)
                session.rollback()
    finally:
        session.close()
    return progressed


def _build_context(settings: Settings) -> PipelineContext | None:
    """Build the pipeline context, returning None (not raising) on failure.

    A provider misconfiguration (e.g. a `modal` provider with no endpoint URL)
    raises during construction. The worker must NOT die from that — otherwise it
    would vanish silently while the API keeps accepting jobs, stranding them in
    PROCESSING. Instead we log and let the loop retry construction periodically,
    so the worker recovers as soon as the configuration is corrected.
    """
    try:
        return PipelineContext(settings)
    except Exception:
        log.exception(
            "worker could not build its provider context (check *_PROVIDER and "
            "*_MODAL_URL / ANTHROPIC_API_KEY). Will retry; jobs stay queued."
        )
        return None


def worker_loop(settings: Settings, stop_event: threading.Event | None = None) -> None:
    stop_event = stop_event or threading.Event()
    ctx = _build_context(settings)
    if ctx is not None:
        log.info("worker started (poll=%.2fs, providers=%s/%s/%s/%s)",
                 settings.worker_poll_seconds, settings.vlm_provider,
                 settings.canonicalizer_provider, settings.embedding_provider,
                 settings.reasoning_provider)
    while not stop_event.is_set():
        if ctx is None:
            # Configuration was bad at startup; keep the worker alive and keep
            # trying to build the context so it self-heals once fixed.
            stop_event.wait(max(settings.worker_poll_seconds, 5.0))
            ctx = _build_context(settings)
            continue
        try:
            progressed = process_once(ctx)
        except Exception:
            log.exception("worker tick failed")
            progressed = False
        if not progressed:
            stop_event.wait(settings.worker_poll_seconds)


def start_inline_worker(settings: Settings) -> threading.Event:
    """Start the worker as a daemon thread inside the current process."""
    stop_event = threading.Event()
    thread = threading.Thread(
        target=worker_loop, args=(settings, stop_event), name="sentinai-worker", daemon=True
    )
    thread.start()
    return stop_event


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = get_settings()
    init_db(settings)
    worker_loop(settings)


if __name__ == "__main__":
    main()
