"""Library pipeline: single-video ingest + auto-match against stored library.

Reuses the same stage functions from the main pipeline (validate, sample, VLM,
canonicalize, embed) but operates on LibraryVideo rows instead of analysis-bound
Video rows. After embedding completes, runs cosine similarity against all other
library entries and scores the top-K matches using the association engine.
"""
from __future__ import annotations

import io
import json
import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from packages.association import associate, cosine_similarity
from packages.media import MediaValidationError, make_thumbnail, sample_frames, validate_video
from packages.providers.base import (
    CanonicalizationContext,
    CanonicalizationRefusal,
    ProviderError,
    VLMRequest,
)
from packages.providers.embedding_text import build_embedding_text
from packages.schemas import (
    SCHEMA_VERSION,
    CanonicalObservation,
)
from packages.db.models import (
    LibraryMatch,
    LibraryVideo,
)
from packages.db.session import get_session

from .pipeline import (
    PipelineContext,
    StageFailure,
    _compose_and_validate,
    _stage_attempts,
    _begin_stage_run,
    _finish_stage_run,
)

log = logging.getLogger("sentinai.library_pipeline")

_LIBRARY_STAGE_ORDER = ["VALIDATING", "SAMPLING", "VLM_ANALYSIS", "CANONICALIZING", "EMBEDDING"]
_LIBRARY_PROGRESS = {
    "UPLOADED": 0.0,
    "VALIDATING": 0.10,
    "SAMPLING": 0.25,
    "VLM_ANALYSIS": 0.45,
    "CANONICALIZING": 0.70,
    "EMBEDDING": 0.90,
    "READY": 1.0,
    "FAILED": 1.0,
}


def _lib_stage_validating(session: Session, ctx: PipelineContext, video: LibraryVideo) -> None:
    path = ctx.storage.local_path(video.storage_key)
    meta = validate_video(path, ctx.settings.max_video_duration_seconds)
    video.duration_ms = meta.duration_ms
    video.width = meta.width
    video.height = meta.height
    video.fps = meta.fps


def _lib_stage_sampling(session: Session, ctx: PipelineContext, video: LibraryVideo) -> None:
    path = ctx.storage.local_path(video.storage_key)
    frames = sample_frames(
        path,
        duration_ms=video.duration_ms or 0,
        count=ctx.settings.frame_sample_count,
        max_dimension=ctx.settings.frame_max_dimension,
    )
    prefix = f"library/{video.id}/frames"
    for ts_ms, jpeg in frames:
        key = f"{prefix}/{ts_ms:08d}.jpg"
        ctx.storage.save(key, io.BytesIO(jpeg))
    thumb = make_thumbnail(path, video.duration_ms or 0)
    thumb_key = f"library/{video.id}/thumbnail.jpg"
    ctx.storage.save(thumb_key, io.BytesIO(thumb))
    video.thumbnail_key = thumb_key


def _lib_frame_refs(ctx: PipelineContext, video: LibraryVideo) -> list[str]:
    prefix = f"library/{video.id}/frames"
    duration_s = (video.duration_ms or 0) / 1000.0
    count = ctx.settings.frame_sample_count
    refs = []
    for i in range(count):
        ts = duration_s * (i + 0.5) / count
        refs.append(f"{prefix}/{int(ts * 1000):08d}.jpg")
    return refs


def _lib_stage_vlm(session: Session, ctx: PipelineContext, video: LibraryVideo) -> None:
    refs = _lib_frame_refs(ctx, video)
    frames: list[bytes] = []
    for key in refs:
        with ctx.storage.open(key) as fh:
            frames.append(fh.read())
    request = VLMRequest(
        video_id=video.id,
        filename=video.original_filename,
        video_sha256=video.sha256,
        frames_jpeg=frames,
        frame_refs=refs,
        duration_ms=video.duration_ms or 0,
        camera_id=video.camera_id,
        location=video.location,
        captured_at=video.captured_at,
    )
    result = ctx.vlm.observe(request)
    video.vlm_raw_text = result.text
    video.vlm_provider = result.provider
    video.vlm_model_version = result.model_version
    video.vlm_prompt_version = result.prompt_version


def _lib_stage_canonicalizing(session: Session, ctx: PipelineContext, video: LibraryVideo) -> None:
    if video.vlm_raw_text is None:
        raise StageFailure("MISSING_VLM_OBSERVATION", "no VLM observation to canonicalize",
                           retryable=False)

    obs_id = f"obs_{video.id}"
    canon_ctx = CanonicalizationContext(
        observation_id=obs_id,
        video_id=video.id,
        source_name=video.original_filename,
        camera_id=video.camera_id,
        location=video.location,
        observed_at=video.captured_at,
        clip_start_ms=0,
        clip_end_ms=video.duration_ms or 0,
        frame_refs=_lib_frame_refs(ctx, video),
        vlm_provider=video.vlm_provider or "unknown",
        vlm_model=video.vlm_model_version or "unknown",
        vlm_prompt_version=video.vlm_prompt_version or "unknown",
        vlm_observation_id=f"vlm_{video.id}",
    )

    payload, meta, errors = None, None, []
    repair_errors: list[str] | None = None
    for round_no in range(2):
        raw_payload, meta = ctx.canonicalizer.canonicalize(
            video.vlm_raw_text, canon_ctx, repair_errors=repair_errors
        )
        candidate, errors = _compose_and_validate(raw_payload, canon_ctx, meta, ctx)
        if not errors:
            payload = candidate
            break
        repair_errors = errors
        log.warning("library canonical validation failed (round %d) video=%s: %s",
                    round_no + 1, video.id, errors)

    if payload is None:
        raise StageFailure(
            "NORMALIZATION_FAILED",
            f"canonical observation failed validation after repair: {errors[:5]}",
            retryable=False,
        )
    video.canonical_payload = payload.model_dump()


def _lib_stage_embedding(session: Session, ctx: PipelineContext, video: LibraryVideo) -> None:
    if video.canonical_payload is None:
        raise StageFailure("MISSING_CANONICAL_OBSERVATION",
                           "no valid canonical observation to embed", retryable=False)
    obs = CanonicalObservation(**video.canonical_payload)
    text = build_embedding_text(obs)
    try:
        result = ctx.embedding.embed(text)
    except ProviderError as exc:
        if exc.retryable:
            raise
        raise StageFailure("EMBEDDING_FAILED", str(exc), retryable=False)
    video.embedding_vector = result.vector
    video.embedding_text = text


_LIB_STAGE_FN = {
    "VALIDATING": _lib_stage_validating,
    "SAMPLING": _lib_stage_sampling,
    "VLM_ANALYSIS": _lib_stage_vlm,
    "CANONICALIZING": _lib_stage_canonicalizing,
    "EMBEDDING": _lib_stage_embedding,
}


def advance_library_video(session: Session, ctx: PipelineContext, video_id: str) -> bool:
    """Advance a library video by one stage. Returns True if progress was made."""
    video = session.get(LibraryVideo, video_id)
    if video is None or video.stage in ("READY", "FAILED"):
        return False

    stage = "VALIDATING" if video.stage == "UPLOADED" else video.stage
    video.stage = stage
    video.progress = _LIBRARY_PROGRESS[stage]
    session.commit()

    correlation_id = f"lib_{video.id}"
    attempt = _stage_attempts(session, video.id, stage) + 1
    if attempt > ctx.settings.stage_max_attempts:
        video.stage = "FAILED"
        video.error_code = "MAX_ATTEMPTS_EXCEEDED"
        video.error_message = f"stage {stage} exceeded max attempts"
        session.commit()
        return True

    run = _begin_stage_run(session, correlation_id, "library_video", video.id, stage,
                           video.sha256, attempt)
    try:
        _LIB_STAGE_FN[stage](session, ctx, video)
    except (MediaValidationError, CanonicalizationRefusal) as exc:
        code = getattr(exc, "code", "STAGE_ERROR")
        msg = getattr(exc, "message", str(exc))
        _finish_stage_run(session, run, "failed", code, msg)
        video.stage = "FAILED"
        video.error_code = code
        video.error_message = msg
        session.commit()
        return True
    except StageFailure as exc:
        _finish_stage_run(session, run, "failed", exc.code, exc.message)
        if exc.retryable:
            session.commit()
            return True
        if stage == "EMBEDDING":
            video.stage = "READY"
            video.progress = 1.0
            video.error_code = "EMBEDDING_DEGRADED"
            video.error_message = f"embedding unavailable ({exc.message})"
            session.commit()
            return True
        video.stage = "FAILED"
        video.error_code = exc.code
        video.error_message = exc.message
        session.commit()
        return True
    except ProviderError as exc:
        _finish_stage_run(session, run, "failed", exc.category.upper(), str(exc))
        if exc.retryable and attempt < ctx.settings.stage_max_attempts:
            session.commit()
            return True
        video.stage = "FAILED"
        video.error_code = exc.category.upper()
        video.error_message = str(exc)
        session.commit()
        return True
    except Exception as exc:
        log.exception("unexpected error in library stage %s for %s", stage, video.id)
        _finish_stage_run(session, run, "failed", "UNEXPECTED_ERROR", str(exc)[:2000])
        video.stage = "FAILED"
        video.error_code = "UNEXPECTED_ERROR"
        video.error_message = str(exc)[:500]
        session.commit()
        return True

    _finish_stage_run(session, run, "completed")
    idx = _LIBRARY_STAGE_ORDER.index(stage)
    video.stage = _LIBRARY_STAGE_ORDER[idx + 1] if idx + 1 < len(_LIBRARY_STAGE_ORDER) else "READY"
    video.progress = _LIBRARY_PROGRESS[video.stage]
    session.commit()

    if video.stage == "READY":
        _auto_match(session, ctx, video)

    return True


def _auto_match(session: Session, ctx: PipelineContext, video: LibraryVideo) -> None:
    """Find and score the top-K most similar library videos."""
    if video.embedding_vector is None:
        return

    others = session.execute(
        select(LibraryVideo).where(
            LibraryVideo.id != video.id,
            LibraryVideo.stage == "READY",
            LibraryVideo.embedding_vector.isnot(None),
        )
    ).scalars().all()

    if not others:
        return

    query_vec = video.embedding_vector
    scored: list[tuple[float, LibraryVideo]] = []
    for other in others:
        if other.embedding_vector is None:
            continue
        sim = cosine_similarity(query_vec, other.embedding_vector)
        camera_boost = 0.1 if (video.camera_id and other.camera_id
                               and video.camera_id.strip().lower() == other.camera_id.strip().lower()) else 0.0
        scored.append((sim + camera_boost, other))

    scored.sort(key=lambda x: x[0], reverse=True)
    k = ctx.association_config.retrieval.top_k
    top_k = scored[:k]

    for sim, match_video in top_k:
        if video.canonical_payload is None or match_video.canonical_payload is None:
            continue
        obs_a = CanonicalObservation(**video.canonical_payload)
        obs_b = CanonicalObservation(**match_video.canonical_payload)
        emb_a = video.embedding_vector
        emb_b = match_video.embedding_vector
        try:
            result = associate(obs_a, obs_b, emb_a, emb_b, ctx.association_config)
            verdict = result.deterministic_status
            score = result.score
            detail = json.loads(result.model_dump_json())
        except Exception as exc:
            log.warning("association failed for library match %s<->%s: %s",
                        video.id, match_video.id, exc)
            verdict = None
            score = None
            detail = None

        match = LibraryMatch(
            query_video_id=video.id,
            match_video_id=match_video.id,
            cosine_similarity=round(sim, 4),
            association_score=score,
            verdict=verdict,
            association_detail=detail,
        )
        session.add(match)

        reverse_match = LibraryMatch(
            query_video_id=match_video.id,
            match_video_id=video.id,
            cosine_similarity=round(sim, 4),
            association_score=score,
            verdict=verdict,
            association_detail=detail,
        )
        session.add(reverse_match)

    session.commit()


def rematch_all_library(session: Session, ctx: PipelineContext) -> dict:
    """Rebuild all library matches from scratch using current embeddings and config."""
    from sqlalchemy import delete as sa_delete
    session.execute(sa_delete(LibraryMatch))
    session.commit()

    ready_videos = session.execute(
        select(LibraryVideo).where(
            LibraryVideo.stage == "READY",
            LibraryVideo.embedding_vector.isnot(None),
        )
    ).scalars().all()

    match_count = 0
    for video in ready_videos:
        _auto_match(session, ctx, video)
        match_count += session.execute(
            select(LibraryMatch).where(LibraryMatch.query_video_id == video.id)
        ).scalars().all().__len__()

    return {"videos_processed": len(ready_videos), "matches_created": match_count}


def run_library_video_to_completion(ctx: PipelineContext, video_id: str, max_ticks: int = 50) -> None:
    """Drive a library video through all stages synchronously."""
    for _ in range(max_ticks):
        session = get_session()
        try:
            video = session.get(LibraryVideo, video_id)
            if video is None or video.stage in ("READY", "FAILED"):
                return
            advance_library_video(session, ctx, video_id)
        finally:
            session.close()
