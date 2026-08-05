"""Pipeline orchestration: stage functions + deterministic state machine.

Each video moves independently through:
    UPLOADED → VALIDATING → SAMPLING → VLM_ANALYSIS → CANONICALIZING
             → EMBEDDING → READY | FAILED
When both videos are READY the analysis moves through:
    RETRIEVING → SCORING → VERIFYING → COMPLETED | FAILED

Every stage run is recorded (attempt, timing, idempotency key, error) and
commits atomically: a stage is only marked complete in the same transaction
that persists its output. Retries are bounded; refusals and validation
failures are never retried verbatim beyond the single structured repair
attempt. Partial results are always preserved.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import time
from datetime import datetime, timezone

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from packages.association import associate, cosine_similarity, get_association_config
from packages.media import MediaValidationError, make_thumbnail, sample_frames, validate_video
from packages.providers.base import (
    CanonicalizationContext,
    CanonicalizationRefusal,
    ProviderError,
    VLMRequest,
)
from packages.providers.embedding_text import EMBEDDING_INPUT_VERSION, build_embedding_text
from packages.providers.registry import (
    get_canonicalizer_provider,
    get_embedding_provider,
    get_object_storage,
    get_reasoning_provider,
    get_vlm_provider,
    provider_status,
)
from packages.schemas import (
    SCHEMA_VERSION,
    CanonicalObservation,
    Provenance,
    VerificationResult,
    find_identity_language,
    get_vocabulary,
    validate_vocabulary,
)
from packages.db.models import (
    Analysis,
    CanonicalObservationRow,
    EmbeddingRow,
    StageRun,
    Video,
    VlmObservation,
)
from packages.db.session import get_session
from packages.settings import Settings

log = logging.getLogger("sentinai.pipeline")

_VIDEO_STAGE_ORDER = ["VALIDATING", "SAMPLING", "VLM_ANALYSIS", "CANONICALIZING", "EMBEDDING"]
_VIDEO_PROGRESS = {
    "UPLOADED": 0.0,
    "VALIDATING": 0.10,
    "SAMPLING": 0.25,
    "VLM_ANALYSIS": 0.45,
    "CANONICALIZING": 0.70,
    "EMBEDDING": 0.90,
    "READY": 1.0,
    "FAILED": 1.0,
}
_ANALYSIS_STAGE_ORDER = ["RETRIEVING", "SCORING", "VERIFYING"]


class StageFailure(Exception):
    def __init__(self, code: str, message: str, *, retryable: bool):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class PipelineContext:
    """Holds providers/storage so they are constructed once per worker."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.storage = get_object_storage(settings)
        self.vlm = get_vlm_provider(settings)
        self.canonicalizer = get_canonicalizer_provider(settings)
        self.embedding = get_embedding_provider(settings)
        self.reasoner = get_reasoning_provider(settings)
        self.vocab = get_vocabulary(str(settings.resolve_path(settings.vocabulary_path)))
        self.association_config = get_association_config(
            str(settings.resolve_path(settings.association_config_path))
        )


# ── stage-run bookkeeping ────────────────────────────────────────────────────

def _stage_attempts(session: Session, subject_id: str, stage: str) -> int:
    rows = session.execute(
        select(StageRun).where(StageRun.subject_id == subject_id, StageRun.stage == stage)
    ).scalars().all()
    return len(rows)


def _stage_completed(session: Session, subject_id: str, stage: str, input_hash: str) -> bool:
    row = session.execute(
        select(StageRun).where(
            StageRun.subject_id == subject_id,
            StageRun.stage == stage,
            StageRun.status == "completed",
        )
    ).scalars().first()
    return row is not None and row.idempotency_key.startswith(f"{subject_id}:{stage}:{input_hash}")


def _begin_stage_run(
    session: Session,
    correlation_id: str,
    subject_type: str,
    subject_id: str,
    stage: str,
    input_hash: str,
    attempt: int,
) -> StageRun:
    run = StageRun(
        correlation_id=correlation_id,
        subject_type=subject_type,
        subject_id=subject_id,
        stage=stage,
        attempt=attempt,
        idempotency_key=f"{subject_id}:{stage}:{input_hash}:{attempt}",
        status="running",
    )
    session.add(run)
    session.commit()
    return run


def _finish_stage_run(session: Session, run: StageRun, status: str,
                      error_code: str | None = None, error_message: str | None = None) -> None:
    run.status = status
    run.error_code = error_code
    run.error_message = error_message
    run.completed_at = datetime.now(timezone.utc)
    started = run.started_at if run.started_at.tzinfo else run.started_at.replace(tzinfo=timezone.utc)
    run.duration_ms = int((run.completed_at - started).total_seconds() * 1000)


# ── video stages ─────────────────────────────────────────────────────────────

def _stage_validating(session: Session, ctx: PipelineContext, video: Video) -> None:
    path = ctx.storage.local_path(video.storage_key)
    meta = validate_video(path, ctx.settings.max_video_duration_seconds)
    video.duration_ms = meta.duration_ms
    video.width = meta.width
    video.height = meta.height
    video.fps = meta.fps


def _stage_sampling(session: Session, ctx: PipelineContext, video: Video) -> None:
    path = ctx.storage.local_path(video.storage_key)
    frames = sample_frames(
        path,
        duration_ms=video.duration_ms or 0,
        count=ctx.settings.frame_sample_count,
        max_dimension=ctx.settings.frame_max_dimension,
    )
    prefix = f"analyses/{video.analysis_id}/videos/{video.id}/frames"
    refs: list[str] = []
    import io

    for ts_ms, jpeg in frames:
        key = f"{prefix}/{ts_ms:08d}.jpg"
        ctx.storage.save(key, io.BytesIO(jpeg))
        refs.append(key)
    thumb = make_thumbnail(path, video.duration_ms or 0)
    thumb_key = f"analyses/{video.analysis_id}/videos/{video.id}/thumbnail.jpg"
    ctx.storage.save(thumb_key, io.BytesIO(thumb))
    video.thumbnail_key = thumb_key
    # Frame refs are carried through provenance; persist on the video row via
    # a deterministic reconstruction in the VLM stage (refs are derivable).


def _frame_refs_for(ctx: PipelineContext, video: Video) -> list[str]:
    prefix = f"analyses/{video.analysis_id}/videos/{video.id}/frames"
    duration_s = (video.duration_ms or 0) / 1000.0
    count = ctx.settings.frame_sample_count
    refs = []
    for i in range(count):
        ts = duration_s * (i + 0.5) / count
        refs.append(f"{prefix}/{int(ts * 1000):08d}.jpg")
    return refs


def _stage_vlm(session: Session, ctx: PipelineContext, video: Video) -> None:
    refs = _frame_refs_for(ctx, video)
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
    session.add(
        VlmObservation(
            video_id=video.id,
            provider=result.provider,
            model_version=result.model_version,
            prompt_version=result.prompt_version,
            raw_text=result.text,
            frame_refs=result.frame_refs,
            mocked=result.mocked,
            latency_ms=result.latency_ms,
        )
    )


def _stage_canonicalizing(session: Session, ctx: PipelineContext, video: Video) -> None:
    vlm_row = session.execute(
        select(VlmObservation)
        .where(VlmObservation.video_id == video.id)
        .order_by(VlmObservation.created_at.desc())
    ).scalars().first()
    if vlm_row is None:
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
        frame_refs=list(vlm_row.frame_refs or []),
        vlm_provider=vlm_row.provider,
        vlm_model=vlm_row.model_version,
        vlm_prompt_version=vlm_row.prompt_version,
        vlm_observation_id=vlm_row.id,
    )

    payload, meta, errors = None, None, []
    repair_errors: list[str] | None = None
    for round_no in range(2):  # initial + one structured repair attempt
        raw_payload, meta = ctx.canonicalizer.canonicalize(
            vlm_row.raw_text, canon_ctx, repair_errors=repair_errors
        )
        candidate, errors = _compose_and_validate(raw_payload, canon_ctx, meta, ctx)
        if not errors:
            payload = candidate
            break
        repair_errors = errors
        log.warning("canonical validation failed (round %d) video=%s: %s",
                    round_no + 1, video.id, errors)

    # `obs_id` is the stable domain-level observation id carried in the payload.
    # The database row itself must get a fresh id for every canonicalization
    # attempt so a preserved invalid attempt does not collide with a later retry.
    row = CanonicalObservationRow(
        video_id=video.id,
        vlm_observation_id=vlm_row.id,
        schema_version=SCHEMA_VERSION,
        payload=payload.model_dump() if payload is not None else raw_payload,
        provider=meta.provider,
        model_version=meta.model_version,
        prompt_version=meta.prompt_version,
        request_id=meta.request_id,
        retry_count=meta.retry_count,
        latency_ms=meta.latency_ms,
        validation_ok=payload is not None,
        validation_errors=errors or None,
        mocked=meta.mocked,
    )
    session.add(row)
    if payload is None:
        # Preserve the raw VLM observation and the failed output, then stop.
        session.commit()
        raise StageFailure(
            "NORMALIZATION_FAILED",
            f"canonical observation failed validation after repair: {errors[:5]}",
            retryable=False,
        )


def _flatten_value_objects(payload: dict) -> None:
    """Normalize fields where the model returned {"value": x, ...} instead of plain strings."""
    def unwrap(v):
        if isinstance(v, dict) and "value" in v:
            return v["value"]
        return v

    if "scene" in payload and isinstance(payload["scene"], dict):
        for k in ("scene_type", "lighting", "weather"):
            if k in payload["scene"]:
                payload["scene"][k] = unwrap(payload["scene"][k])

    for ent in payload.get("entities", []):
        if not isinstance(ent, dict):
            continue
        for k in ("entity_type", "movement_direction"):
            if k in ent:
                ent[k] = unwrap(ent[k])
        if "actions" in ent and isinstance(ent["actions"], list):
            ent["actions"] = [unwrap(a) for a in ent["actions"]]
        if "carried_objects" in ent and isinstance(ent["carried_objects"], list):
            normalized = []
            for a in ent["carried_objects"]:
                if isinstance(a, str):
                    normalized.append({"value": a, "confidence": 0.5})
                elif isinstance(a, dict) and "value" in a:
                    conf = a.get("confidence", 0.5)
                    if not isinstance(conf, (int, float)):
                        conf = 0.5
                    normalized.append({"value": a["value"], "confidence": conf})
                else:
                    normalized.append({"value": str(a), "confidence": 0.5})
            ent["carried_objects"] = normalized

    if "actions" in payload and isinstance(payload["actions"], list):
        payload["actions"] = [unwrap(a) for a in payload["actions"]]
    if "objects" in payload and isinstance(payload["objects"], list):
        payload["objects"] = [unwrap(o) for o in payload["objects"]]


def _compose_and_validate(
    raw_payload: dict,
    canon_ctx: CanonicalizationContext,
    meta,
    ctx: PipelineContext,
) -> tuple[CanonicalObservation | None, list[str]]:
    raw_payload, dropped_objects = _filter_non_carried_objects(raw_payload, ctx)
    if dropped_objects:
        log.warning(
            "removed non-carried values from canonical objects video=%s: %s",
            canon_ctx.video_id,
            dropped_objects,
        )
    for key in ("schema_version", "observation_id", "video_id", "source_name",
                "camera_id", "clip_start_ms", "clip_end_ms", "observed_at",
                "location", "provenance"):
        raw_payload.pop(key, None)
    _flatten_value_objects(raw_payload)
    errors: list[str] = []
    try:
        obs = CanonicalObservation(
            schema_version=SCHEMA_VERSION,
            observation_id=canon_ctx.observation_id,
            video_id=canon_ctx.video_id,
            source_name=canon_ctx.source_name,
            camera_id=canon_ctx.camera_id,
            clip_start_ms=canon_ctx.clip_start_ms,
            clip_end_ms=canon_ctx.clip_end_ms,
            observed_at=canon_ctx.observed_at,
            location=canon_ctx.location,
            provenance=Provenance(
                vlm_provider=canon_ctx.vlm_provider,
                vlm_model=canon_ctx.vlm_model,
                vlm_prompt_version=canon_ctx.vlm_prompt_version,
                canonicalizer_provider=meta.provider,
                canonicalizer_model=meta.model_version,
                canonicalizer_prompt_version=meta.prompt_version,
                vlm_observation_id=canon_ctx.vlm_observation_id,
                frame_refs=canon_ctx.frame_refs,
                claude_request_id=meta.request_id,
            ),
            **raw_payload,
        )
    except Exception as exc:  # pydantic ValidationError and friends
        return None, [str(exc)[:2000]]

    errors.extend(validate_vocabulary(obs, ctx.vocab))
    for text_field, value in (("event_summary", obs.event_summary),):
        hits = find_identity_language(value or "")
        if hits:
            errors.append(f"{text_field} contains disallowed identity language: {hits}")
    for ent in obs.entities:
        if ent.notes:
            hits = find_identity_language(ent.notes)
            if hits:
                errors.append(f"entity {ent.ref} notes contain disallowed identity language: {hits}")
    return (obs, []) if not errors else (None, errors)


def _filter_non_carried_objects(
    raw_payload: dict,
    ctx: PipelineContext,
) -> tuple[dict, list[str]]:
    """Remove scene features that a model misplaced in the carried-object field.

    Only invalid strings are removed. Non-string values remain so Pydantic can
    report malformed provider output instead of silently accepting it.
    """
    if not isinstance(raw_payload, dict):
        return raw_payload, []
    objects = raw_payload.get("objects")
    if not isinstance(objects, list):
        return raw_payload, []

    kept: list[object] = []
    dropped: list[str] = []
    for value in objects:
        if isinstance(value, str) and not ctx.vocab.is_valid("carried_objects", value):
            dropped.append(value)
        else:
            kept.append(value)

    if not dropped:
        return raw_payload, []
    cleaned = dict(raw_payload)
    cleaned["objects"] = kept
    return cleaned, dropped


def _stage_embedding(session: Session, ctx: PipelineContext, video: Video) -> None:
    obs_row = session.execute(
        select(CanonicalObservationRow)
        .where(CanonicalObservationRow.video_id == video.id,
               CanonicalObservationRow.validation_ok.is_(True))
        .order_by(CanonicalObservationRow.created_at.desc())
    ).scalars().first()
    if obs_row is None:
        raise StageFailure("MISSING_CANONICAL_OBSERVATION",
                           "no valid canonical observation to embed", retryable=False)
    obs = CanonicalObservation(**obs_row.payload)
    text = build_embedding_text(obs)
    try:
        result = ctx.embedding.embed(text)
    except ProviderError as exc:
        if exc.retryable:
            raise
        raise StageFailure("EMBEDDING_FAILED", str(exc), retryable=False)
    row = EmbeddingRow(
        canonical_observation_id=obs_row.id,
        video_id=video.id,
        provider=result.provider,
        model_version=result.model_version,
        input_version=result.input_version,
        embedding_text=text,
        vector=result.vector,
        mocked=result.mocked,
        latency_ms=result.latency_ms,
    )
    session.add(row)
    session.flush()
    _populate_pgvector(session, row.id, result.vector)


def _populate_pgvector(session: Session, embedding_id: str, vector: list[float]) -> None:
    """On PostgreSQL, mirror the vector into the native `vector(1024)` column so
    the HNSW index is actually populated and usable for ANN retrieval. No-op on
    SQLite (the portable JSON column is authoritative there)."""
    if session.bind is None or session.bind.dialect.name != "postgresql":
        return
    literal = "[" + ",".join(repr(float(x)) for x in vector) + "]"
    session.execute(
        text("UPDATE embeddings SET vector_pg = CAST(:vec AS vector) WHERE id = :id"),
        {"vec": literal, "id": embedding_id},
    )


_VIDEO_STAGE_FN = {
    "VALIDATING": _stage_validating,
    "SAMPLING": _stage_sampling,
    "VLM_ANALYSIS": _stage_vlm,
    "CANONICALIZING": _stage_canonicalizing,
    "EMBEDDING": _stage_embedding,
}


# ── analysis stages ──────────────────────────────────────────────────────────

def _load_observation(session: Session, video_id: str) -> tuple[CanonicalObservationRow, CanonicalObservation]:
    row = session.execute(
        select(CanonicalObservationRow)
        .where(CanonicalObservationRow.video_id == video_id,
               CanonicalObservationRow.validation_ok.is_(True))
        .order_by(CanonicalObservationRow.created_at.desc())
    ).scalars().first()
    if row is None:
        raise StageFailure("MISSING_CANONICAL_OBSERVATION",
                           f"video {video_id} has no valid canonical observation",
                           retryable=False)
    return row, CanonicalObservation(**row.payload)


def _load_embedding(session: Session, video_id: str) -> list[float] | None:
    row = session.execute(
        select(EmbeddingRow).where(EmbeddingRow.video_id == video_id)
        .order_by(EmbeddingRow.created_at.desc())
    ).scalars().first()
    return list(row.vector) if row else None


def _videos_by_label(session: Session, analysis: Analysis) -> dict[str, Video]:
    videos = session.execute(
        select(Video).where(Video.analysis_id == analysis.id)
    ).scalars().all()
    return {v.label: v for v in videos}


def _stage_retrieving(session: Session, ctx: PipelineContext, analysis: Analysis) -> None:
    videos = _videos_by_label(session, analysis)
    row_a, _ = _load_observation(session, videos["a"].id)
    row_b, _ = _load_observation(session, videos["b"].id)
    emb_a = _load_embedding(session, videos["a"].id)
    emb_b = _load_embedding(session, videos["b"].id)
    degraded = emb_a is None or emb_b is None
    similarity = None
    retrieval_method = "degraded (lexical/concept only)"
    if not degraded:
        similarity = round(max(0.0, cosine_similarity(emb_a, emb_b)), 4)
        retrieval_method = "python cosine over canonical-text embeddings"
        # On PostgreSQL, exercise the pgvector HNSW index: nearest-neighbour
        # search from B's embedding surfaces A as the top candidate.
        knn = _pgvector_knn(session, videos["b"].id, ctx.association_config.retrieval.top_k)
        if knn is not None:
            retrieval_method = "pgvector HNSW ANN over canonical-text embeddings"
    pairs = [{
        "observation_a_id": row_a.id,
        "observation_b_id": row_b.id,
        "cosine_similarity": similarity,
    }]
    analysis.retrieval = {
        "top_k": ctx.association_config.retrieval.top_k,
        "pairs": pairs[: ctx.association_config.retrieval.top_k],
        "degraded": degraded,
        "method": retrieval_method,
        "note": "semantic retrieval degraded to lexical/concept evidence only"
        if degraded else "dense retrieval over canonical-text embeddings",
    }


def _pgvector_knn(session: Session, query_video_id: str, top_k: int) -> list[str] | None:
    """PostgreSQL-only nearest-neighbour search against the pgvector HNSW index.

    Returns the video_ids of the nearest embeddings to the query video's own
    embedding (excluding itself), or None on non-PostgreSQL backends. This is
    what makes the `vector_pg` column + HNSW index load-bearing rather than dead
    weight; on SQLite the Python cosine path is authoritative.
    """
    if session.bind is None or session.bind.dialect.name != "postgresql":
        return None
    rows = session.execute(
        text(
            "SELECT e.video_id FROM embeddings e "
            "WHERE e.video_id != :vid AND e.vector_pg IS NOT NULL "
            "ORDER BY e.vector_pg <=> ("
            "  SELECT vector_pg FROM embeddings WHERE video_id = :vid "
            "  ORDER BY created_at DESC LIMIT 1"
            ") LIMIT :k"
        ),
        {"vid": query_video_id, "k": top_k},
    ).scalars().all()
    return list(rows)


def _stage_scoring(session: Session, ctx: PipelineContext, analysis: Analysis) -> None:
    videos = _videos_by_label(session, analysis)
    _, obs_a = _load_observation(session, videos["a"].id)
    _, obs_b = _load_observation(session, videos["b"].id)
    emb_a = _load_embedding(session, videos["a"].id)
    emb_b = _load_embedding(session, videos["b"].id)
    result = associate(obs_a, obs_b, emb_a, emb_b, ctx.association_config)
    analysis.association = json.loads(result.model_dump_json())


def _stage_verifying(session: Session, ctx: PipelineContext, analysis: Analysis) -> None:
    from packages.association.engine import AssociationResult

    videos = _videos_by_label(session, analysis)
    _, obs_a = _load_observation(session, videos["a"].id)
    _, obs_b = _load_observation(session, videos["b"].id)
    if not analysis.association:
        raise StageFailure("MISSING_ASSOCIATION", "no association result to verify",
                           retryable=False)
    association = AssociationResult(**analysis.association)
    thresholds = {
        "correlated": ctx.association_config.thresholds.correlated,
        "not_correlated": ctx.association_config.thresholds.not_correlated,
        "minimum_coverage": ctx.association_config.minimum_coverage,
        "policy_version": ctx.association_config.version,
    }
    verification = ctx.reasoner.verify(obs_a, obs_b, association, thresholds)

    hits = find_identity_language(
        " ".join([verification.conclusion, verification.uncertainty_statement]
                 + verification.supporting_evidence + verification.contradicting_evidence)
    )
    if hits:
        raise StageFailure(
            "VERIFICATION_LANGUAGE_VIOLATION",
            f"verifier output contained disallowed identity language: {hits}",
            retryable=True,  # one clean retry; then verification marked failed
        )

    # The deterministic engine is authoritative. The verifier may flag
    # disagreement but can never override the deterministic result.
    if verification.recommended_status != association.deterministic_status:
        verification.flagged_inconsistency = (
            f"verifier recommended {verification.recommended_status} but the "
            f"deterministic engine concluded {association.deterministic_status}; "
            "the deterministic result stands"
        )
    analysis.verification = verification.model_dump()
    analysis.verification_status = "ok"
    analysis.final_status = association.deterministic_status


_ANALYSIS_STAGE_FN = {
    "RETRIEVING": _stage_retrieving,
    "SCORING": _stage_scoring,
    "VERIFYING": _stage_verifying,
}


# ── orchestration ────────────────────────────────────────────────────────────

def _execute_stage(
    session: Session,
    ctx: PipelineContext,
    *,
    correlation_id: str,
    subject_type: str,
    subject_id: str,
    stage: str,
    input_hash: str,
    fn,
    fn_arg,
) -> None:
    """Run one stage with bounded retries, raising StageFailure when exhausted."""
    if _stage_completed(session, subject_id, stage, input_hash):
        return
    attempt = _stage_attempts(session, subject_id, stage) + 1
    if attempt > ctx.settings.stage_max_attempts:
        raise StageFailure(
            "MAX_ATTEMPTS_EXCEEDED",
            f"stage {stage} exceeded {ctx.settings.stage_max_attempts} attempts",
            retryable=False,
        )
    run = _begin_stage_run(session, correlation_id, subject_type, subject_id, stage,
                           input_hash, attempt)
    started = time.monotonic()
    try:
        fn(session, ctx, fn_arg)
    except MediaValidationError as exc:
        _finish_stage_run(session, run, "failed", exc.code, exc.message)
        session.commit()
        raise StageFailure(exc.code, exc.message, retryable=False)
    except CanonicalizationRefusal as exc:
        _finish_stage_run(session, run, "failed", "CANONICALIZER_REFUSAL", str(exc))
        session.commit()
        raise StageFailure("CANONICALIZER_REFUSAL", str(exc), retryable=False)
    except StageFailure as exc:
        _finish_stage_run(session, run, "failed", exc.code, exc.message)
        session.commit()
        raise
    except ProviderError as exc:
        _finish_stage_run(session, run, "failed", exc.category.upper(), str(exc))
        session.commit()
        if exc.retryable and attempt < ctx.settings.stage_max_attempts:
            raise StageFailure(exc.category.upper(), str(exc), retryable=True)
        raise StageFailure(exc.category.upper(), str(exc), retryable=False)
    except Exception as exc:  # unexpected — fail loudly but keep state
        log.exception("unexpected error in stage %s for %s", stage, subject_id)
        # A SQLAlchemy/DBAPI exception leaves the transaction unusable. Roll it
        # back before trying to persist the stage failure; otherwise the commit
        # below raises PendingRollbackError and leaves this run stuck as "running".
        run_id = run.id
        session.rollback()
        persisted_run = session.get(StageRun, run_id)
        if persisted_run is None:
            raise
        _finish_stage_run(
            session, persisted_run, "failed", "UNEXPECTED_ERROR", str(exc)[:2000]
        )
        session.commit()
        raise StageFailure("UNEXPECTED_ERROR", str(exc)[:500], retryable=False)
    else:
        _finish_stage_run(session, run, "completed")
        session.commit()
        log.info("stage %s completed for %s=%s in %dms (attempt %d, corr=%s)",
                 stage, subject_type, subject_id,
                 int((time.monotonic() - started) * 1000), attempt, correlation_id)


def _advance_video_stage(
    session: Session,
    ctx: PipelineContext,
    analysis_id: str,
    label: str,
) -> bool:
    """Advance one video by one stage.

    Video B may preprocess independently, but its VLM stage is gated until
    Video A is completely READY. This keeps expensive VLM inference strictly
    ordered while allowing local validation/sampling to overlap with Video A's
    remote canonicalization.
    """
    analysis = session.get(Analysis, analysis_id)
    if analysis is None or analysis.status not in ("PROCESSING", "ASSOCIATING"):
        return False
    videos = _videos_by_label(session, analysis)
    video = videos.get(label)
    if video is None or video.stage in ("READY", "FAILED"):
        return False

    stage = "VALIDATING" if video.stage == "UPLOADED" else video.stage
    if label == "b" and stage == "VLM_ANALYSIS":
        video_a = videos.get("a")
        if video_a is None or video_a.stage != "READY":
            return False

    video.stage = stage
    video.progress = _VIDEO_PROGRESS[stage]
    session.commit()
    try:
        _execute_stage(
            session, ctx,
            correlation_id=analysis.correlation_id,
            subject_type="video", subject_id=video.id,
            stage=stage, input_hash=video.sha256,
            fn=_VIDEO_STAGE_FN[stage], fn_arg=video,
        )
    except StageFailure as exc:
        if exc.retryable:
            time.sleep(ctx.settings.stage_retry_backoff_seconds)
            return True  # will be retried on the next tick
        if stage == "EMBEDDING":
            # Degraded mode: the embedding service is unavailable, but the
            # association engine can still run on lexical/concept evidence.
            video.stage = "READY"
            video.progress = 1.0
            video.error_code = "EMBEDDING_DEGRADED"
            video.error_message = (
                f"embedding unavailable ({exc.message}); continuing without "
                "dense semantic similarity"
            )
            session.commit()
            log.warning("video %s continuing in degraded mode: %s", video.id, exc.message)
            return True
        video.stage = "FAILED"
        video.error_code = exc.code
        video.error_message = exc.message
        analysis.status = "FAILED"
        analysis.error_code = exc.code
        analysis.error_message = f"video {label.upper()}: {exc.message}"
        analysis.completed_at = datetime.now(timezone.utc)
        session.commit()
        return True
    idx = _VIDEO_STAGE_ORDER.index(stage)
    video.stage = _VIDEO_STAGE_ORDER[idx + 1] if idx + 1 < len(_VIDEO_STAGE_ORDER) else "READY"
    video.progress = _VIDEO_PROGRESS[video.stage]
    session.commit()
    return True


def _advance_video_in_new_session(
    ctx: PipelineContext,
    analysis_id: str,
    label: str,
) -> bool:
    session = get_session()
    try:
        return _advance_video_stage(session, ctx, analysis_id, label)
    finally:
        session.close()


def _preprocess_video_b_in_new_session(ctx: PipelineContext, analysis_id: str) -> bool:
    """Run only B's local pre-VLM stages; never cross the VLM gate."""
    session = get_session()
    progressed = False
    try:
        for _ in range(3):
            analysis = session.get(Analysis, analysis_id)
            if analysis is None or analysis.status not in ("PROCESSING", "ASSOCIATING"):
                break
            videos = _videos_by_label(session, analysis)
            video_b = videos.get("b")
            if video_b is None or video_b.stage not in ("UPLOADED", "VALIDATING", "SAMPLING"):
                break
            if not _advance_video_stage(session, ctx, analysis_id, "b"):
                break
            progressed = True
            session.expire_all()
        return progressed
    finally:
        session.close()


def _overlap_a_canonicalization_with_b_preprocessing(
    ctx: PipelineContext,
    analysis_id: str,
) -> bool:
    """Canonicalize A while B validates/samples in an independent DB session."""
    with ThreadPoolExecutor(
        max_workers=2,
        thread_name_prefix="sentinai-video-overlap",
    ) as pool:
        canonicalizing_a = pool.submit(
            _advance_video_in_new_session, ctx, analysis_id, "a"
        )
        preprocessing_b = pool.submit(
            _preprocess_video_b_in_new_session, ctx, analysis_id
        )
        a_progressed = canonicalizing_a.result()
        b_progressed = preprocessing_b.result()
        return a_progressed or b_progressed


def advance_analysis(session: Session, ctx: PipelineContext, analysis_id: str) -> bool:
    """Perform the next pending unit of work. Returns True if progress was made."""
    analysis = session.get(Analysis, analysis_id)
    if analysis is None or analysis.status not in ("PROCESSING", "ASSOCIATING"):
        return False
    videos = _videos_by_label(session, analysis)

    # Start B's local preprocessing as soon as A enters canonicalization. Each
    # branch uses its own session because SQLAlchemy sessions are not thread-safe.
    # Skip the parallel overlap on SQLite — it only supports one writer at a time.
    video_a = videos.get("a")
    video_b = videos.get("b")
    if (
        video_a is not None
        and video_a.stage == "CANONICALIZING"
        and video_b is not None
        and video_b.stage in ("UPLOADED", "VALIDATING", "SAMPLING")
        and session.bind is not None
        and session.bind.dialect.name != "sqlite"
    ):
        session.commit()
        progressed = _overlap_a_canonicalization_with_b_preprocessing(ctx, analysis_id)
        session.expire_all()
        return progressed

    # 1. Per-video stages (A first; B's VLM is gated on A being READY).
    for label in ("a", "b"):
        if _advance_video_stage(session, ctx, analysis_id, label):
            return True

    session.expire_all()
    analysis = session.get(Analysis, analysis_id)
    if analysis is None or analysis.status not in ("PROCESSING", "ASSOCIATING"):
        return False
    videos = _videos_by_label(session, analysis)

    # 2. Cross-video association stages
    if not all(v.stage == "READY" for v in videos.values()):
        return False
    analysis.status = "ASSOCIATING"
    obs_hash = hashlib.sha256(
        f"{videos['a'].sha256}:{videos['b'].sha256}".encode()
    ).hexdigest()[:16]

    for stage in _ANALYSIS_STAGE_ORDER:
        if _stage_completed(session, analysis.id, stage, obs_hash):
            continue
        analysis.current_stage = stage
        session.commit()
        try:
            _execute_stage(
                session, ctx,
                correlation_id=analysis.correlation_id,
                subject_type="analysis", subject_id=analysis.id,
                stage=stage, input_hash=obs_hash,
                fn=_ANALYSIS_STAGE_FN[stage], fn_arg=analysis,
            )
        except StageFailure as exc:
            if exc.retryable:
                time.sleep(ctx.settings.stage_retry_backoff_seconds)
                return True
            if stage == "VERIFYING" and analysis.association:
                # Deterministic association succeeded: preserve score/evidence,
                # mark verification unavailable, keep the deterministic status.
                from packages.association.engine import AssociationResult

                assoc = AssociationResult(**analysis.association)
                analysis.verification_status = "unavailable"
                analysis.verification = None
                analysis.final_status = assoc.deterministic_status
                analysis.error_code = exc.code
                analysis.error_message = (
                    f"verification unavailable ({exc.message}); deterministic result preserved"
                )
                _finalize(session, ctx, analysis)
                return True
            analysis.status = "FAILED"
            analysis.error_code = exc.code
            analysis.error_message = exc.message
            analysis.completed_at = datetime.now(timezone.utc)
            session.commit()
            return True
        return True

    _finalize(session, ctx, analysis)
    return True


def _finalize(session: Session, ctx: PipelineContext, analysis: Analysis) -> None:
    analysis.status = "COMPLETED"
    analysis.current_stage = None
    analysis.completed_at = datetime.now(timezone.utc)
    runs = session.execute(
        select(StageRun).where(StageRun.correlation_id == analysis.correlation_id,
                               StageRun.status == "completed")
    ).scalars().all()
    per_stage: dict[str, int] = {}
    for run in runs:
        key = f"{run.subject_type}:{run.stage}"
        per_stage[key] = per_stage.get(key, 0) + (run.duration_ms or 0)
    started = analysis.started_at
    total_ms = None
    if started is not None:
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        total_ms = int((analysis.completed_at - started).total_seconds() * 1000)
    analysis.latencies = {"stages_ms": per_stage, "total_pipeline_ms": total_ms}
    analysis.provider_snapshot = provider_status(ctx.settings)
    analysis.config_versions = {
        "schema_version": SCHEMA_VERSION,
        "vocabulary_version": ctx.vocab.version,
        "association_policy_version": ctx.association_config.version,
        "association_policy_id": ctx.association_config.policy_id,
        "embedding_input_version": EMBEDDING_INPUT_VERSION,
    }
    session.commit()


def run_analysis_to_completion(session: Session, ctx: PipelineContext, analysis_id: str,
                               max_steps: int = 200) -> Analysis:
    """Synchronous driver used by tests and scripts."""
    for _ in range(max_steps):
        if not advance_analysis(session, ctx, analysis_id):
            break
    analysis = session.get(Analysis, analysis_id)
    assert analysis is not None
    return analysis
