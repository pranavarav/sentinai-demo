"""Sentinai demo API.

FastAPI application exposing the two-video correlation workflow:
upload → background pipeline → deterministic association → verification →
one of exactly three final statuses.
"""
from __future__ import annotations

import hashlib
import io
import logging
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from sqlalchemy import delete, select

from packages.association import get_association_config
from packages.db.models import (
    Analysis,
    CanonicalObservationRow,
    EmbeddingRow,
    LibraryMatch,
    LibraryVideo,
    StageRun,
    Video,
    VlmObservation,
)
from packages.db.session import get_session, init_db
from packages.providers.registry import get_object_storage, provider_status
from packages.schemas import SCHEMA_VERSION, get_vocabulary
from packages.providers.embedding_text import EMBEDDING_INPUT_VERSION
from packages.settings import get_settings
from workers.worker import start_inline_worker

log = logging.getLogger("sentinai.api")

_EXTENSION_BY_TYPE = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
    "video/webm": ".webm",
    "video/x-msvideo": ".avi",
}


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str, *, retryable: bool = False):
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    init_db(settings)
    app.state.storage = get_object_storage(settings)
    app.state.worker_stop = None
    if settings.inline_worker:
        app.state.worker_stop = start_inline_worker(settings)
    yield
    if app.state.worker_stop is not None:
        app.state.worker_stop.set()


app = FastAPI(title="Sentinai Demo API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ApiError)
async def _api_error_handler(request: Request, exc: ApiError):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "retryable": exc.retryable,
                "correlation_id": getattr(request.state, "correlation_id", None),
            }
        },
    )


@app.middleware("http")
async def _correlation_middleware(request: Request, call_next):
    request.state.correlation_id = request.headers.get("X-Correlation-ID", uuid.uuid4().hex)
    response = await call_next(request)
    response.headers["X-Correlation-ID"] = request.state.correlation_id
    return response


# ── health / providers ───────────────────────────────────────────────────────

@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "sentinai-demo-api"}


@app.get("/api/ready")
def ready() -> dict:
    settings = get_settings()
    checks: dict[str, dict] = {}

    try:
        session = get_session()
        session.execute(select(Analysis.id).limit(1))
        session.close()
        checks["database"] = {"ok": True}
    except Exception as exc:
        checks["database"] = {"ok": False, "detail": str(exc)[:200]}

    try:
        storage = get_object_storage(settings)
        probe_key = "readiness/probe.txt"
        storage.save(probe_key, io.BytesIO(b"ok"))
        checks["object_storage"] = {"ok": storage.exists(probe_key)}
    except Exception as exc:
        checks["object_storage"] = {"ok": False, "detail": str(exc)[:200]}

    checks["ffmpeg"] = {"ok": shutil.which("ffmpeg") is not None}
    checks["ffprobe"] = {"ok": shutil.which("ffprobe") is not None}

    try:
        get_vocabulary(str(settings.resolve_path(settings.vocabulary_path)))
        get_association_config(str(settings.resolve_path(settings.association_config_path)))
        checks["config"] = {"ok": True}
    except Exception as exc:
        checks["config"] = {"ok": False, "detail": str(exc)[:200]}

    providers = provider_status(settings)
    provider_errors = _provider_configuration_errors(settings, providers)
    checks["providers"] = {
        "ok": not provider_errors,
        "mode": providers["mode"],
        "detail": "; ".join(provider_errors) if provider_errors else None,
    }

    all_ok = all(c.get("ok") for c in checks.values())
    return {"ready": all_ok, "checks": checks}


@app.get("/api/providers")
def providers() -> dict:
    settings = get_settings()
    vocab = get_vocabulary(str(settings.resolve_path(settings.vocabulary_path)))
    assoc = get_association_config(str(settings.resolve_path(settings.association_config_path)))
    return {
        "providers": provider_status(settings),
        "versions": {
            "schema_version": SCHEMA_VERSION,
            "vocabulary_version": vocab.version,
            "association_policy_version": assoc.version,
            "association_policy_id": assoc.policy_id,
            "embedding_input_version": EMBEDDING_INPUT_VERSION,
        },
        "thresholds": {
            "correlated": assoc.thresholds.correlated,
            "not_correlated": assoc.thresholds.not_correlated,
            "minimum_coverage": assoc.minimum_coverage,
        },
    }


def _provider_configuration_errors(settings, snapshot: dict | None = None) -> list[str]:
    """Return missing configuration that would prevent PipelineContext startup."""
    snapshot = snapshot or provider_status(settings)
    errors: list[str] = []
    if (
        settings.canonicalizer_provider == "claude"
        and not snapshot["canonicalizer"]["api_key_configured"]
    ):
        errors.append("ANTHROPIC_API_KEY is required for the Claude canonicalizer")
    for name, env_name in (
        ("vlm", "VLM_MODAL_URL"),
        ("embedding", "EMBEDDING_MODAL_URL"),
        ("reasoning", "REASONING_MODAL_URL"),
    ):
        if (
            snapshot[name]["provider"] == "modal"
            and not snapshot[name]["endpoint_configured"]
        ):
            errors.append(f"{env_name} is required for the Modal {name} provider")
    if (
        settings.vlm_provider == "parent_cosmos"
        or settings.reasoning_provider == "parent_cosmos"
    ) and not settings.modal_cosmos_reasoner_url:
        errors.append(
            "MODAL_COSMOS_REASONER_URL is required for the parent Cosmos provider"
        )
    if (
        settings.embedding_provider == "openai_embedding"
        and not settings.nvidia_nim_embedding_url
    ):
        errors.append(
            "NVIDIA_NIM_EMBEDDING_URL is required for the OpenAI-compatible "
            "embedding provider"
        )
    return errors


# ── analyses ─────────────────────────────────────────────────────────────────

@app.post("/api/analyses", status_code=201)
def create_analysis() -> dict:
    session = get_session()
    try:
        analysis = Analysis()
        session.add(analysis)
        session.commit()
        return {"analysis_id": analysis.id, "status": analysis.status,
                "correlation_id": analysis.correlation_id}
    finally:
        session.close()


def _get_analysis(session, analysis_id: str) -> Analysis:
    analysis = session.get(Analysis, analysis_id)
    if analysis is None:
        raise ApiError(404, "ANALYSIS_NOT_FOUND", f"analysis {analysis_id} does not exist")
    return analysis


@app.post("/api/analyses/{analysis_id}/videos/{label}")
async def upload_video(
    analysis_id: str,
    label: str,
    file: UploadFile = File(...),
    camera_id: str | None = Form(default=None),
    location: str | None = Form(default=None),
    captured_at: str | None = Form(default=None),
) -> dict:
    settings = get_settings()
    if label not in ("a", "b"):
        raise ApiError(400, "INVALID_LABEL", "label must be 'a' or 'b'")

    media_type = file.content_type or ""
    if media_type not in settings.allowed_media_type_list():
        raise ApiError(
            415, "UNSUPPORTED_MEDIA_TYPE",
            f"media type {media_type!r} is not allowed; allowed: "
            f"{settings.allowed_media_type_list()}",
        )
    if captured_at:
        try:
            datetime.fromisoformat(captured_at.replace("Z", "+00:00"))
        except ValueError:
            raise ApiError(400, "INVALID_TIMESTAMP",
                           "captured_at must be an ISO-8601 timestamp")

    session = get_session()
    try:
        analysis = _get_analysis(session, analysis_id)
        if analysis.status not in ("AWAITING_UPLOADS", "READY", "FAILED"):
            raise ApiError(409, "ANALYSIS_ALREADY_STARTED",
                           "videos cannot be replaced while analysis is running or completed")

        # Stream to a temp file with a hard size limit; hash while reading.
        sha = hashlib.sha256()
        size = 0
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    tmp.close()
                    Path(tmp.name).unlink(missing_ok=True)
                    raise ApiError(413, "FILE_TOO_LARGE",
                                   f"upload exceeds {settings.max_upload_bytes} bytes")
                sha.update(chunk)
                tmp.write(chunk)
            tmp_path = Path(tmp.name)
        if size == 0:
            tmp_path.unlink(missing_ok=True)
            raise ApiError(400, "EMPTY_FILE", "uploaded file is empty")

        digest = sha.hexdigest()
        storage = get_object_storage(settings)
        ext = _EXTENSION_BY_TYPE.get(media_type, ".bin")
        key = f"analyses/{analysis_id}/uploads/{label}_{uuid.uuid4().hex}{ext}"
        try:
            with open(tmp_path, "rb") as fh:
                uri = storage.save(key, fh)
        except Exception:
            # Some backends can leave a partial object when an upload aborts.
            try:
                storage.delete(key)
            except Exception:
                log.warning("failed to clean up partial upload %s", key)
            raise
        finally:
            tmp_path.unlink(missing_ok=True)

        # Duplicate-upload handling: replace any prior upload for this slot.
        existing = session.execute(
            select(Video).where(Video.analysis_id == analysis_id, Video.label == label)
        ).scalars().first()
        replaced = False
        old_storage_key = existing.storage_key if existing is not None else None
        old_thumbnail_key = existing.thumbnail_key if existing is not None else None
        old_video_id = existing.id if existing is not None else None
        if existing is not None:
            # Delete derived rows explicitly before the video. The schema does not
            # declare ON DELETE CASCADE, so replacing a processed/failed upload
            # would otherwise violate foreign keys on PostgreSQL.
            canonical_ids = session.execute(
                select(CanonicalObservationRow.id).where(
                    CanonicalObservationRow.video_id == existing.id
                )
            ).scalars().all()
            session.execute(delete(EmbeddingRow).where(EmbeddingRow.video_id == existing.id))
            if canonical_ids:
                session.execute(
                    delete(CanonicalObservationRow).where(
                        CanonicalObservationRow.id.in_(canonical_ids)
                    )
                )
            session.execute(
                delete(VlmObservation).where(VlmObservation.video_id == existing.id)
            )
            session.execute(delete(StageRun).where(StageRun.subject_id == existing.id))
            session.delete(existing)
            session.flush()
            replaced = True
            # Any cross-video result may depend on the replaced upload. Remove
            # analysis-level stage markers even when the replacement has the same
            # SHA, or idempotency checks could reuse a stale association.
            session.execute(delete(StageRun).where(StageRun.subject_id == analysis.id))
            analysis.current_stage = None
            analysis.final_status = None
            analysis.verification_status = None
            analysis.retrieval = None
            analysis.association = None
            analysis.verification = None
            analysis.latencies = None
            analysis.provider_snapshot = None
            analysis.config_versions = None
            analysis.error_code = None
            analysis.error_message = None
            analysis.completed_at = None

        video = Video(
            analysis_id=analysis_id,
            label=label,
            original_filename=Path(file.filename or "upload").name[:500],
            media_type=media_type,
            storage_key=key,
            storage_uri=uri,
            sha256=digest,
            size_bytes=size,
            camera_id=(camera_id or None),
            location=(location or None),
            captured_at=(captured_at or None),
            stage="UPLOADED",
        )
        session.add(video)

        labels = {
            v.label
            for v in session.execute(
                select(Video).where(Video.analysis_id == analysis_id)
            ).scalars().all()
        } | {label}
        if {"a", "b"} <= labels:
            analysis.status = "READY"
        try:
            session.commit()
        except Exception:
            session.rollback()
            # The new object has no committed DB owner if the transaction failed.
            try:
                storage.delete(key)
            except Exception:
                log.warning("failed to clean up uncommitted upload %s", key)
            raise

        # Only remove the old objects after the DB replacement commits. This
        # avoids rolling the DB back to a row whose object was already deleted.
        if old_storage_key:
            try:
                storage.delete(old_storage_key)
                if old_thumbnail_key:
                    storage.delete(old_thumbnail_key)
                if old_video_id:
                    storage.delete_prefix(
                        f"analyses/{analysis_id}/videos/{old_video_id}"
                    )
            except Exception:
                log.warning("failed to delete replaced upload %s", old_storage_key)
        return {
            "video_id": video.id,
            "label": label,
            "sha256": digest,
            "size_bytes": size,
            "replaced_previous": replaced,
            "analysis_status": analysis.status,
        }
    finally:
        session.close()


@app.post("/api/analyses/{analysis_id}/start")
def start_analysis(analysis_id: str) -> dict:
    settings = get_settings()
    provider_errors = _provider_configuration_errors(settings)
    if provider_errors:
        raise ApiError(
            503,
            "PROVIDERS_NOT_CONFIGURED",
            "; ".join(provider_errors),
            retryable=True,
        )
    session = get_session()
    try:
        analysis = _get_analysis(session, analysis_id)
        if analysis.status in ("PROCESSING", "ASSOCIATING"):
            return {"analysis_id": analysis.id, "status": analysis.status,
                    "note": "already running (idempotent start)"}
        if analysis.status == "COMPLETED":
            return {"analysis_id": analysis.id, "status": analysis.status,
                    "note": "already completed (idempotent start)"}
        videos = session.execute(
            select(Video).where(Video.analysis_id == analysis_id)
        ).scalars().all()
        labels = {v.label for v in videos}
        if {"a", "b"} - labels:
            raise ApiError(409, "MISSING_VIDEOS",
                           f"both videos are required before starting; missing: "
                           f"{sorted({'a', 'b'} - labels)}")
        if analysis.status == "FAILED":
            # A previous run failed. Reset failed videos/stage-runs so the worker
            # can actually make progress — never flip FAILED→PROCESSING with a
            # FAILED video still present (that would strand the analysis).
            _resume_failed_analysis(session, analysis)
            session.commit()
            return {"analysis_id": analysis.id, "status": analysis.status,
                    "note": "resumed from previous failure"}
        analysis.status = "PROCESSING"
        analysis.started_at = datetime.now(timezone.utc)
        analysis.error_code = None
        analysis.error_message = None
        for video in videos:
            if video.stage == "UPLOADED":
                video.progress = 0.0
        session.commit()
        return {"analysis_id": analysis.id, "status": analysis.status}
    finally:
        session.close()


def _video_summary(video: Video) -> dict:
    return {
        "video_id": video.id,
        "label": video.label,
        "original_filename": video.original_filename,
        "media_type": video.media_type,
        "size_bytes": video.size_bytes,
        "sha256": video.sha256,
        "duration_ms": video.duration_ms,
        "width": video.width,
        "height": video.height,
        "fps": video.fps,
        "camera_id": video.camera_id,
        "location": video.location,
        "captured_at": video.captured_at,
        "stage": video.stage,
        "progress": video.progress,
        "error_code": video.error_code,
        "error_message": video.error_message,
    }


@app.get("/api/analyses/{analysis_id}")
def get_analysis(analysis_id: str) -> dict:
    session = get_session()
    try:
        analysis = _get_analysis(session, analysis_id)
        videos = session.execute(
            select(Video).where(Video.analysis_id == analysis_id).order_by(Video.label)
        ).scalars().all()
        return {
            "analysis_id": analysis.id,
            "correlation_id": analysis.correlation_id,
            "status": analysis.status,
            "current_stage": analysis.current_stage,
            "final_status": analysis.final_status,
            "verification_status": analysis.verification_status,
            "error_code": analysis.error_code,
            "error_message": analysis.error_message,
            "created_at": analysis.created_at.isoformat() if analysis.created_at else None,
            "started_at": analysis.started_at.isoformat() if analysis.started_at else None,
            "completed_at": analysis.completed_at.isoformat() if analysis.completed_at else None,
            "videos": [_video_summary(v) for v in videos],
        }
    finally:
        session.close()


@app.get("/api/analyses/{analysis_id}/result")
def get_result(analysis_id: str) -> dict:
    session = get_session()
    try:
        analysis = _get_analysis(session, analysis_id)
        videos = session.execute(
            select(Video).where(Video.analysis_id == analysis_id).order_by(Video.label)
        ).scalars().all()
        observations = {}
        vlm_texts = {}
        for video in videos:
            obs_row = session.execute(
                select(CanonicalObservationRow)
                .where(CanonicalObservationRow.video_id == video.id)
                .order_by(CanonicalObservationRow.created_at.desc())
            ).scalars().first()
            vlm_row = session.execute(
                select(VlmObservation)
                .where(VlmObservation.video_id == video.id)
                .order_by(VlmObservation.created_at.desc())
            ).scalars().first()
            if obs_row:
                observations[video.label] = {
                    "observation_id": obs_row.id,
                    "schema_version": obs_row.schema_version,
                    "payload": obs_row.payload,
                    "provider": obs_row.provider,
                    "model_version": obs_row.model_version,
                    "prompt_version": obs_row.prompt_version,
                    "request_id": obs_row.request_id,
                    "retry_count": obs_row.retry_count,
                    "validation_ok": obs_row.validation_ok,
                    "validation_errors": obs_row.validation_errors,
                    "mocked": obs_row.mocked,
                    "latency_ms": obs_row.latency_ms,
                }
            if vlm_row:
                vlm_texts[video.label] = {
                    "vlm_observation_id": vlm_row.id,
                    "provider": vlm_row.provider,
                    "model_version": vlm_row.model_version,
                    "prompt_version": vlm_row.prompt_version,
                    "raw_text": vlm_row.raw_text,
                    "mocked": vlm_row.mocked,
                    "latency_ms": vlm_row.latency_ms,
                }
        return {
            "analysis_id": analysis.id,
            "status": analysis.status,
            "final_status": analysis.final_status,
            "verification_status": analysis.verification_status,
            "error_code": analysis.error_code,
            "error_message": analysis.error_message,
            "videos": [_video_summary(v) for v in videos],
            "vlm_observations": vlm_texts,
            "canonical_observations": observations,
            "retrieval": analysis.retrieval,
            "association": analysis.association,
            "verification": analysis.verification,
            "latencies": analysis.latencies,
            "provider_snapshot": analysis.provider_snapshot,
            "config_versions": analysis.config_versions,
        }
    finally:
        session.close()


@app.get("/api/analyses/{analysis_id}/candidates")
def get_candidates(analysis_id: str) -> dict:
    session = get_session()
    try:
        analysis = _get_analysis(session, analysis_id)
        return {
            "analysis_id": analysis.id,
            "retrieval": analysis.retrieval,
            "association": analysis.association,
        }
    finally:
        session.close()


def _resume_failed_analysis(session, analysis: Analysis) -> list[dict]:
    """Reset a FAILED analysis for resumption: clear failed videos back to their
    failed stage, delete the failed stage runs (so attempts reset), and set the
    analysis to PROCESSING. Shared by /retry and /start so neither can leave the
    analysis stuck in PROCESSING with an unrecoverable FAILED video."""
    videos = session.execute(
        select(Video).where(Video.analysis_id == analysis.id)
    ).scalars().all()
    resumed: list[dict] = []
    for video in videos:
        if video.stage == "FAILED":
            failed_runs = session.execute(
                select(StageRun)
                .where(
                    StageRun.subject_id == video.id,
                    StageRun.status == "failed",
                )
                .order_by(StageRun.started_at.desc())
            ).scalars().all()
            resume_stage = failed_runs[0].stage if failed_runs else "VALIDATING"
            # Remove every non-completed attempt for the resume stage, including
            # orphaned "running" rows left by a database error.
            for run in session.execute(
                select(StageRun).where(
                    StageRun.subject_id == video.id,
                    StageRun.stage == resume_stage,
                    StageRun.status != "completed",
                )
            ).scalars().all():
                session.delete(run)
            video.stage = resume_stage
            video.progress = 0.0
            video.error_code = None
            video.error_message = None
            resumed.append({"video_id": video.id, "resume_stage": resume_stage})
    for run in session.execute(
        select(StageRun).where(StageRun.subject_id == analysis.id,
                               StageRun.status == "failed")
    ).scalars().all():
        session.delete(run)
    analysis.status = "PROCESSING"
    analysis.error_code = None
    analysis.error_message = None
    analysis.completed_at = None
    return resumed


@app.post("/api/analyses/{analysis_id}/retry")
def retry_analysis(analysis_id: str) -> dict:
    session = get_session()
    try:
        analysis = _get_analysis(session, analysis_id)
        if analysis.status == "FAILED":
            resumed = _resume_failed_analysis(session, analysis)
            session.commit()
            return {"analysis_id": analysis.id, "status": analysis.status,
                    "resumed": resumed}
        if analysis.status == "COMPLETED" and analysis.verification_status in ("unavailable", "failed"):
            for run in session.execute(
                select(StageRun).where(StageRun.subject_id == analysis_id,
                                       StageRun.stage == "VERIFYING")
            ).scalars().all():
                session.delete(run)
            analysis.status = "ASSOCIATING"
            analysis.verification_status = None
            analysis.error_code = None
            analysis.error_message = None
            analysis.completed_at = None
            session.commit()
            return {"analysis_id": analysis.id, "status": analysis.status,
                    "resumed": [{"stage": "VERIFYING"}]}
        raise ApiError(409, "NOTHING_TO_RETRY",
                       f"analysis is {analysis.status} with nothing retryable")
    finally:
        session.close()


# ── videos ───────────────────────────────────────────────────────────────────

@app.get("/api/videos/{video_id}")
def get_video(video_id: str) -> dict:
    session = get_session()
    try:
        video = session.get(Video, video_id)
        if video is None:
            raise ApiError(404, "VIDEO_NOT_FOUND", f"video {video_id} does not exist")
        return _video_summary(video)
    finally:
        session.close()


@app.get("/api/videos/{video_id}/observations")
def get_video_observations(video_id: str) -> dict:
    session = get_session()
    try:
        video = session.get(Video, video_id)
        if video is None:
            raise ApiError(404, "VIDEO_NOT_FOUND", f"video {video_id} does not exist")
        vlm_rows = session.execute(
            select(VlmObservation).where(VlmObservation.video_id == video_id)
            .order_by(VlmObservation.created_at)
        ).scalars().all()
        obs_rows = session.execute(
            select(CanonicalObservationRow)
            .where(CanonicalObservationRow.video_id == video_id)
            .order_by(CanonicalObservationRow.created_at)
        ).scalars().all()
        emb_rows = session.execute(
            select(EmbeddingRow).where(EmbeddingRow.video_id == video_id)
        ).scalars().all()
        return {
            "video_id": video_id,
            "vlm_observations": [
                {
                    "id": r.id, "provider": r.provider, "model_version": r.model_version,
                    "prompt_version": r.prompt_version, "raw_text": r.raw_text,
                    "frame_refs": r.frame_refs, "mocked": r.mocked,
                    "latency_ms": r.latency_ms,
                }
                for r in vlm_rows
            ],
            "canonical_observations": [
                {
                    "id": r.id, "schema_version": r.schema_version, "payload": r.payload,
                    "provider": r.provider, "model_version": r.model_version,
                    "request_id": r.request_id, "retry_count": r.retry_count,
                    "validation_ok": r.validation_ok,
                    "validation_errors": r.validation_errors, "mocked": r.mocked,
                    "latency_ms": r.latency_ms,
                }
                for r in obs_rows
            ],
            "embeddings": [
                {
                    "id": r.id, "provider": r.provider, "model_version": r.model_version,
                    "input_version": r.input_version, "embedding_text": r.embedding_text,
                    "dimension": len(r.vector or []), "mocked": r.mocked,
                    "latency_ms": r.latency_ms,
                }
                for r in emb_rows
            ],
        }
    finally:
        session.close()


@app.get("/api/videos/{video_id}/thumbnail")
def get_thumbnail(video_id: str) -> Response:
    session = get_session()
    try:
        video = session.get(Video, video_id)
        if video is None or not video.thumbnail_key:
            raise ApiError(404, "THUMBNAIL_NOT_FOUND", "no thumbnail available yet")
        storage = get_object_storage(get_settings())
        with storage.open(video.thumbnail_key) as fh:
            data = fh.read()
        return Response(content=data, media_type="image/jpeg")
    finally:
        session.close()


# ── library ────────────────────────────────────────────────────────────────────

def _library_video_summary(video: LibraryVideo) -> dict:
    return {
        "id": video.id,
        "original_filename": video.original_filename,
        "media_type": video.media_type,
        "size_bytes": video.size_bytes,
        "sha256": video.sha256,
        "duration_ms": video.duration_ms,
        "width": video.width,
        "height": video.height,
        "fps": video.fps,
        "camera_id": video.camera_id,
        "location": video.location,
        "captured_at": video.captured_at,
        "stage": video.stage,
        "progress": video.progress,
        "error_code": video.error_code,
        "error_message": video.error_message,
        "created_at": video.created_at.isoformat() if video.created_at else None,
    }


@app.get("/api/library")
def list_library() -> dict:
    session = get_session()
    try:
        videos = session.execute(
            select(LibraryVideo).order_by(LibraryVideo.created_at.desc())
        ).scalars().all()
        return {"videos": [_library_video_summary(v) for v in videos]}
    finally:
        session.close()


@app.post("/api/library/upload", status_code=201)
async def upload_library_video(
    file: UploadFile = File(...),
    camera_id: str | None = Form(default=None),
    location: str | None = Form(default=None),
    captured_at: str | None = Form(default=None),
) -> dict:
    settings = get_settings()
    media_type = file.content_type or ""
    if media_type not in settings.allowed_media_type_list():
        raise ApiError(
            415, "UNSUPPORTED_MEDIA_TYPE",
            f"media type {media_type!r} is not allowed",
        )
    if captured_at:
        try:
            datetime.fromisoformat(captured_at.replace("Z", "+00:00"))
        except ValueError:
            raise ApiError(400, "INVALID_TIMESTAMP",
                           "captured_at must be an ISO-8601 timestamp")

    sha = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > settings.max_upload_bytes:
                tmp.close()
                Path(tmp.name).unlink(missing_ok=True)
                raise ApiError(413, "FILE_TOO_LARGE",
                               f"upload exceeds {settings.max_upload_bytes} bytes")
            sha.update(chunk)
            tmp.write(chunk)
        tmp_path = Path(tmp.name)
    if size == 0:
        tmp_path.unlink(missing_ok=True)
        raise ApiError(400, "EMPTY_FILE", "uploaded file is empty")

    digest = sha.hexdigest()
    storage = get_object_storage(settings)
    ext = _EXTENSION_BY_TYPE.get(media_type, ".bin")
    video_id_suffix = uuid.uuid4().hex
    key = f"library/uploads/{video_id_suffix}{ext}"
    try:
        with open(tmp_path, "rb") as fh:
            uri = storage.save(key, fh)
    finally:
        tmp_path.unlink(missing_ok=True)

    session = get_session()
    try:
        video = LibraryVideo(
            original_filename=Path(file.filename or "upload").name[:500],
            media_type=media_type,
            storage_key=key,
            storage_uri=uri,
            sha256=digest,
            size_bytes=size,
            camera_id=(camera_id or None),
            location=(location or None),
            captured_at=(captured_at or None),
            stage="UPLOADED",
        )
        session.add(video)
        session.commit()
        return {
            "video_id": video.id,
            "stage": video.stage,
            "sha256": digest,
            "size_bytes": size,
        }
    finally:
        session.close()


@app.get("/api/library/{video_id}")
def get_library_video(video_id: str) -> dict:
    session = get_session()
    try:
        video = session.get(LibraryVideo, video_id)
        if video is None:
            raise ApiError(404, "VIDEO_NOT_FOUND", f"library video {video_id} does not exist")
        return _library_video_summary(video)
    finally:
        session.close()


@app.get("/api/library/{video_id}/thumbnail")
def get_library_thumbnail(video_id: str) -> Response:
    session = get_session()
    try:
        video = session.get(LibraryVideo, video_id)
        if video is None or not video.thumbnail_key:
            raise ApiError(404, "THUMBNAIL_NOT_FOUND", "no thumbnail available yet")
        storage = get_object_storage(get_settings())
        with storage.open(video.thumbnail_key) as fh:
            data = fh.read()
        return Response(content=data, media_type="image/jpeg")
    finally:
        session.close()


@app.get("/api/library/{video_id}/matches")
def get_library_matches(video_id: str) -> dict:
    session = get_session()
    try:
        video = session.get(LibraryVideo, video_id)
        if video is None:
            raise ApiError(404, "VIDEO_NOT_FOUND", f"library video {video_id} does not exist")
        matches = session.execute(
            select(LibraryMatch)
            .where(LibraryMatch.query_video_id == video_id)
            .order_by(LibraryMatch.cosine_similarity.desc())
        ).scalars().all()
        results = []
        for m in matches:
            match_video = session.get(LibraryVideo, m.match_video_id)
            results.append({
                "match_id": m.id,
                "match_video": _library_video_summary(match_video) if match_video else None,
                "cosine_similarity": m.cosine_similarity,
                "association_score": m.association_score,
                "verdict": m.verdict,
                "association_detail": m.association_detail,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            })
        return {
            "video_id": video_id,
            "stage": video.stage,
            "matches": results,
        }
    finally:
        session.close()


@app.post("/api/library/rematch")
def rematch_library() -> dict:
    from workers.library_pipeline import rematch_all_library
    from workers.pipeline import PipelineContext
    settings = get_settings()
    try:
        ctx = PipelineContext(settings)
    except Exception as exc:
        raise ApiError(503, "PROVIDERS_NOT_CONFIGURED", str(exc), retryable=True)
    session = get_session()
    try:
        result = rematch_all_library(session, ctx)
        return result
    finally:
        session.close()


# ── demo reset ───────────────────────────────────────────────────────────────

@app.post("/api/demo/reset")
def demo_reset() -> dict:
    session = get_session()
    try:
        for model in (LibraryMatch, LibraryVideo, StageRun, EmbeddingRow,
                      CanonicalObservationRow, VlmObservation, Video, Analysis):
            session.execute(delete(model))
        session.commit()
        storage = get_object_storage(get_settings())
        storage.delete_prefix("analyses")
        storage.delete_prefix("library")
        storage.delete_prefix("readiness")
        return {"reset": True}
    finally:
        session.close()


@app.get("/ui")
def serve_ui():
    import os
    repo_root = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent.parent))
    html_path = repo_root / "copy_UI.html"
    if not html_path.exists():
        return HTMLResponse(f"<h1>copy_UI.html not found at {html_path}</h1>", status_code=404)
    return FileResponse(html_path, media_type="text/html")


def main() -> None:
    import uvicorn

    settings = get_settings()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run("apps.api.main:app", host=settings.api_host, port=settings.api_port,
                reload=False)


if __name__ == "__main__":
    main()
