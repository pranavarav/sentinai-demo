"""SQLAlchemy models.

PostgreSQL 16 (+pgvector) is the production store; SQLite is supported for the
zero-dependency local demo and tests. Embedding vectors are stored as JSON for
portability; on PostgreSQL the migration additionally provisions the pgvector
extension and a `vector(N)` column that the pipeline populates for ANN search.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

LIBRARY_VIDEO_STAGES = (
    "UPLOADED",
    "VALIDATING",
    "SAMPLING",
    "VLM_ANALYSIS",
    "CANONICALIZING",
    "EMBEDDING",
    "READY",
    "FAILED",
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


class Base(DeclarativeBase):
    pass


# ── analysis job ─────────────────────────────────────────────────────────────

ANALYSIS_STATUSES = (
    "AWAITING_UPLOADS",  # created; waiting for video A and/or B
    "READY",             # both videos uploaded; not yet started
    "PROCESSING",        # per-video pipeline running
    "ASSOCIATING",       # retrieval / scoring / verification running
    "COMPLETED",
    "FAILED",
)

VIDEO_STAGES = (
    "UPLOADED",
    "VALIDATING",
    "SAMPLING",
    "VLM_ANALYSIS",
    "CANONICALIZING",
    "EMBEDDING",
    "READY",
    "FAILED",
)

ANALYSIS_STAGES = ("RETRIEVING", "SCORING", "VERIFYING")


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("ana"))
    correlation_id: Mapped[str] = mapped_column(String(64), default=lambda: uuid.uuid4().hex)
    status: Mapped[str] = mapped_column(String(32), default="AWAITING_UPLOADS")
    current_stage: Mapped[str | None] = mapped_column(String(32), nullable=True)
    final_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    verification_status: Mapped[str | None] = mapped_column(String(32), nullable=True)  # ok|unavailable|failed
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    retrieval: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    association: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    verification: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    latencies: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    provider_snapshot: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    config_versions: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(nullable=True)

    videos: Mapped[list["Video"]] = relationship(back_populates="analysis")


class Video(Base):
    __tablename__ = "videos"
    __table_args__ = (UniqueConstraint("analysis_id", "label", name="uq_video_analysis_label"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("vid"))
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id"))
    label: Mapped[str] = mapped_column(String(1))  # 'a' | 'b'

    original_filename: Mapped[str] = mapped_column(String(512))
    media_type: Mapped[str] = mapped_column(String(128))
    storage_key: Mapped[str] = mapped_column(String(512))
    storage_uri: Mapped[str] = mapped_column(String(1024))
    thumbnail_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)

    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)

    camera_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    location: Mapped[str | None] = mapped_column(String(256), nullable=True)
    captured_at: Mapped[str | None] = mapped_column(String(64), nullable=True)  # ISO-8601

    stage: Mapped[str] = mapped_column(String(32), default="UPLOADED")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)

    analysis: Mapped[Analysis] = relationship(back_populates="videos")


class VlmObservation(Base):
    __tablename__ = "vlm_observations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("vlm"))
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"))
    provider: Mapped[str] = mapped_column(String(32))
    model_version: Mapped[str] = mapped_column(String(128))
    prompt_version: Mapped[str] = mapped_column(String(64))
    raw_text: Mapped[str] = mapped_column(Text)
    frame_refs: Mapped[list | None] = mapped_column(JSON, nullable=True)
    mocked: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class CanonicalObservationRow(Base):
    __tablename__ = "canonical_observations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("obs"))
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"))
    vlm_observation_id: Mapped[str] = mapped_column(ForeignKey("vlm_observations.id"))
    schema_version: Mapped[str] = mapped_column(String(16))
    payload: Mapped[dict] = mapped_column(JSON)
    provider: Mapped[str] = mapped_column(String(32))
    model_version: Mapped[str] = mapped_column(String(128))
    prompt_version: Mapped[str] = mapped_column(String(64))
    request_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    validation_ok: Mapped[bool] = mapped_column(Boolean, default=True)
    validation_errors: Mapped[list | None] = mapped_column(JSON, nullable=True)
    mocked: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class EmbeddingRow(Base):
    __tablename__ = "embeddings"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("emb"))
    canonical_observation_id: Mapped[str] = mapped_column(ForeignKey("canonical_observations.id"))
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"))
    provider: Mapped[str] = mapped_column(String(32))
    model_version: Mapped[str] = mapped_column(String(128))
    input_version: Mapped[str] = mapped_column(String(16))
    embedding_text: Mapped[str] = mapped_column(Text)
    vector: Mapped[list] = mapped_column(JSON)
    mocked: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class StageRun(Base):
    __tablename__ = "stage_runs"
    __table_args__ = (UniqueConstraint("idempotency_key", name="uq_stage_idempotency"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("stg"))
    correlation_id: Mapped[str] = mapped_column(String(64))
    subject_type: Mapped[str] = mapped_column(String(16))  # 'video' | 'analysis'
    subject_id: Mapped[str] = mapped_column(String(64))
    stage: Mapped[str] = mapped_column(String(32))
    attempt: Mapped[int] = mapped_column(Integer, default=1)
    idempotency_key: Mapped[str] = mapped_column(String(256))
    status: Mapped[str] = mapped_column(String(16), default="running")  # running|completed|failed
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)


# ── library ────────────────────────────────────────────────────────────────────

class LibraryVideo(Base):
    __tablename__ = "library_videos"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("lib"))
    original_filename: Mapped[str] = mapped_column(String(512))
    media_type: Mapped[str] = mapped_column(String(128))
    storage_key: Mapped[str] = mapped_column(String(512))
    storage_uri: Mapped[str] = mapped_column(String(1024))
    thumbnail_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)

    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)

    camera_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    location: Mapped[str | None] = mapped_column(String(256), nullable=True)
    captured_at: Mapped[str | None] = mapped_column(String(64), nullable=True)

    stage: Mapped[str] = mapped_column(String(32), default="UPLOADED")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    # VLM output (persisted between pipeline stages)
    vlm_raw_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    vlm_provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    vlm_model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    vlm_prompt_version: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Denormalized embedding for fast cosine search (avoids joins)
    embedding_vector: Mapped[list | None] = mapped_column(JSON, nullable=True)
    embedding_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    canonical_payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class LibraryMatch(Base):
    __tablename__ = "library_matches"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("mtc"))
    query_video_id: Mapped[str] = mapped_column(ForeignKey("library_videos.id"))
    match_video_id: Mapped[str] = mapped_column(ForeignKey("library_videos.id"))
    cosine_similarity: Mapped[float] = mapped_column(Float)
    association_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    verdict: Mapped[str | None] = mapped_column(String(32), nullable=True)
    association_detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
