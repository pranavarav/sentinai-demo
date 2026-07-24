"""Initial schema: analyses, videos, observations, embeddings, stage runs.

On PostgreSQL this migration also enables the pgvector extension and adds a
native vector column + HNSW index on embeddings for ANN retrieval at scale.
On SQLite (local zero-dependency mode) vectors live in the portable JSON column.

Revision ID: 0001
Revises:
Create Date: 2026-07-24
"""
from alembic import op
import sqlalchemy as sa

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()

    op.create_table(
        "analyses",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("correlation_id", sa.String(64), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("current_stage", sa.String(32), nullable=True),
        sa.Column("final_status", sa.String(32), nullable=True),
        sa.Column("verification_status", sa.String(32), nullable=True),
        sa.Column("error_code", sa.String(64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("retrieval", sa.JSON(), nullable=True),
        sa.Column("association", sa.JSON(), nullable=True),
        sa.Column("verification", sa.JSON(), nullable=True),
        sa.Column("latencies", sa.JSON(), nullable=True),
        sa.Column("provider_snapshot", sa.JSON(), nullable=True),
        sa.Column("config_versions", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
    )

    op.create_table(
        "videos",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("analysis_id", sa.String(64), sa.ForeignKey("analyses.id"), nullable=False),
        sa.Column("label", sa.String(1), nullable=False),
        sa.Column("original_filename", sa.String(512), nullable=False),
        sa.Column("media_type", sa.String(128), nullable=False),
        sa.Column("storage_key", sa.String(512), nullable=False),
        sa.Column("storage_uri", sa.String(1024), nullable=False),
        sa.Column("thumbnail_key", sa.String(512), nullable=True),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("width", sa.Integer(), nullable=True),
        sa.Column("height", sa.Integer(), nullable=True),
        sa.Column("fps", sa.Float(), nullable=True),
        sa.Column("camera_id", sa.String(128), nullable=True),
        sa.Column("location", sa.String(256), nullable=True),
        sa.Column("captured_at", sa.String(64), nullable=True),
        sa.Column("stage", sa.String(32), nullable=False),
        sa.Column("progress", sa.Float(), nullable=False),
        sa.Column("error_code", sa.String(64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("analysis_id", "label", name="uq_video_analysis_label"),
    )

    op.create_table(
        "vlm_observations",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("video_id", sa.String(64), sa.ForeignKey("videos.id"), nullable=False),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("model_version", sa.String(128), nullable=False),
        sa.Column("prompt_version", sa.String(64), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("frame_refs", sa.JSON(), nullable=True),
        sa.Column("mocked", sa.Boolean(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )

    op.create_table(
        "canonical_observations",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("video_id", sa.String(64), sa.ForeignKey("videos.id"), nullable=False),
        sa.Column("vlm_observation_id", sa.String(64),
                  sa.ForeignKey("vlm_observations.id"), nullable=False),
        sa.Column("schema_version", sa.String(16), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("model_version", sa.String(128), nullable=False),
        sa.Column("prompt_version", sa.String(64), nullable=False),
        sa.Column("request_id", sa.String(128), nullable=True),
        sa.Column("retry_count", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("validation_ok", sa.Boolean(), nullable=False),
        sa.Column("validation_errors", sa.JSON(), nullable=True),
        sa.Column("mocked", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )

    op.create_table(
        "embeddings",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("canonical_observation_id", sa.String(64),
                  sa.ForeignKey("canonical_observations.id"), nullable=False),
        sa.Column("video_id", sa.String(64), sa.ForeignKey("videos.id"), nullable=False),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("model_version", sa.String(128), nullable=False),
        sa.Column("input_version", sa.String(16), nullable=False),
        sa.Column("embedding_text", sa.Text(), nullable=False),
        sa.Column("vector", sa.JSON(), nullable=False),
        sa.Column("mocked", sa.Boolean(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )

    op.create_table(
        "stage_runs",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("correlation_id", sa.String(64), nullable=False),
        sa.Column("subject_type", sa.String(16), nullable=False),
        sa.Column("subject_id", sa.String(64), nullable=False),
        sa.Column("stage", sa.String(32), nullable=False),
        sa.Column("attempt", sa.Integer(), nullable=False),
        sa.Column("idempotency_key", sa.String(256), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("error_code", sa.String(64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(), nullable=False),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.UniqueConstraint("idempotency_key", name="uq_stage_idempotency"),
    )
    op.create_index("ix_stage_runs_subject", "stage_runs", ["subject_id", "stage"])
    op.create_index("ix_videos_analysis", "videos", ["analysis_id"])

    if bind.dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")
        op.execute("ALTER TABLE embeddings ADD COLUMN vector_pg vector(1024)")
        op.execute(
            "CREATE INDEX embeddings_vector_hnsw ON embeddings "
            "USING hnsw (vector_pg vector_cosine_ops)"
        )


def downgrade() -> None:
    op.drop_table("stage_runs")
    op.drop_table("embeddings")
    op.drop_table("canonical_observations")
    op.drop_table("vlm_observations")
    op.drop_table("videos")
    op.drop_table("analyses")
