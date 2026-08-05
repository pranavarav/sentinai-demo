"""Application settings.

Every model, endpoint, timeout and policy choice is configurable through
environment variables (see .env.example). Nothing model-specific is hardcoded
into domain code.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# A provider left as "auto" resolves from MODEL_MODE; an explicit value wins.
_REAL_DEFAULTS = {
    "vlm_provider": "modal",
    "canonicalizer_provider": "claude",
    "embedding_provider": "modal",
    "reasoning_provider": "modal",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    app_env: str = Field(
        default="development",
        validation_alias=AliasChoices("APP_ENV", "NODE_ENV"),
    )
    api_host: str = "127.0.0.1"
    # Deliberately do not alias the parent project's generic PORT=3000 here:
    # the demo web dev server proxies to 8000. API_PORT remains an explicit
    # demo-only override when a different port is desired.
    api_port: int = 8000

    # Single convenience switch: "mock" (default, all deterministic mock
    # providers) or "real" (flip every provider to its real counterpart unless
    # an individual *_PROVIDER var overrides it).
    model_mode: str = "auto"
    # Parent Sentinai compatibility: MODEL_PROVIDER=modal/nim means "real".
    model_provider: str = ""

    # Providers. "auto" resolves from MODEL_MODE (mock → mock, real → real
    # counterpart). Any explicit value (mock/modal/claude) always wins.
    vlm_provider: str = "auto"
    canonicalizer_provider: str = "auto"
    embedding_provider: str = "auto"
    reasoning_provider: str = "auto"

    # Claude canonicalizer
    canonicalizer_model: str = "claude-haiku-4-5"
    anthropic_api_key: str = ""
    anthropic_aws_api_key: str = ""
    anthropic_aws_workspace_id: str = ""
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_default_region: str = "us-east-1"
    canonicalizer_timeout_seconds: float = 30.0
    canonicalizer_max_retries: int = 2
    canonicalizer_max_tokens: int = 4096

    # Modal endpoints
    vlm_modal_url: str = ""
    vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct"
    vlm_timeout_seconds: float = 180.0
    embedding_modal_url: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_dimension: int = 1024
    embedding_timeout_seconds: float = 60.0
    reasoning_modal_url: str = ""
    reasoning_model: str = "nvidia/Cosmos-Reason2-8B"
    reasoning_timeout_seconds: float = 120.0

    # Parent Sentinai endpoint names/contracts.
    modal_api_key: str = ""
    modal_cosmos_reasoner_url: str = ""
    modal_timeout: int = 300_000
    modal_vlm_timeout: int = 600_000
    modal_cosmos_reasoner_timeout: int = 900_000
    nvidia_api_key: str = ""
    nvidia_nim_embedding_url: str = ""
    nvidia_nim_embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"

    # Database
    database_url: str = "sqlite:///./data/sentinai_demo.db"

    # Object storage
    object_storage_backend: str = "local"
    object_storage_root: str = "./data/media"
    s3_endpoint_url: str = ""
    s3_bucket: str = "sentinai-media"
    s3_access_key_id: str = ""
    s3_secret_access_key: str = ""

    # Upload validation
    max_upload_bytes: int = 262_144_000
    max_video_duration_seconds: float = 120.0
    allowed_media_types: str = (
        "video/mp4,video/quicktime,video/x-matroska,video/webm,video/x-msvideo"
    )

    # Sampling
    frame_sample_count: int = 8
    frame_max_dimension: int = 768

    # Worker
    inline_worker: bool = True
    worker_poll_seconds: float = 0.5
    stage_max_attempts: int = 3
    stage_retry_backoff_seconds: float = 1.0

    # Versioned config files
    vocabulary_path: str = "config/vocabulary.v1.yaml"
    association_config_path: str = "config/association.v2-recon.yaml"
    seed_scenarios_path: str = "config/seed_scenarios.v1.yaml"

    redis_url: str = "redis://localhost:6379/0"

    @model_validator(mode="after")
    def _resolve_providers(self) -> "Settings":
        mode = self.model_mode.lower().strip()
        if mode == "auto":
            mode = "real" if self.model_provider.lower().strip() in ("modal", "nim") else "mock"
        if mode not in ("mock", "real"):
            raise ValueError("MODEL_MODE must be mock, real, or auto")
        self.model_mode = mode
        real = mode == "real"
        for field, real_value in _REAL_DEFAULTS.items():
            if getattr(self, field) == "auto":
                resolved = real_value if real else "mock"
                if real and field in ("vlm_provider", "reasoning_provider"):
                    if self.modal_cosmos_reasoner_url:
                        resolved = "parent_cosmos"
                if real and field == "embedding_provider" and self.nvidia_nim_embedding_url:
                    resolved = "openai_embedding"
                setattr(self, field, resolved)

        fields_set = self.model_fields_set
        if "vlm_timeout_seconds" not in fields_set and self.modal_vlm_timeout:
            self.vlm_timeout_seconds = self.modal_vlm_timeout / 1000.0
        if "embedding_timeout_seconds" not in fields_set and self.modal_timeout:
            self.embedding_timeout_seconds = self.modal_timeout / 1000.0
        if "reasoning_timeout_seconds" not in fields_set and self.modal_cosmos_reasoner_timeout:
            self.reasoning_timeout_seconds = self.modal_cosmos_reasoner_timeout / 1000.0
        if "embedding_model" not in fields_set and self.nvidia_nim_embedding_url:
            self.embedding_model = self.nvidia_nim_embedding_model
        if (
            "canonicalizer_model" not in fields_set
            and (self.aws_access_key_id or self.anthropic_aws_api_key)
            and self.aws_secret_access_key
        ):
            self.canonicalizer_model = "claude-sonnet-4-6"
        return self

    def allowed_media_type_list(self) -> list[str]:
        return [t.strip() for t in self.allowed_media_types.split(",") if t.strip()]

    def resolve_path(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Used by tests to re-read the environment."""
    get_settings.cache_clear()
