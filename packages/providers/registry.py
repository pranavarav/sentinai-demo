"""Provider factories driven entirely by configuration."""
from __future__ import annotations

from packages.schemas.vocabulary import get_vocabulary
from packages.settings import Settings

from .base import CanonicalizerProvider, EmbeddingProvider, ReasoningProvider, VLMProvider
from .storage import LocalObjectStorage, ObjectStorage, S3ObjectStorage


def get_vlm_provider(settings: Settings) -> VLMProvider:
    if settings.vlm_provider == "mock":
        from .vlm_mock import MockVLMProvider

        return MockVLMProvider(str(settings.resolve_path(settings.seed_scenarios_path)))
    if settings.vlm_provider == "modal":
        from .modal_providers import ModalVLMProvider

        return ModalVLMProvider(settings)
    if settings.vlm_provider == "parent_cosmos":
        from .parent_compat import ParentCosmosVLMProvider

        return ParentCosmosVLMProvider(settings)
    raise ValueError(f"unknown VLM_PROVIDER {settings.vlm_provider!r}")


def get_canonicalizer_provider(settings: Settings) -> CanonicalizerProvider:
    vocab = get_vocabulary(str(settings.resolve_path(settings.vocabulary_path)))
    if settings.canonicalizer_provider == "mock":
        from .canonicalizer_mock import MockCanonicalizerProvider

        return MockCanonicalizerProvider(vocab)
    if settings.canonicalizer_provider == "claude":
        from .canonicalizer_claude import ClaudeCanonicalizerProvider

        return ClaudeCanonicalizerProvider(settings, vocab)
    raise ValueError(f"unknown CANONICALIZER_PROVIDER {settings.canonicalizer_provider!r}")


def get_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "mock":
        from .embedding_mock import MockEmbeddingProvider

        return MockEmbeddingProvider(settings.embedding_dimension)
    if settings.embedding_provider == "modal":
        from .modal_providers import ModalEmbeddingProvider

        return ModalEmbeddingProvider(settings)
    if settings.embedding_provider == "openai_embedding":
        from .parent_compat import OpenAIEmbeddingProvider

        return OpenAIEmbeddingProvider(settings)
    raise ValueError(f"unknown EMBEDDING_PROVIDER {settings.embedding_provider!r}")


def get_reasoning_provider(settings: Settings) -> ReasoningProvider:
    if settings.reasoning_provider == "mock":
        from .reasoner_mock import MockReasoningProvider

        return MockReasoningProvider()
    if settings.reasoning_provider == "modal":
        from .modal_providers import ModalReasoningProvider

        return ModalReasoningProvider(settings)
    if settings.reasoning_provider == "parent_cosmos":
        from .parent_compat import ParentCosmosReasoningProvider

        return ParentCosmosReasoningProvider(settings)
    raise ValueError(f"unknown REASONING_PROVIDER {settings.reasoning_provider!r}")


def get_object_storage(settings: Settings) -> ObjectStorage:
    if settings.object_storage_backend == "local":
        return LocalObjectStorage(settings.resolve_path(settings.object_storage_root))
    if settings.object_storage_backend == "s3":
        return S3ObjectStorage(
            bucket=settings.s3_bucket,
            endpoint_url=settings.s3_endpoint_url or None,
            access_key_id=settings.s3_access_key_id or None,
            secret_access_key=settings.s3_secret_access_key or None,
        )
    raise ValueError(f"unknown OBJECT_STORAGE_BACKEND {settings.object_storage_backend!r}")


def provider_status(settings: Settings) -> dict:
    """Provider/model/config version summary for the API and UI."""
    mock_mode = all(
        p == "mock"
        for p in (
            settings.vlm_provider,
            settings.canonicalizer_provider,
            settings.embedding_provider,
            settings.reasoning_provider,
        )
    )
    return {
        "mode": "mock" if mock_mode else "mixed/real",
        "vlm": {
            "provider": settings.vlm_provider,
            "model": (
                "mock-vlm/deterministic-1"
                if settings.vlm_provider == "mock"
                else settings.reasoning_model
                if settings.vlm_provider == "parent_cosmos"
                else settings.vlm_model
            ),
            "endpoint_configured": bool(
                settings.vlm_modal_url
                if settings.vlm_provider == "modal"
                else settings.modal_cosmos_reasoner_url
            ),
        },
        "canonicalizer": {
            "provider": settings.canonicalizer_provider,
            "model": "mock-canonicalizer/deterministic-1"
            if settings.canonicalizer_provider == "mock"
            else settings.canonicalizer_model,
            "api_key_configured": bool(
                settings.anthropic_api_key
                or (
                    (settings.aws_access_key_id or settings.anthropic_aws_api_key)
                    and settings.aws_secret_access_key
                )
            ),
            "credential_mode": (
                "aws"
                if (
                    (settings.aws_access_key_id or settings.anthropic_aws_api_key)
                    and settings.aws_secret_access_key
                )
                else "direct"
                if settings.anthropic_api_key
                else "missing"
            ),
        },
        "embedding": {
            "provider": settings.embedding_provider,
            "model": "mock-embedding/hashed-bow-1"
            if settings.embedding_provider == "mock"
            else settings.embedding_model,
            "dimension": settings.embedding_dimension,
            "endpoint_configured": bool(
                settings.embedding_modal_url
                if settings.embedding_provider == "modal"
                else settings.nvidia_nim_embedding_url
            ),
        },
        "reasoning": {
            "provider": settings.reasoning_provider,
            "model": "mock-verifier/deterministic-1"
            if settings.reasoning_provider == "mock"
            else settings.reasoning_model,
            "endpoint_configured": bool(
                settings.reasoning_modal_url
                if settings.reasoning_provider == "modal"
                else settings.modal_cosmos_reasoner_url
            ),
        },
    }
