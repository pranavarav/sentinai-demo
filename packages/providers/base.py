"""Provider interfaces and shared result/error types.

Every model integration sits behind one of these interfaces so Modal or Claude
can be replaced without touching the Event Association Engine or the pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from packages.association.engine import AssociationResult
from packages.schemas.canonical import CanonicalObservation
from packages.schemas.verification import VerificationResult


# ── errors ───────────────────────────────────────────────────────────────────

class ProviderError(RuntimeError):
    """Base provider failure. ``retryable`` drives bounded-retry behavior."""

    def __init__(self, message: str, *, retryable: bool = False, category: str = "provider_error"):
        super().__init__(message)
        self.retryable = retryable
        self.category = category


class ProviderTimeout(ProviderError):
    def __init__(self, message: str):
        super().__init__(message, retryable=True, category="timeout")


class ProviderUnavailable(ProviderError):
    def __init__(self, message: str):
        super().__init__(message, retryable=True, category="unavailable")


class CanonicalizationRefusal(ProviderError):
    """The canonicalizer model refused the request (never retried verbatim)."""

    def __init__(self, message: str):
        super().__init__(message, retryable=False, category="refusal")


class CanonicalizationTruncated(ProviderError):
    """Output hit the token limit (recoverable: retried with a larger budget)."""

    def __init__(self, message: str):
        super().__init__(message, retryable=True, category="truncated")


class MalformedModelOutput(ProviderError):
    """The model returned output that failed parsing/validation."""

    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(message, retryable=retryable, category="malformed_output")


# ── VLM ──────────────────────────────────────────────────────────────────────

@dataclass
class VLMRequest:
    video_id: str
    filename: str
    video_sha256: str
    frames_jpeg: list[bytes]
    frame_refs: list[str]
    duration_ms: int
    camera_id: str | None = None
    location: str | None = None
    captured_at: str | None = None


@dataclass
class VLMResult:
    text: str
    provider: str
    model_version: str
    prompt_version: str
    frame_refs: list[str] = field(default_factory=list)
    mocked: bool = False
    latency_ms: int = 0


class VLMProvider(Protocol):
    name: str

    def observe(self, request: VLMRequest) -> VLMResult: ...


# ── Canonicalizer ────────────────────────────────────────────────────────────

@dataclass
class CanonicalizationContext:
    observation_id: str
    video_id: str
    source_name: str
    camera_id: str | None
    location: str | None
    observed_at: str | None
    clip_start_ms: int
    clip_end_ms: int
    frame_refs: list[str]
    vlm_provider: str
    vlm_model: str
    vlm_prompt_version: str
    vlm_observation_id: str | None = None


@dataclass
class CanonicalizationMeta:
    provider: str
    model_version: str
    prompt_version: str
    request_id: str | None = None
    retry_count: int = 0
    latency_ms: int = 0
    mocked: bool = False


class CanonicalizerProvider(Protocol):
    name: str

    def canonicalize(
        self,
        vlm_text: str,
        ctx: CanonicalizationContext,
        repair_errors: list[str] | None = None,
    ) -> tuple[dict, CanonicalizationMeta]:
        """Return the model-generated portion of the canonical observation
        (see ``claude_output_schema``) plus call metadata. The application
        composes/validates the full CanonicalObservation."""
        ...


# ── Embedding ────────────────────────────────────────────────────────────────

@dataclass
class EmbeddingResult:
    vector: list[float]
    provider: str
    model_version: str
    input_version: str
    mocked: bool = False
    latency_ms: int = 0


class EmbeddingProvider(Protocol):
    name: str

    def embed(self, text: str) -> EmbeddingResult: ...


# ── Reasoning / verification ─────────────────────────────────────────────────

class ReasoningProvider(Protocol):
    name: str

    def verify(
        self,
        obs_a: CanonicalObservation,
        obs_b: CanonicalObservation,
        association: AssociationResult,
        thresholds: dict,
    ) -> VerificationResult: ...
