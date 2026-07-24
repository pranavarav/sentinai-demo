"""Real GPU providers backed by Modal HTTP endpoints.

Contracts match the services in ``modal_services/``:

  VLM       POST {url}/observe   {"frames_b64": [...], "prompt": str, "metadata": {...}}
                                 → {"text": str, "model": str}
  Embedding POST {url}/embed     {"texts": [str]}
                                 → {"embeddings": [[float]], "model": str}
  Reasoner  POST {url}/verify    {"system": str, "prompt": str, "schema": {...}}
                                 → {"text": str, "model": str}

All requests use bounded retries with exponential backoff for transport/5xx
errors. These providers never receive raw video files — only sampled frames
(VLM), canonical text (embedding), or structured evidence JSON (reasoner).
"""
from __future__ import annotations

import base64
import json
import time

import httpx

from packages.association.engine import AssociationResult
from packages.schemas.canonical import CanonicalObservation
from packages.schemas.verification import (
    VerificationResult,
    verification_output_schema,
)
from packages.settings import Settings

from .base import (
    EmbeddingResult,
    MalformedModelOutput,
    ProviderError,
    ProviderTimeout,
    ProviderUnavailable,
    VLMRequest,
    VLMResult,
)
from .embedding_text import EMBEDDING_INPUT_VERSION
from .prompts import (
    VERIFIER_PROMPT_VERSION,
    VERIFIER_SYSTEM_PROMPT,
    VLM_OBSERVATION_PROMPT,
    VLM_PROMPT_VERSION,
    build_verifier_user_prompt,
)


def _post_json(url: str, payload: dict, timeout: float, retries: int = 2) -> dict:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = httpx.post(url, json=payload, timeout=timeout)
        except httpx.TimeoutException as exc:
            last = ProviderTimeout(f"timeout calling {url}: {exc}")
        except httpx.HTTPError as exc:
            last = ProviderUnavailable(f"transport error calling {url}: {exc}")
        else:
            if resp.status_code >= 500:
                last = ProviderUnavailable(f"{url} returned {resp.status_code}")
            elif resp.status_code >= 400:
                raise ProviderError(
                    f"{url} rejected the request ({resp.status_code}): {resp.text[:500]}"
                )
            else:
                return resp.json()
        if attempt < retries:
            time.sleep(min(2.0**attempt, 8.0))
    assert last is not None
    raise last


class ModalVLMProvider:
    name = "modal"

    def __init__(self, settings: Settings):
        if not settings.vlm_modal_url:
            raise ProviderError("VLM_MODAL_URL is not configured", retryable=False)
        self._url = settings.vlm_modal_url.rstrip("/")
        self._timeout = settings.vlm_timeout_seconds
        self._model = settings.vlm_model

    def observe(self, request: VLMRequest) -> VLMResult:
        started = time.monotonic()
        payload = {
            "frames_b64": [base64.b64encode(f).decode() for f in request.frames_jpeg],
            "prompt": VLM_OBSERVATION_PROMPT,
            "metadata": {
                "camera_id": request.camera_id,
                "location": request.location,
                "captured_at": request.captured_at,
                "duration_ms": request.duration_ms,
            },
        }
        data = _post_json(f"{self._url}/observe", payload, self._timeout)
        text = (data.get("text") or "").strip()
        if not text:
            raise MalformedModelOutput("VLM returned an empty observation")
        return VLMResult(
            text=text,
            provider=self.name,
            model_version=data.get("model", self._model),
            prompt_version=VLM_PROMPT_VERSION,
            frame_refs=request.frame_refs,
            mocked=False,
            latency_ms=int((time.monotonic() - started) * 1000),
        )


class ModalEmbeddingProvider:
    name = "modal"

    def __init__(self, settings: Settings):
        if not settings.embedding_modal_url:
            raise ProviderError("EMBEDDING_MODAL_URL is not configured", retryable=False)
        self._url = settings.embedding_modal_url.rstrip("/")
        self._timeout = settings.embedding_timeout_seconds
        self._model = settings.embedding_model
        self._dimension = settings.embedding_dimension

    def embed(self, text: str) -> EmbeddingResult:
        started = time.monotonic()
        data = _post_json(f"{self._url}/embed", {"texts": [text]}, self._timeout)
        vectors = data.get("embeddings") or []
        if not vectors or len(vectors[0]) != self._dimension:
            raise MalformedModelOutput(
                f"embedding service returned unexpected shape (expected dim {self._dimension})"
            )
        return EmbeddingResult(
            vector=[float(v) for v in vectors[0]],
            provider=self.name,
            model_version=data.get("model", self._model),
            input_version=EMBEDDING_INPUT_VERSION,
            mocked=False,
            latency_ms=int((time.monotonic() - started) * 1000),
        )


class ModalReasoningProvider:
    name = "modal"

    def __init__(self, settings: Settings):
        if not settings.reasoning_modal_url:
            raise ProviderError("REASONING_MODAL_URL is not configured", retryable=False)
        self._url = settings.reasoning_modal_url.rstrip("/")
        self._timeout = settings.reasoning_timeout_seconds
        self._model = settings.reasoning_model

    def verify(
        self,
        obs_a: CanonicalObservation,
        obs_b: CanonicalObservation,
        association: AssociationResult,
        thresholds: dict,
    ) -> VerificationResult:
        payload = {
            "observation_a": obs_a.model_dump(),
            "observation_b": obs_b.model_dump(),
            "deterministic_association": association.model_dump(),
            "thresholds": thresholds,
        }
        request = {
            "system": VERIFIER_SYSTEM_PROMPT,
            "prompt": build_verifier_user_prompt(payload),
            "schema": verification_output_schema(),
        }
        data = _post_json(f"{self._url}/verify", request, self._timeout)
        text = data.get("text") or ""
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise MalformedModelOutput(f"verifier returned invalid JSON: {exc}")
        result = VerificationResult(
            **parsed,
            provider=self.name,
            model_version=data.get("model", self._model),
            mocked=False,
        )
        return result


__all__ = [
    "ModalVLMProvider",
    "ModalEmbeddingProvider",
    "ModalReasoningProvider",
    "VERIFIER_PROMPT_VERSION",
]
