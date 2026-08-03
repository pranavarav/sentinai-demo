"""Adapters for the parent Sentinai project's deployed service contracts.

These endpoints predate the demo's JSON ASGI services:

* Cosmos accepts a pickled request at one Modal URL and returns a pickled dict.
* Qwen embeddings expose the OpenAI-compatible ``/v1/embeddings`` API.

Only explicitly configured endpoints are used. Pickle responses are decoded with
a restricted unpickler that rejects global/class loading.
"""
from __future__ import annotations

import base64
import io
import json
import pickle
import time

import httpx

from packages.association.engine import AssociationResult
from packages.schemas.canonical import CanonicalObservation
from packages.schemas.verification import VerificationResult, verification_output_schema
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
    VERIFIER_SYSTEM_PROMPT,
    VLM_OBSERVATION_PROMPT,
    VLM_PROMPT_VERSION,
    build_verifier_user_prompt,
)


class _PrimitiveOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(
            f"pickle response attempted to load forbidden global {module}.{name}"
        )


def _safe_pickle_loads(payload: bytes) -> dict:
    try:
        value = _PrimitiveOnlyUnpickler(io.BytesIO(payload)).load()
    except Exception as exc:
        raise MalformedModelOutput(f"Cosmos returned an invalid pickle response: {exc}") from exc
    if not isinstance(value, dict):
        raise MalformedModelOutput("Cosmos response was not a dictionary")
    return value


def _post_pickle(
    url: str,
    payload: dict,
    timeout: float,
    api_key: str = "",
    retries: int = 2,
) -> dict:
    headers = {"Content-Type": "application/octet-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = httpx.post(url, content=body, headers=headers, timeout=timeout)
        except httpx.TimeoutException as exc:
            last = ProviderTimeout(f"timeout calling parent Cosmos endpoint: {exc}")
        except httpx.HTTPError as exc:
            last = ProviderUnavailable(f"transport error calling parent Cosmos endpoint: {exc}")
        else:
            if response.status_code >= 500:
                last = ProviderUnavailable(
                    f"parent Cosmos endpoint returned {response.status_code}"
                )
            elif response.status_code >= 400:
                raise ProviderError(
                    f"parent Cosmos endpoint rejected the request "
                    f"({response.status_code}): {response.text[:500]}"
                )
            else:
                result = _safe_pickle_loads(response.content)
                if result.get("success") is False:
                    raise ProviderError(
                        f"parent Cosmos inference failed: {result.get('error', 'unknown error')}",
                        retryable=True,
                    )
                return result
        if attempt < retries:
            time.sleep(min(2.0**attempt, 8.0))
    assert last is not None
    raise last


def _extract_json_object(text: str) -> dict:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        parts = cleaned.split("```")
        cleaned = parts[1] if len(parts) > 1 else cleaned
        if cleaned.lstrip().startswith("json"):
            cleaned = cleaned.lstrip()[4:]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise MalformedModelOutput(f"Cosmos returned invalid verification JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise MalformedModelOutput("Cosmos verification output was not a JSON object")
    return value


class ParentCosmosVLMProvider:
    """Use the parent's frame-based Cosmos endpoint as this demo's visual observer."""

    name = "parent_cosmos"

    def __init__(self, settings: Settings):
        if not settings.modal_cosmos_reasoner_url:
            raise ProviderError(
                "MODAL_COSMOS_REASONER_URL is not configured", retryable=False
            )
        self._url = settings.modal_cosmos_reasoner_url.strip()
        self._timeout = settings.vlm_timeout_seconds
        self._api_key = settings.modal_api_key
        self._model = settings.reasoning_model

    def observe(self, request: VLMRequest) -> VLMResult:
        started = time.monotonic()
        metadata = (
            f"\n\nMetadata: camera={request.camera_id or 'unknown'}, "
            f"location={request.location or 'unknown'}, "
            f"captured_at={request.captured_at or 'unknown'}, "
            f"duration_ms={request.duration_ms}."
        )
        result = _post_pickle(
            self._url,
            {
                "action": "reason",
                "video_frames": request.frames_jpeg,
                "prompt": VLM_OBSERVATION_PROMPT + metadata,
                "enable_cot": False,
            },
            self._timeout,
            self._api_key,
        )
        text = str(result.get("answer") or result.get("raw_output") or "").strip()
        if not text:
            raise MalformedModelOutput("parent Cosmos returned an empty observation")
        return VLMResult(
            text=text,
            provider=self.name,
            model_version=self._model,
            prompt_version=VLM_PROMPT_VERSION,
            frame_refs=request.frame_refs,
            mocked=False,
            latency_ms=int((time.monotonic() - started) * 1000),
        )


# A valid neutral 16×16 JPEG. The parent Cosmos endpoint requires at least one
# frame even when used for text-only evidence verification.
_NEUTRAL_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAgAAAQABAAD//gAQTGF2YzYxLjE5LjEwMQD/2wBDAAgEBAQEBAUFBQUF"
    "BQYGBgYGBgYGBgYGBgYHBwcICAgHBwcGBgcHCAgICAkJCQgICAgJCQoKCgwMCwsODg4RERT/"
    "xABKAAEAAAAAAAAAAAAAAAAAAAAAAQEAAAAAAAAAAAAAAAAAAAAAEAEAAAAAAAAAAAAAAAAA"
    "AAAAEQEAAAAAAAAAAAAAAAAAAAAA/8AAEQgAEAAQAwEiAAIRAAMRAP/aAAwDAQACEQMRAD8A"
    "AA//2Q=="
)


class ParentCosmosReasoningProvider:
    """Use the parent's pickled Cosmos endpoint for structured verification."""

    name = "parent_cosmos"

    def __init__(self, settings: Settings):
        if not settings.modal_cosmos_reasoner_url:
            raise ProviderError(
                "MODAL_COSMOS_REASONER_URL is not configured", retryable=False
            )
        self._url = settings.modal_cosmos_reasoner_url.strip()
        self._timeout = settings.reasoning_timeout_seconds
        self._api_key = settings.modal_api_key
        self._model = settings.reasoning_model

    def verify(
        self,
        obs_a: CanonicalObservation,
        obs_b: CanonicalObservation,
        association: AssociationResult,
        thresholds: dict,
    ) -> VerificationResult:
        evidence = {
            "observation_a": obs_a.model_dump(),
            "observation_b": obs_b.model_dump(),
            "deterministic_association": association.model_dump(),
            "thresholds": thresholds,
        }
        prompt = (
            VERIFIER_SYSTEM_PROMPT
            + "\n\nThe single neutral frame is present only because this endpoint "
            "requires visual input. Ignore it and evaluate only the evidence package.\n\n"
            + build_verifier_user_prompt(evidence)
            + "\n\nReturn ONLY this JSON schema:\n"
            + json.dumps(verification_output_schema())
        )
        result = _post_pickle(
            self._url,
            {
                "action": "reason",
                "video_frames": [_NEUTRAL_JPEG],
                "prompt": prompt,
                "enable_cot": False,
            },
            self._timeout,
            self._api_key,
        )
        parsed = _extract_json_object(
            str(result.get("answer") or result.get("raw_output") or "")
        )
        return VerificationResult(
            **parsed,
            provider=self.name,
            model_version=self._model,
            mocked=False,
        )


class OpenAIEmbeddingProvider:
    """OpenAI-compatible text embedding adapter for the parent Qwen endpoint."""

    name = "openai_embedding"

    def __init__(self, settings: Settings):
        if not settings.nvidia_nim_embedding_url:
            raise ProviderError(
                "NVIDIA_NIM_EMBEDDING_URL is not configured", retryable=False
            )
        base = settings.nvidia_nim_embedding_url.rstrip("/")
        self._url = base if base.endswith("/embeddings") else f"{base}/embeddings"
        self._model = settings.nvidia_nim_embedding_model
        self._dimension = settings.embedding_dimension
        self._timeout = settings.embedding_timeout_seconds
        self._api_key = settings.nvidia_api_key

    def embed(self, text: str) -> EmbeddingResult:
        started = time.monotonic()
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            body: dict = {
                "model": self._model,
                "input": [text],
                "encoding_format": "float",
            }
            if self._dimension:
                body["dimensions"] = self._dimension
            response = httpx.post(
                self._url,
                json=body,
                headers=headers,
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"timeout calling embedding endpoint: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"embedding transport error: {exc}") from exc
        if response.status_code >= 500:
            raise ProviderUnavailable(
                f"embedding endpoint returned {response.status_code}"
            )
        if response.status_code >= 400:
            raise ProviderError(
                f"embedding endpoint rejected the request ({response.status_code}): "
                f"{response.text[:500]}"
            )
        try:
            payload = response.json()
            vector = payload["data"][0]["embedding"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise MalformedModelOutput(
                f"embedding endpoint returned an invalid response: {exc}"
            ) from exc
        if self._dimension and len(vector) != self._dimension:
            raise MalformedModelOutput(
                f"embedding endpoint returned dimension {len(vector)}; "
                f"expected {self._dimension}"
            )
        return EmbeddingResult(
            vector=[float(value) for value in vector],
            provider=self.name,
            model_version=str(payload.get("model") or self._model),
            input_version=EMBEDDING_INPUT_VERSION,
            mocked=False,
            latency_ms=int((time.monotonic() - started) * 1000),
        )


__all__ = [
    "OpenAIEmbeddingProvider",
    "ParentCosmosReasoningProvider",
    "ParentCosmosVLMProvider",
]
