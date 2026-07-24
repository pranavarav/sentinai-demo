"""Claude canonicalization service (text → canonical JSON).

Claude is used ONLY as a text-to-JSON normalizer. It receives VLM prose,
video metadata, the controlled vocabulary and the constrained output schema.
It never receives video files, frames, images, embeddings, candidate matches,
association scores, or the other video's observations.

Uses the Anthropic Messages API with native Structured Outputs
(``output_config.format`` = ``json_schema``). After every response the
application still:
  1. checks the stop reason (refusal / max_tokens),
  2. parses the JSON,
  3. validates with Pydantic,
  4. validates controlled-vocabulary values,
and retries only transient or recoverable failures, bounded.
"""
from __future__ import annotations

import json
import time

from packages.schemas.canonical import claude_output_schema
from packages.schemas.vocabulary import Vocabulary
from packages.settings import Settings

from .base import (
    CanonicalizationContext,
    CanonicalizationMeta,
    CanonicalizationRefusal,
    CanonicalizationTruncated,
    MalformedModelOutput,
    ProviderTimeout,
    ProviderUnavailable,
)
from .prompts import (
    CANONICALIZER_PROMPT_VERSION,
    build_canonicalizer_system_prompt,
    build_canonicalizer_user_prompt,
)


class ClaudeCanonicalizerProvider:
    name = "claude"

    def __init__(self, settings: Settings, vocabulary: Vocabulary):
        import anthropic  # imported lazily so mock mode needs no credentials

        self._anthropic = anthropic
        kwargs: dict = {"timeout": settings.canonicalizer_timeout_seconds}
        aws_access_key = settings.aws_access_key_id or settings.anthropic_aws_api_key
        use_aws = bool(aws_access_key and settings.aws_secret_access_key)
        if use_aws:
            self._client = anthropic.AnthropicAWS(
                aws_access_key=aws_access_key,
                aws_secret_key=settings.aws_secret_access_key,
                aws_region=settings.aws_default_region,
                workspace_id=settings.anthropic_aws_workspace_id or None,
                **kwargs,
            )
        else:
            if settings.anthropic_api_key:
                kwargs["api_key"] = settings.anthropic_api_key
            self._client = anthropic.Anthropic(**kwargs)
        self._model = settings.canonicalizer_model
        self._max_tokens = settings.canonicalizer_max_tokens
        self._max_retries = settings.canonicalizer_max_retries
        self._system_prompt = build_canonicalizer_system_prompt(
            {cat: vocabulary.terms(cat) for cat in vocabulary.category_names()}
        )

    def canonicalize(
        self,
        vlm_text: str,
        ctx: CanonicalizationContext,
        repair_errors: list[str] | None = None,
    ) -> tuple[dict, CanonicalizationMeta]:
        started = time.monotonic()
        user_prompt = build_canonicalizer_user_prompt(
            vlm_text=vlm_text,
            source_name=ctx.source_name,
            camera_id=ctx.camera_id,
            location=ctx.location,
            observed_at=ctx.observed_at,
            clip_start_ms=ctx.clip_start_ms,
            clip_end_ms=ctx.clip_end_ms,
            repair_errors=repair_errors,
        )

        attempt = 0
        max_tokens = self._max_tokens
        last_error: Exception | None = None
        while attempt <= self._max_retries:
            try:
                response = self._client.messages.create(
                    model=self._model,
                    max_tokens=max_tokens,
                    system=self._system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                    output_config={
                        "format": {"type": "json_schema", "schema": claude_output_schema()}
                    },
                )
            except self._anthropic.APITimeoutError as exc:
                last_error = ProviderTimeout(f"Anthropic API timeout: {exc}")
            except self._anthropic.RateLimitError as exc:
                last_error = ProviderUnavailable(f"Anthropic API rate limited: {exc}")
            except self._anthropic.APIConnectionError as exc:
                last_error = ProviderUnavailable(f"Anthropic API connection error: {exc}")
            except self._anthropic.APIStatusError as exc:
                if exc.status_code >= 500:
                    last_error = ProviderUnavailable(f"Anthropic API server error: {exc}")
                else:
                    raise MalformedModelOutput(
                        f"Anthropic API rejected the request ({exc.status_code}): {exc}",
                        retryable=False,
                    ) from exc
            else:
                # 1. Stop-reason checks — refusal is never retried verbatim.
                if response.stop_reason == "refusal":
                    raise CanonicalizationRefusal(
                        "Claude declined to canonicalize this observation"
                    )
                if response.stop_reason == "max_tokens":
                    last_error = CanonicalizationTruncated(
                        f"canonicalizer output truncated at {max_tokens} tokens"
                    )
                    max_tokens = min(int(max_tokens * 2), 16000)
                else:
                    text = next(
                        (b.text for b in response.content if b.type == "text"), None
                    )
                    if text is None:
                        last_error = MalformedModelOutput(
                            "canonicalizer response contained no text block"
                        )
                    else:
                        try:
                            payload = json.loads(text)
                        except json.JSONDecodeError as exc:
                            last_error = MalformedModelOutput(
                                f"canonicalizer returned invalid JSON: {exc}"
                            )
                        else:
                            meta = CanonicalizationMeta(
                                provider=self.name,
                                model_version=self._model,
                                prompt_version=CANONICALIZER_PROMPT_VERSION,
                                request_id=getattr(response, "_request_id", None),
                                retry_count=attempt,
                                latency_ms=int((time.monotonic() - started) * 1000),
                                mocked=False,
                            )
                            return payload, meta
            attempt += 1
            if attempt <= self._max_retries:
                time.sleep(min(2.0 ** attempt, 8.0) * 0.5)
        raise last_error if last_error else ProviderUnavailable(
            "canonicalizer failed with no recorded error"
        )
