"""Claude canonicalizer: structured-output parsing, refusal, truncation, retries.

The Anthropic client is stubbed — no network, no API key. These tests verify
the provider's contract handling exactly as the API behaves: stop reasons,
request IDs, bounded retries and error classification.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from packages.providers.base import (
    CanonicalizationContext,
    CanonicalizationRefusal,
    ProviderTimeout,
)
from packages.providers.canonicalizer_claude import ClaudeCanonicalizerProvider
from packages.schemas import get_vocabulary


VALID_PAYLOAD = {
    "scene": {"scene_type": "street", "lighting": "daylight", "weather": "clear",
              "confidence": 0.8},
    "entities": [], "actions": ["walking"], "objects": [], "visible_text": [],
    "event_summary": "A person walking along a street.",
    "canonical_keywords": ["person", "walking"],
    "uncertainties": [], "evidence_quality": "medium",
}


def _response(stop_reason="end_turn", text=None, request_id="req_test_123"):
    blocks = []
    if text is not None:
        blocks.append(SimpleNamespace(type="text", text=text))
    resp = SimpleNamespace(stop_reason=stop_reason, content=blocks)
    resp._request_id = request_id
    return resp


class StubMessages:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture()
def provider(test_env, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    vocab = get_vocabulary(str(test_env.resolve_path(test_env.vocabulary_path)))
    return ClaudeCanonicalizerProvider(test_env, vocab)


def _ctx() -> CanonicalizationContext:
    return CanonicalizationContext(
        observation_id="obs_1", video_id="vid_1", source_name="a.mp4",
        camera_id=None, location=None, observed_at=None,
        clip_start_ms=0, clip_end_ms=5000, frame_refs=[],
        vlm_provider="modal", vlm_model="Qwen/Qwen3-VL-8B-Instruct",
        vlm_prompt_version="observe-v1",
    )


def _install(provider, outcomes) -> StubMessages:
    stub = StubMessages(outcomes)
    provider._client = SimpleNamespace(messages=stub)
    return stub


def test_structured_output_parsed_and_request_id_recorded(provider):
    stub = _install(provider, [_response(text=json.dumps(VALID_PAYLOAD))])
    payload, meta = provider.canonicalize("a person walking", _ctx())
    assert payload == VALID_PAYLOAD
    assert meta.request_id == "req_test_123"
    assert meta.retry_count == 0
    assert not meta.mocked
    # The request used native structured outputs with the canonical schema.
    sent = stub.calls[0]
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert "schema" in sent["output_config"]["format"]
    # Claude never receives frames/images — text-only content.
    assert isinstance(sent["messages"][0]["content"], str)


def test_refusal_is_detected_and_never_retried(provider):
    stub = _install(provider, [_response(stop_reason="refusal")])
    with pytest.raises(CanonicalizationRefusal):
        provider.canonicalize("text", _ctx())
    assert len(stub.calls) == 1


def test_token_limit_truncation_retries_with_larger_budget(provider):
    stub = _install(provider, [
        _response(stop_reason="max_tokens", text="{\"partial"),
        _response(text=json.dumps(VALID_PAYLOAD)),
    ])
    payload, meta = provider.canonicalize("text", _ctx())
    assert payload == VALID_PAYLOAD
    assert meta.retry_count == 1
    assert stub.calls[1]["max_tokens"] > stub.calls[0]["max_tokens"]


def test_invalid_json_is_retried_then_succeeds(provider):
    stub = _install(provider, [
        _response(text="not json at all"),
        _response(text=json.dumps(VALID_PAYLOAD)),
    ])
    payload, meta = provider.canonicalize("text", _ctx())
    assert payload == VALID_PAYLOAD
    assert len(stub.calls) == 2


def test_timeouts_are_bounded_then_raised(provider):
    import anthropic

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    timeout_error = anthropic.APITimeoutError(request=request)
    stub = _install(provider, [timeout_error, timeout_error, timeout_error, timeout_error])
    with pytest.raises(ProviderTimeout):
        provider.canonicalize("text", _ctx())
    # initial attempt + configured max retries, never more
    assert len(stub.calls) == provider._max_retries + 1


def test_rate_limit_then_recovery(provider):
    import anthropic

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(429, request=request)
    rate_limited = anthropic.RateLimitError("rate limited", response=response, body=None)
    stub = _install(provider, [rate_limited, _response(text=json.dumps(VALID_PAYLOAD))])
    payload, meta = provider.canonicalize("text", _ctx())
    assert payload == VALID_PAYLOAD
    assert meta.retry_count == 1


def test_repair_errors_are_included_in_prompt(provider):
    stub = _install(provider, [_response(text=json.dumps(VALID_PAYLOAD))])
    provider.canonicalize("text", _ctx(), repair_errors=["evidence_quality: bad value"])
    assert "evidence_quality: bad value" in stub.calls[0]["messages"][0]["content"]
