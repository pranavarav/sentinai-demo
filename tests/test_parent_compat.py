"""Compatibility tests for the parent Sentinai environment/service contracts."""
from __future__ import annotations

import pickle
import json

import httpx


def test_parent_environment_resolves_to_compatible_providers(monkeypatch):
    from packages.settings import Settings

    for name in (
        "MODEL_MODE",
        "VLM_PROVIDER",
        "CANONICALIZER_PROVIDER",
        "EMBEDDING_PROVIDER",
        "REASONING_PROVIDER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MODEL_PROVIDER", "modal")
    monkeypatch.setenv("PORT", "3000")  # parent backend port must not move this demo API
    monkeypatch.setenv("MODAL_COSMOS_REASONER_URL", "https://cosmos.example/inference")
    monkeypatch.setenv("MODAL_COSMOS_REASONER_TIMEOUT", "900000")
    monkeypatch.setenv("MODAL_VLM_TIMEOUT", "600000")
    monkeypatch.setenv("NVIDIA_NIM_EMBEDDING_URL", "https://embedding.example/v1")
    monkeypatch.setenv("NVIDIA_NIM_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    monkeypatch.setenv("ANTHROPIC_AWS_API_KEY", "aws-access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("ANTHROPIC_AWS_WORKSPACE_ID", "workspace")

    settings = Settings(_env_file=None)
    assert settings.model_mode == "real"
    assert settings.api_port == 8000
    assert settings.vlm_provider == "parent_cosmos"
    assert settings.canonicalizer_provider == "claude"
    assert settings.embedding_provider == "openai_embedding"
    assert settings.reasoning_provider == "parent_cosmos"
    assert settings.vlm_timeout_seconds == 600
    assert settings.reasoning_timeout_seconds == 900
    assert settings.canonicalizer_model == "claude-sonnet-4-6"


def test_parent_cosmos_vlm_uses_pickle_contract(monkeypatch):
    from packages.providers.base import VLMRequest
    from packages.providers.parent_compat import ParentCosmosVLMProvider
    from packages.settings import Settings

    captured = {}

    def fake_post(url, content, headers, timeout):
        captured.update(
            url=url,
            payload=pickle.loads(content),
            headers=headers,
            timeout=timeout,
        )
        return httpx.Response(
            200,
            content=pickle.dumps(
                {"success": True, "answer": "A person walks through the scene."}
            ),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    settings = Settings(
        _env_file=None,
        model_mode="real",
        vlm_provider="parent_cosmos",
        canonicalizer_provider="mock",
        embedding_provider="mock",
        reasoning_provider="mock",
        modal_cosmos_reasoner_url="https://cosmos.example/inference",
        modal_api_key="modal-key",
    )
    result = ParentCosmosVLMProvider(settings).observe(
        VLMRequest(
            video_id="video",
            filename="video.mp4",
            video_sha256="abc",
            frames_jpeg=[b"jpeg-a", b"jpeg-b"],
            frame_refs=["a.jpg", "b.jpg"],
            duration_ms=1000,
        )
    )
    assert captured["url"] == "https://cosmos.example/inference"
    assert captured["payload"]["action"] == "reason"
    assert captured["payload"]["video_frames"] == [b"jpeg-a", b"jpeg-b"]
    assert captured["payload"]["enable_cot"] is False
    assert captured["headers"]["Authorization"] == "Bearer modal-key"
    assert result.provider == "parent_cosmos"
    assert result.text.startswith("A person walks")


def test_openai_embedding_adapter_uses_parent_qwen_endpoint(monkeypatch):
    from packages.providers.parent_compat import OpenAIEmbeddingProvider
    from packages.settings import Settings

    captured = {}

    def fake_post(url, json, headers, timeout):
        captured.update(url=url, json=json, headers=headers, timeout=timeout)
        return httpx.Response(
            200,
            json={"model": "Qwen/Qwen3-Embedding-0.6B", "data": [{"embedding": [0.1] * 8}]},
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    settings = Settings(
        _env_file=None,
        model_mode="real",
        vlm_provider="mock",
        canonicalizer_provider="mock",
        embedding_provider="openai_embedding",
        reasoning_provider="mock",
        nvidia_nim_embedding_url="https://embedding.example/v1",
        nvidia_nim_embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_dimension=8,
        nvidia_api_key="nim-key",
    )
    result = OpenAIEmbeddingProvider(settings).embed("canonical event text")
    assert captured["url"] == "https://embedding.example/v1/embeddings"
    assert captured["json"]["dimensions"] == 8
    assert captured["json"]["input"] == ["canonical event text"]
    assert captured["headers"]["Authorization"] == "Bearer nim-key"
    assert result.vector == [0.1] * 8


def test_parent_cosmos_reasoner_returns_verification_schema(monkeypatch):
    from packages.providers.parent_compat import ParentCosmosReasoningProvider
    from packages.settings import Settings

    class Dumpable:
        def __init__(self, payload):
            self.payload = payload

        def model_dump(self):
            return self.payload

    verification = {
        "recommended_status": "INSUFFICIENT_EVIDENCE",
        "confidence": "low",
        "conclusion": "The structured evidence is inconclusive.",
        "supporting_evidence": [],
        "contradicting_evidence": [],
        "missing_evidence": ["capture time"],
        "uncertainty_statement": "Metadata is incomplete.",
        "human_review_recommended": True,
        "referenced_observation_ids": ["obs_a", "obs_b"],
    }
    captured = {}

    def fake_post(url, content, headers, timeout):
        captured["payload"] = pickle.loads(content)
        return httpx.Response(
            200,
            content=pickle.dumps({"success": True, "answer": json.dumps(verification)}),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    settings = Settings(
        _env_file=None,
        model_mode="real",
        vlm_provider="mock",
        canonicalizer_provider="mock",
        embedding_provider="mock",
        reasoning_provider="parent_cosmos",
        modal_cosmos_reasoner_url="https://cosmos.example/inference",
    )
    result = ParentCosmosReasoningProvider(settings).verify(
        Dumpable({"observation_id": "obs_a"}),
        Dumpable({"observation_id": "obs_b"}),
        Dumpable({"deterministic_status": "INSUFFICIENT_EVIDENCE"}),
        {"correlated": 0.7},
    )
    assert len(captured["payload"]["video_frames"]) == 1
    assert captured["payload"]["enable_cot"] is False
    assert result.recommended_status == "INSUFFICIENT_EVIDENCE"
    assert result.provider == "parent_cosmos"


def test_claude_canonicalizer_uses_anthropic_aws(monkeypatch, test_env, vocab):
    import anthropic

    from packages.providers.canonicalizer_claude import ClaudeCanonicalizerProvider

    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(anthropic, "AnthropicAWS", FakeClient)
    settings = test_env.model_copy(
        update={
            "anthropic_api_key": "",
            "anthropic_aws_api_key": "legacy-access",
            "aws_access_key_id": "",
            "aws_secret_access_key": "secret",
            "aws_default_region": "us-east-1",
            "anthropic_aws_workspace_id": "workspace",
        }
    )
    ClaudeCanonicalizerProvider(settings, vocab)
    assert captured["aws_access_key"] == "legacy-access"
    assert captured["aws_secret_key"] == "secret"
    assert captured["workspace_id"] == "workspace"


def test_parent_cosmos_rejects_pickle_globals():
    from packages.providers.base import MalformedModelOutput
    from packages.providers.parent_compat import _safe_pickle_loads

    malicious_shape = pickle.dumps(ValueError)
    try:
        _safe_pickle_loads(malicious_shape)
    except MalformedModelOutput:
        pass
    else:
        raise AssertionError("restricted unpickler accepted a global class")
