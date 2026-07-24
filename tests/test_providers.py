"""Unit tests: mock embedding determinism + mock canonicalizer parsing."""
from __future__ import annotations

import yaml

from packages.association.engine import cosine_similarity
from packages.providers.base import CanonicalizationContext
from packages.providers.canonicalizer_mock import MockCanonicalizerProvider
from packages.providers.embedding_mock import MockEmbeddingProvider
from packages.providers.embedding_text import build_embedding_text
from packages.schemas import (
    SCHEMA_VERSION,
    CanonicalObservation,
    Provenance,
    find_identity_language,
    validate_vocabulary,
)
from packages.settings import PROJECT_ROOT


def _ctx(video_id="vid_a") -> CanonicalizationContext:
    return CanonicalizationContext(
        observation_id=f"obs_{video_id}", video_id=video_id, source_name="test.mp4",
        camera_id="cam1", location="gate", observed_at="2026-07-20T10:00:00+00:00",
        clip_start_ms=0, clip_end_ms=5000, frame_refs=["f1.jpg"],
        vlm_provider="mock", vlm_model="m", vlm_prompt_version="v1",
        vlm_observation_id="vlm_1",
    )


def _compose(payload: dict, ctx: CanonicalizationContext, meta) -> CanonicalObservation:
    return CanonicalObservation(
        schema_version=SCHEMA_VERSION,
        observation_id=ctx.observation_id, video_id=ctx.video_id,
        source_name=ctx.source_name, camera_id=ctx.camera_id,
        clip_start_ms=ctx.clip_start_ms, clip_end_ms=ctx.clip_end_ms,
        observed_at=ctx.observed_at, location=ctx.location,
        provenance=Provenance(
            vlm_provider=ctx.vlm_provider, vlm_model=ctx.vlm_model,
            vlm_prompt_version=ctx.vlm_prompt_version,
            canonicalizer_provider=meta.provider, canonicalizer_model=meta.model_version,
            canonicalizer_prompt_version=meta.prompt_version,
            vlm_observation_id=ctx.vlm_observation_id, frame_refs=ctx.frame_refs,
        ),
        **payload,
    )


# ── embeddings ───────────────────────────────────────────────────────────────

def test_mock_embedding_is_deterministic():
    provider = MockEmbeddingProvider(dimension=256)
    a = provider.embed("person walking street daylight")
    b = provider.embed("person walking street daylight")
    assert a.vector == b.vector
    assert len(a.vector) == 256
    assert a.mocked and a.model_version


def test_mock_embedding_similarity_tracks_shared_terms():
    provider = MockEmbeddingProvider(dimension=512)
    base = provider.embed("person dark hooded_top backpack residential_entrance").vector
    close = provider.embed("person dark hooded_top loitering residential_entrance").vector
    far = provider.embed("white van slow_pass gate street").vector
    assert cosine_similarity(base, close) > cosine_similarity(base, far)


def test_embedding_text_is_canonical_not_prose(vocab):
    provider = MockCanonicalizerProvider(vocab)
    scenario_text = _scenario_text("strong_correlation", "a")
    payload, meta = provider.canonicalize(scenario_text, _ctx())
    obs = _compose(payload, _ctx(), meta)
    text = build_embedding_text(obs)
    # Deterministic serialization of canonical fields, not raw model prose.
    assert "entity_types:" in text
    assert "Timestamped observations" not in text


# ── mock canonicalizer ───────────────────────────────────────────────────────

def _scenario_text(name: str, side: str) -> str:
    data = yaml.safe_load((PROJECT_ROOT / "config/seed_scenarios.v1.yaml").read_text())
    scenario = next(s for s in data["scenarios"] if s["name"] == name)
    return scenario[side]["text"]


def test_all_seed_scenarios_canonicalize_schema_and_vocab_valid(vocab):
    provider = MockCanonicalizerProvider(vocab)
    data = yaml.safe_load((PROJECT_ROOT / "config/seed_scenarios.v1.yaml").read_text())
    texts = [spec["text"] for s in data["scenarios"] for spec in (s["a"], s["b"])]
    texts += data["default_bank"]
    for i, text in enumerate(texts):
        payload, meta = provider.canonicalize(text, _ctx(f"vid_{i}"))
        obs = _compose(payload, _ctx(f"vid_{i}"), meta)
        assert validate_vocabulary(obs, vocab) == [], text
        assert find_identity_language(obs.event_summary) == []


def test_mock_canonicalizer_extracts_expected_facts(vocab):
    provider = MockCanonicalizerProvider(vocab)
    payload, _ = provider.canonicalize(_scenario_text("strong_correlation", "a"), _ctx())
    person = next(e for e in payload["entities"] if e["entity_type"] == "person")
    assert {"category": "hooded_top", "color": "dark"}.items() <= {
        "category": person["clothing"][0]["category"],
        "color": person["clothing"][0]["color"],
    }.items()
    assert any(o["value"] == "backpack" for o in person["carried_objects"])
    assert payload["scene"]["scene_type"] == "residential_entrance"
    assert payload["evidence_quality"] == "high"


def test_negated_entities_are_not_extracted(vocab):
    provider = MockCanonicalizerProvider(vocab)
    payload, _ = provider.canonicalize(
        "A white van is visible near the gate. No people are visible in the frame. "
        "Image quality is high.", _ctx())
    types = {e["entity_type"] for e in payload["entities"]}
    assert "person" not in types
    assert "vehicle" in types


def test_unclassifiable_footage_yields_unknown_entity(vocab):
    provider = MockCanonicalizerProvider(vocab)
    payload, _ = provider.canonicalize(_scenario_text("insufficient_evidence", "b"), _ctx())
    assert payload["entities"][0]["entity_type"] == "unknown"
    assert payload["evidence_quality"] == "low"
    assert payload["uncertainties"]


def test_decisive_confidence_from_clearly_language(vocab):
    provider = MockCanonicalizerProvider(vocab)
    payload, _ = provider.canonicalize(_scenario_text("conflicting_attributes", "a"), _ctx())
    veh = next(e for e in payload["entities"] if e["entity_type"] == "vehicle")
    assert veh["vehicle"]["color"]["value"] == "red"
    assert veh["vehicle"]["color"]["confidence"] >= 0.8
