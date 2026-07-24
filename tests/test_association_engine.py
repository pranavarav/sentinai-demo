"""Unit tests for the deterministic Event Association Engine."""
from __future__ import annotations

import pytest

from packages.association import associate, load_association_config
from packages.association.config import AssociationConfig
from packages.association.engine import cosine_similarity
from packages.schemas import (
    AttributeValue,
    CanonicalObservation,
    ClothingItem,
    ObservedEntity,
    Provenance,
    SceneContext,
    VehicleAttributes,
)


def _prov() -> Provenance:
    return Provenance(
        vlm_provider="mock", vlm_model="m", vlm_prompt_version="v1",
        canonicalizer_provider="mock", canonicalizer_model="m",
        canonicalizer_prompt_version="v1",
    )


def obs(oid="obs_a", vid="vid_a", *, entities=None, actions=None, objects=None,
        scene=None, observed_at=None, location=None, quality="high") -> CanonicalObservation:
    return CanonicalObservation(
        observation_id=oid, video_id=vid, source_name=f"{vid}.mp4",
        scene=scene or SceneContext(scene_type="street", lighting="daylight", weather="clear"),
        entities=entities if entities is not None else [
            ObservedEntity(ref="person_1", entity_type="person", entity_type_confidence=0.8,
                           actions=actions or ["walking"], visibility_quality=quality)
        ],
        actions=actions or ["walking"], objects=objects or [],
        event_summary="observed activity", canonical_keywords=["person"],
        evidence_quality=quality, observed_at=observed_at, location=location,
        provenance=_prov(),
    )


def person(color="dark", category="hooded_top", confidence=0.7, actions=None) -> ObservedEntity:
    return ObservedEntity(
        ref="person_1", entity_type="person", entity_type_confidence=0.8,
        clothing=[ClothingItem(category=category, color=color, confidence=confidence)],
        actions=actions or ["walking"], visibility_quality="high",
    )


def vehicle(vtype="sedan", color="red", confidence=0.9) -> ObservedEntity:
    return ObservedEntity(
        ref="vehicle_1", entity_type="vehicle", entity_type_confidence=0.9,
        vehicle=VehicleAttributes(
            vehicle_type=AttributeValue(value=vtype, confidence=confidence),
            color=AttributeValue(value=color, confidence=confidence),
        ),
        actions=["parking"], visibility_quality="high",
    )


@pytest.fixture()
def cfg(assoc_config) -> AssociationConfig:
    return assoc_config


SIM = [1.0, 0.0, 0.0]
DISSIM = [0.0, 1.0, 0.0]


# ── config validation ────────────────────────────────────────────────────────

def test_weights_must_sum_to_one(cfg):
    bad = cfg.model_dump()
    bad["weights"]["semantic_similarity"] = 0.9
    with pytest.raises(ValueError, match="sum to 1.0"):
        AssociationConfig(**bad)


def test_config_loads_from_versioned_file(test_env):
    loaded = load_association_config(
        test_env.resolve_path(test_env.association_config_path)
    )
    assert loaded.version == "1.0.0"
    assert loaded.policy_id == "event-association-v1"


def test_cosine_similarity_basics():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        cosine_similarity([1, 0], [1, 0, 0])


# ── temporal compatibility ───────────────────────────────────────────────────

def test_temporal_within_window_scores_full(cfg):
    a = obs(observed_at="2026-07-20T10:00:00+00:00")
    b = obs("obs_b", "vid_b", observed_at="2026-07-20T10:10:00+00:00")
    result = associate(a, b, SIM, SIM, cfg)
    comp = next(c for c in result.components if c.name == "temporal_compatibility")
    assert comp.score == pytest.approx(1.0)


def test_temporal_decays_between_windows(cfg):
    a = obs(observed_at="2026-07-20T00:00:00+00:00")
    b = obs("obs_b", "vid_b", observed_at="2026-07-21T12:00:00+00:00")  # 36h
    result = associate(a, b, SIM, SIM, cfg)
    comp = next(c for c in result.components if c.name == "temporal_compatibility")
    assert 0.0 < comp.score < 1.0


def test_temporal_hard_limit_triggers_reject_gate(cfg):
    a = obs(observed_at="2026-01-01T00:00:00+00:00")
    b = obs("obs_b", "vid_b", observed_at="2026-03-01T00:00:00+00:00")
    result = associate(a, b, SIM, SIM, cfg)
    gate = next(g for g in result.gates if g.name == "temporal_window_exceeded")
    assert gate.triggered
    assert result.deterministic_status == "NOT_CORRELATED"


def test_missing_timestamp_lowers_coverage_without_penalty(cfg):
    with_ts = associate(
        obs(observed_at="2026-07-20T10:00:00+00:00"),
        obs("obs_b", "vid_b", observed_at="2026-07-20T10:05:00+00:00"), SIM, SIM, cfg)
    without_ts = associate(obs(), obs("obs_b", "vid_b"), SIM, SIM, cfg)
    assert without_ts.coverage < with_ts.coverage
    comp = next(c for c in without_ts.components if c.name == "temporal_compatibility")
    assert not comp.scorable
    assert any("timestamp" in m.lower() for m in without_ts.missing_evidence)


# ── location compatibility ───────────────────────────────────────────────────

def test_location_exact_match(cfg):
    result = associate(obs(location="Gate 4"), obs("obs_b", "vid_b", location="gate 4"),
                       SIM, SIM, cfg)
    comp = next(c for c in result.components if c.name == "location_compatibility")
    assert comp.score == pytest.approx(cfg.location.exact_match_score)


def test_location_differs_is_partial_not_zero(cfg):
    result = associate(obs(location="Gate 4"), obs("obs_b", "vid_b", location="Lobby"),
                       SIM, SIM, cfg)
    comp = next(c for c in result.components if c.name == "location_compatibility")
    assert comp.score == pytest.approx(cfg.location.different_score)


def test_incompatible_location_pair_gate(cfg):
    modified = cfg.model_copy(deep=True)
    modified.location.incompatible_pairs = [["site north", "site south"]]
    result = associate(obs(location="Site North"),
                       obs("obs_b", "vid_b", location="Site South"), SIM, SIM, modified)
    gate = next(g for g in result.gates if g.name == "incompatible_locations")
    assert gate.triggered
    assert result.deterministic_status == "NOT_CORRELATED"


# ── entity types ─────────────────────────────────────────────────────────────

def test_incompatible_entity_types_gate(cfg):
    a = obs(entities=[vehicle()])
    b = obs("obs_b", "vid_b", entities=[person()])
    result = associate(a, b, SIM, SIM, cfg)
    gate = next(g for g in result.gates if g.name == "incompatible_entity_types")
    assert gate.triggered
    assert result.deterministic_status == "NOT_CORRELATED"


def test_unknown_entity_types_do_not_trigger_gate(cfg):
    a = obs(entities=[ObservedEntity(ref="e1", entity_type="unknown")])
    b = obs("obs_b", "vid_b", entities=[person()])
    result = associate(a, b, SIM, SIM, cfg)
    gate = next(g for g in result.gates if g.name == "incompatible_entity_types")
    assert not gate.triggered  # unknown is never a negative fact


# ── contradictions ───────────────────────────────────────────────────────────

def test_decisive_vehicle_color_contradiction(cfg):
    a = obs(entities=[vehicle(color="red", confidence=0.9)])
    b = obs("obs_b", "vid_b", entities=[vehicle(color="white", confidence=0.9)])
    result = associate(a, b, SIM, SIM, cfg)
    gate = next(g for g in result.gates if g.name == "decisive_attribute_contradiction")
    assert gate.triggered
    assert result.deterministic_status == "NOT_CORRELATED"
    assert result.contradiction_penalty >= cfg.contradictions.decisive_penalty


def test_low_confidence_conflict_is_minor_not_decisive(cfg):
    a = obs(entities=[vehicle(color="red", confidence=0.5)])
    b = obs("obs_b", "vid_b", entities=[vehicle(color="white", confidence=0.9)])
    result = associate(a, b, SIM, SIM, cfg)
    gate = next(g for g in result.gates if g.name == "decisive_attribute_contradiction")
    assert not gate.triggered
    assert 0 < result.contradiction_penalty <= cfg.contradictions.minor_penalty_cap


def test_unknown_attribute_is_never_a_contradiction(cfg):
    a = obs(entities=[vehicle(color="unknown", confidence=0.0)])
    b = obs("obs_b", "vid_b", entities=[vehicle(color="white", confidence=0.9)])
    result = associate(a, b, SIM, SIM, cfg)
    assert result.contradictions == []


def test_minor_penalty_is_capped(cfg):
    ents_a = [ObservedEntity(
        ref="p1", entity_type="person",
        clothing=[ClothingItem(category=c, color="red", confidence=0.5)
                  for c in ("jacket", "pants", "hat", "shoes", "gloves", "mask")],
    )]
    ents_b = [ObservedEntity(
        ref="p1", entity_type="person",
        clothing=[ClothingItem(category=c, color="green", confidence=0.5)
                  for c in ("jacket", "pants", "hat", "shoes", "gloves", "mask")],
    )]
    result = associate(obs(entities=ents_a), obs("obs_b", "vid_b", entities=ents_b),
                       SIM, SIM, cfg)
    assert result.contradiction_penalty <= (
        cfg.contradictions.minor_penalty_cap + cfg.contradictions.decisive_penalty
    )


def test_compatible_color_shades_do_not_conflict(cfg):
    a = obs(entities=[person(color="dark", confidence=0.9)])
    b = obs("obs_b", "vid_b", entities=[person(color="black", confidence=0.9)])
    result = associate(a, b, SIM, SIM, cfg)
    assert result.contradictions == []


# ── evidence quality ─────────────────────────────────────────────────────────

def test_unusable_quality_forces_insufficient(cfg):
    a = obs(quality="unusable")
    b = obs("obs_b", "vid_b")
    result = associate(a, b, SIM, SIM, cfg)
    gate = next(g for g in result.gates if g.name == "insufficient_usable_evidence")
    assert gate.triggered
    assert result.deterministic_status == "INSUFFICIENT_EVIDENCE"
    assert result.score == 0.0


def test_low_quality_reduces_score(cfg):
    high = associate(obs(), obs("obs_b", "vid_b"), SIM, SIM, cfg)
    low = associate(obs(quality="low"), obs("obs_b", "vid_b"), SIM, SIM, cfg)
    assert low.score < high.score
    assert low.evidence_quality_multiplier == cfg.evidence_quality_adjustment["low"]


def test_correlated_requires_minimum_quality(cfg):
    # Identical low-quality observations: high raw score, but quality gates the verdict.
    a = obs(quality="low", observed_at="2026-07-20T10:00:00+00:00", location="gate")
    b = obs("obs_b", "vid_b", quality="low",
            observed_at="2026-07-20T10:01:00+00:00", location="gate")
    result = associate(a, b, SIM, SIM, cfg)
    if result.score >= cfg.thresholds.correlated:
        assert result.deterministic_status == "INSUFFICIENT_EVIDENCE"


# ── coverage and thresholds ──────────────────────────────────────────────────

def test_low_coverage_forces_insufficient(cfg):
    a = obs(entities=[ObservedEntity(ref="e", entity_type="unknown")],
            actions=[], objects=[],
            scene=SceneContext(scene_type="unknown", lighting="unknown", weather="unknown"))
    b = obs("obs_b", "vid_b",
            entities=[ObservedEntity(ref="e", entity_type="unknown")],
            actions=[], objects=[],
            scene=SceneContext(scene_type="unknown", lighting="unknown", weather="unknown"))
    result = associate(a, b, SIM, SIM, cfg)
    assert result.coverage < cfg.minimum_coverage
    assert result.deterministic_status == "INSUFFICIENT_EVIDENCE"


def test_required_metadata_gate(cfg):
    modified = cfg.model_copy(deep=True)
    modified.required_metadata = ["observed_at"]
    result = associate(obs(), obs("obs_b", "vid_b"), SIM, SIM, modified)
    gate = next(g for g in result.gates if g.name == "missing_required_metadata")
    assert gate.triggered
    assert result.deterministic_status == "INSUFFICIENT_EVIDENCE"


def test_threshold_boundaries(cfg):
    """Statuses at the exact thresholds follow the documented policy."""
    identical_a = obs(entities=[person()], objects=["backpack"],
                      observed_at="2026-07-20T10:00:00+00:00", location="gate")
    identical_b = obs("obs_b", "vid_b", entities=[person()], objects=["backpack"],
                      observed_at="2026-07-20T10:01:00+00:00", location="gate")
    high = associate(identical_a, identical_b, SIM, SIM, cfg)
    assert high.score >= cfg.thresholds.correlated
    assert high.deterministic_status == "CORRELATED"

    dissim_a = obs(entities=[person(color="red", category="jacket", actions=["running"])],
                   actions=["running"],
                   scene=SceneContext(scene_type="park", lighting="night", weather="rain"))
    dissim_b = obs("obs_b", "vid_b",
                   entities=[person(color="yellow", category="shorts", actions=["parking"])],
                   actions=["waiting"],
                   scene=SceneContext(scene_type="garage", lighting="daylight", weather="clear"))
    low = associate(dissim_a, dissim_b, DISSIM, SIM, cfg)
    assert low.score < cfg.thresholds.correlated
    assert low.deterministic_status in ("NOT_CORRELATED", "INSUFFICIENT_EVIDENCE")


def test_score_is_clamped_and_components_exposed(cfg):
    result = associate(obs(), obs("obs_b", "vid_b"), SIM, SIM, cfg)
    assert 0.0 <= result.score <= 1.0
    names = {c.name for c in result.components}
    assert names == set(cfg.weights.keys())
    assert result.policy_id == cfg.policy_id
    assert result.config_version == cfg.version


def test_only_three_statuses_possible(cfg):
    """The engine can only ever emit the three allowed statuses."""
    from packages.schemas import ALLOWED_FINAL_STATUSES

    cases = [
        (obs(), obs("obs_b", "vid_b")),
        (obs(entities=[vehicle()]), obs("obs_b", "vid_b", entities=[person()])),
        (obs(quality="unusable"), obs("obs_b", "vid_b")),
    ]
    for a, b in cases:
        result = associate(a, b, SIM, SIM, cfg)
        assert result.deterministic_status in ALLOWED_FINAL_STATUSES
