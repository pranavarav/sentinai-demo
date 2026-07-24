"""Unit tests: controlled vocabulary + canonical schema validation."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from packages.schemas import (
    SCHEMA_VERSION,
    AttributeValue,
    CanonicalObservation,
    ClothingItem,
    ObservedEntity,
    Provenance,
    SceneContext,
    Uncertainty,
    VehicleAttributes,
    claude_output_schema,
    validate_vocabulary,
)


def _provenance() -> Provenance:
    return Provenance(
        vlm_provider="mock", vlm_model="m", vlm_prompt_version="v1",
        canonicalizer_provider="mock", canonicalizer_model="m", canonicalizer_prompt_version="v1",
    )


def _observation(**overrides) -> CanonicalObservation:
    base = dict(
        observation_id="obs_1", video_id="vid_1", source_name="a.mp4",
        scene=SceneContext(scene_type="street", lighting="daylight", weather="clear"),
        entities=[
            ObservedEntity(
                ref="person_1", entity_type="person", entity_type_confidence=0.8,
                clothing=[ClothingItem(category="jacket", color="red", confidence=0.7)],
                actions=["walking"], visibility_quality="high",
            )
        ],
        actions=["walking"], objects=["backpack"],
        event_summary="A person walking along a street.",
        canonical_keywords=["person", "walking", "street"],
        evidence_quality="high",
        provenance=_provenance(),
    )
    base.update(overrides)
    return CanonicalObservation(**base)


def test_vocabulary_loads_with_sentinels(vocab):
    assert vocab.version == "1.0.0"
    assert vocab.is_valid("entity_types", "person")
    assert vocab.is_valid("entity_types", "unknown")
    assert vocab.is_valid("clothing_colors", "not_visible")
    assert not vocab.is_valid("entity_types", "alien")
    with pytest.raises(KeyError):
        vocab.is_valid("no_such_category", "x")


def test_valid_observation_passes_vocabulary(vocab):
    assert validate_vocabulary(_observation(), vocab) == []


def test_unknown_values_are_always_accepted(vocab):
    obs = _observation(
        scene=SceneContext(scene_type="unknown", lighting="unknown", weather="not_visible"),
        entities=[ObservedEntity(ref="entity_1", entity_type="unknown",
                                 visibility_quality="low")],
        actions=[], objects=[],
    )
    assert validate_vocabulary(obs, vocab) == []


def test_out_of_vocabulary_values_are_rejected(vocab):
    obs = _observation(actions=["walking", "teleporting"])
    errors = validate_vocabulary(obs, vocab)
    assert any("teleporting" in e for e in errors)

    obs2 = _observation(entities=[
        ObservedEntity(ref="v1", entity_type="vehicle",
                       vehicle=VehicleAttributes(
                           vehicle_type=AttributeValue(value="spaceship", confidence=0.9),
                           color=AttributeValue(value="white", confidence=0.9)))
    ])
    errors2 = validate_vocabulary(obs2, vocab)
    assert any("spaceship" in e for e in errors2)


def test_schema_version_is_enforced():
    with pytest.raises(ValidationError):
        _observation(schema_version="0.9.0")
    assert _observation().schema_version == SCHEMA_VERSION


def test_confidence_bounds_enforced():
    with pytest.raises(ValidationError):
        ObservedEntity(ref="p", entity_type="person", entity_type_confidence=1.5)
    with pytest.raises(ValidationError):
        AttributeValue(value="red", confidence=-0.1)


def test_provenance_is_required_and_preserved():
    with pytest.raises(ValidationError):
        CanonicalObservation(observation_id="o", video_id="v")  # no provenance
    obs = _observation()
    assert obs.provenance.vlm_provider == "mock"
    assert obs.provenance.canonicalizer_prompt_version == "v1"


def test_uncertainty_categories_validated(vocab):
    obs = _observation(uncertainties=[Uncertainty(category="occlusion", description="x")])
    assert validate_vocabulary(obs, vocab) == []
    obs2 = _observation(uncertainties=[Uncertainty(category="bad_category")])
    assert validate_vocabulary(obs2, vocab)


def test_claude_output_schema_is_structured_outputs_compatible():
    """Every object must set additionalProperties: false and list required keys."""

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False, node
                assert "required" in node, node
                assert set(node["required"]) == set(node["properties"].keys())
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(claude_output_schema())
