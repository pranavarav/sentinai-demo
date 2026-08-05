"""Canonical observation schema — version 1.0.0.

The typed contract between the VLM/canonicalizer and the deterministic
Event Association Engine. Entity refs such as ``person_1`` are TEMPORARY labels
scoped to a single observation. They are never persistent identities and must
never be used as cross-video identity keys.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .vocabulary import Vocabulary

SCHEMA_VERSION = "1.1.0"
_SUPPORTED_VERSIONS = {"1.0.0", "1.1.0"}

EvidenceQuality = Literal["high", "medium", "low", "unusable"]


class AttributeValue(BaseModel):
    """A single observed value with attribute-level confidence."""

    value: str
    confidence: float = Field(ge=0.0, le=1.0)


class ClothingItem(BaseModel):
    category: str = "unknown"
    color: str = "unknown"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class VehicleAttributes(BaseModel):
    vehicle_type: AttributeValue = AttributeValue(value="unknown", confidence=0.0)
    color: AttributeValue = AttributeValue(value="unknown", confidence=0.0)
    make_model: str | None = None
    distinguishing_features: str | None = None
    partial_plate: str | None = None


class ObservedEntity(BaseModel):
    """One visible entity. ``ref`` is a temporary, observation-scoped label."""

    ref: str
    entity_type: str = "unknown"
    entity_type_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    clothing: list[ClothingItem] = Field(default_factory=list)
    vehicle: VehicleAttributes | None = None
    carried_objects: list[AttributeValue] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    movement_direction: str = "unknown"
    visibility_quality: EvidenceQuality = "medium"
    notes: str | None = None


class SceneContext(BaseModel):
    scene_type: str = "unknown"
    lighting: str = "unknown"
    weather: str = "unknown"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class Uncertainty(BaseModel):
    category: str
    description: str = ""


class Provenance(BaseModel):
    vlm_provider: str
    vlm_model: str
    vlm_prompt_version: str
    canonicalizer_provider: str
    canonicalizer_model: str
    canonicalizer_prompt_version: str
    vlm_observation_id: str | None = None
    frame_refs: list[str] = Field(default_factory=list)
    claude_request_id: str | None = None


class CanonicalObservation(BaseModel):
    schema_version: str = SCHEMA_VERSION
    observation_id: str
    video_id: str
    source_name: str = ""
    camera_id: str | None = None
    clip_start_ms: int = 0
    clip_end_ms: int = 0
    observed_at: str | None = None  # ISO-8601, from user-supplied metadata
    location: str | None = None

    scene: SceneContext = SceneContext()
    entities: list[ObservedEntity] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    objects: list[str] = Field(default_factory=list)
    visible_text: list[str] = Field(default_factory=list)
    environment: dict[str, str] = Field(default_factory=dict)

    event_summary: str = ""
    canonical_keywords: list[str] = Field(default_factory=list)
    uncertainties: list[Uncertainty] = Field(default_factory=list)
    evidence_quality: EvidenceQuality = "medium"
    provenance: Provenance

    @field_validator("schema_version")
    @classmethod
    def _supported_schema(cls, v: str) -> str:
        if v not in _SUPPORTED_VERSIONS:
            raise ValueError(f"unsupported schema_version {v!r}; expected one of {_SUPPORTED_VERSIONS!r}")
        return v


def validate_vocabulary(obs: CanonicalObservation, vocab: Vocabulary) -> list[str]:
    """Validate every controlled-vocabulary value; return a list of violations."""
    errors: list[str] = []

    def check(category: str, value: str, where: str) -> None:
        if not vocab.is_valid(category, value):
            errors.append(f"{where}: {value!r} is not in vocabulary category {category!r}")

    check("evidence_quality", obs.evidence_quality, "evidence_quality")
    check("scene_types", obs.scene.scene_type, "scene.scene_type")
    check("lighting_conditions", obs.scene.lighting, "scene.lighting")
    check("weather_conditions", obs.scene.weather, "scene.weather")
    for action in obs.actions:
        check("actions", action, "actions")
    for obj in obs.objects:
        check("carried_objects", obj, "objects")
    for unc in obs.uncertainties:
        check("uncertainty_categories", unc.category, "uncertainties.category")
    for ent in obs.entities:
        where = f"entities[{ent.ref}]"
        check("entity_types", ent.entity_type, f"{where}.entity_type")
        check("movement_directions", ent.movement_direction, f"{where}.movement_direction")
        check("evidence_quality", ent.visibility_quality, f"{where}.visibility_quality")
        for item in ent.clothing:
            check("clothing_categories", item.category, f"{where}.clothing.category")
            check("clothing_colors", item.color, f"{where}.clothing.color")
        if ent.vehicle is not None:
            check("vehicle_types", ent.vehicle.vehicle_type.value, f"{where}.vehicle.vehicle_type")
            check("vehicle_colors", ent.vehicle.color.value, f"{where}.vehicle.color")
        for carried in ent.carried_objects:
            check("carried_objects", carried.value, f"{where}.carried_objects")
    return errors


def canonical_json_schema() -> dict:
    """JSON Schema for the canonical observation (used for docs/export)."""
    return CanonicalObservation.model_json_schema()


def claude_output_schema() -> dict:
    """Constrained-output schema sent to the Claude structured-outputs API.

    The Anthropic structured-outputs endpoint requires additionalProperties:false
    on every object and rejects numeric min/max constraints, so this is a
    simplified projection of the canonical schema. Full validation is always
    re-run locally with Pydantic + vocabulary checks after parsing.
    """
    attribute_value = {
        "type": "object",
        "properties": {"value": {"type": "string"}, "confidence": {"type": "number"}},
        "required": ["value", "confidence"],
        "additionalProperties": False,
    }
    clothing_item = {
        "type": "object",
        "properties": {
            "category": {"type": "string"},
            "color": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["category", "color", "confidence"],
        "additionalProperties": False,
    }
    entity = {
        "type": "object",
        "properties": {
            "ref": {"type": "string"},
            "entity_type": {"type": "string"},
            "entity_type_confidence": {"type": "number"},
            "clothing": {"type": "array", "items": clothing_item},
            "vehicle": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "vehicle_type": attribute_value,
                            "color": attribute_value,
                            "make_model": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                            "distinguishing_features": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                            "partial_plate": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        },
                        "required": ["vehicle_type", "color"],
                        "additionalProperties": False,
                    },
                    {"type": "null"},
                ]
            },
            "carried_objects": {"type": "array", "items": attribute_value},
            "actions": {"type": "array", "items": {"type": "string"}},
            "movement_direction": {"type": "string"},
            "visibility_quality": {
                "type": "string",
                "enum": ["high", "medium", "low", "unusable"],
            },
            "notes": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "required": [
            "ref",
            "entity_type",
            "entity_type_confidence",
            "clothing",
            "vehicle",
            "carried_objects",
            "actions",
            "movement_direction",
            "visibility_quality",
            "notes",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "scene": {
                "type": "object",
                "properties": {
                    "scene_type": {"type": "string"},
                    "lighting": {"type": "string"},
                    "weather": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["scene_type", "lighting", "weather", "confidence"],
                "additionalProperties": False,
            },
            "entities": {"type": "array", "items": entity},
            "actions": {"type": "array", "items": {"type": "string"}},
            "objects": {"type": "array", "items": {"type": "string"}},
            "visible_text": {"type": "array", "items": {"type": "string"}},
            "event_summary": {"type": "string"},
            "canonical_keywords": {"type": "array", "items": {"type": "string"}},
            "uncertainties": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["category", "description"],
                    "additionalProperties": False,
                },
            },
            "evidence_quality": {
                "type": "string",
                "enum": ["high", "medium", "low", "unusable"],
            },
        },
        "required": [
            "scene",
            "entities",
            "actions",
            "objects",
            "visible_text",
            "event_summary",
            "canonical_keywords",
            "uncertainties",
            "evidence_quality",
        ],
        "additionalProperties": False,
    }
