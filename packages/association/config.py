"""Versioned association-policy configuration loader."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

GateAction = Literal["reject", "insufficient"]

GATE_NAMES = (
    "temporal_window_exceeded",
    "incompatible_locations",
    "incompatible_entity_types",
    "decisive_attribute_contradiction",
    "insufficient_usable_evidence",
    "missing_required_metadata",
    "invalid_canonical_observation",
)


class ContradictionConfig(BaseModel):
    decisive_confidence: float = 0.80
    decisive_penalty: float = 0.50
    minor_penalty_each: float = 0.06
    minor_penalty_cap: float = 0.24


class TemporalConfig(BaseModel):
    same_window_seconds: float = 1800
    zero_window_seconds: float = 259200
    hard_limit_seconds: float = 604800


class LocationConfig(BaseModel):
    exact_match_score: float = 1.0
    different_score: float = 0.35
    incompatible_pairs: list[list[str]] = Field(default_factory=list)


class ThresholdConfig(BaseModel):
    correlated: float = 0.70
    not_correlated: float = 0.35


class RetrievalConfig(BaseModel):
    top_k: int = 5


class AssociationConfig(BaseModel):
    version: str
    policy_id: str
    weights: dict[str, float]
    contradictions: ContradictionConfig = ContradictionConfig()
    evidence_quality_adjustment: dict[str, float]
    temporal: TemporalConfig = TemporalConfig()
    location: LocationConfig = LocationConfig()
    gates: dict[str, GateAction]
    required_metadata: list[str] = Field(default_factory=list)
    minimum_coverage: float = 0.50
    thresholds: ThresholdConfig = ThresholdConfig()
    minimum_quality_for_correlated: str = "medium"
    retrieval: RetrievalConfig = RetrievalConfig()

    @model_validator(mode="after")
    def _validate(self) -> "AssociationConfig":
        total = sum(self.weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"association weights must sum to 1.0, got {total}")
        for name in self.gates:
            if name not in GATE_NAMES:
                raise ValueError(f"unknown gate {name!r}")
        for q in ("high", "medium", "low", "unusable"):
            if q not in self.evidence_quality_adjustment:
                raise ValueError(f"evidence_quality_adjustment missing {q!r}")
        if not (0 <= self.thresholds.not_correlated <= self.thresholds.correlated <= 1):
            raise ValueError("thresholds must satisfy 0 <= not_correlated <= correlated <= 1")
        return self


def load_association_config(path: str | Path) -> AssociationConfig:
    raw = yaml.safe_load(Path(path).read_text())
    return AssociationConfig(**raw)


@lru_cache
def get_association_config(path: str) -> AssociationConfig:
    return load_association_config(path)
