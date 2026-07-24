"""Structured schema for the Cosmos verification stage output.

The verifier only reviews structured evidence — never video frames. The
deterministic Event Association Engine remains authoritative for scores and
gates; the verifier can recommend a status and flag inconsistencies but the
application enforces the allowed statuses and gate outcomes.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

FinalStatus = Literal["CORRELATED", "NOT_CORRELATED", "INSUFFICIENT_EVIDENCE"]
ALLOWED_FINAL_STATUSES: tuple[str, ...] = (
    "CORRELATED",
    "NOT_CORRELATED",
    "INSUFFICIENT_EVIDENCE",
)


class VerificationResult(BaseModel):
    schema_version: str = "1.0.0"
    recommended_status: FinalStatus
    confidence: Literal["high", "medium", "low"]
    conclusion: str
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    uncertainty_statement: str = ""
    human_review_recommended: bool = True
    referenced_observation_ids: list[str] = Field(default_factory=list)
    # Set by the application when the verifier disagrees with the deterministic
    # engine — the deterministic result stands and the flag is surfaced.
    flagged_inconsistency: str | None = None
    provider: str = ""
    model_version: str = ""
    mocked: bool = False


def verification_output_schema() -> dict:
    """Constrained JSON schema given to the reasoning model."""
    return {
        "type": "object",
        "properties": {
            "recommended_status": {
                "type": "string",
                "enum": list(ALLOWED_FINAL_STATUSES),
            },
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "conclusion": {"type": "string"},
            "supporting_evidence": {"type": "array", "items": {"type": "string"}},
            "contradicting_evidence": {"type": "array", "items": {"type": "string"}},
            "missing_evidence": {"type": "array", "items": {"type": "string"}},
            "uncertainty_statement": {"type": "string"},
            "human_review_recommended": {"type": "boolean"},
            "referenced_observation_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "recommended_status",
            "confidence",
            "conclusion",
            "supporting_evidence",
            "contradicting_evidence",
            "missing_evidence",
            "uncertainty_statement",
            "human_review_recommended",
            "referenced_observation_ids",
        ],
        "additionalProperties": False,
    }
