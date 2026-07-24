"""Deterministic mock verification provider (stands in for Cosmos Reason2-8B).

Verifies ONLY the structured evidence package. It derives its recommendation
from the deterministic association result — never from pixels, never randomly —
and is clearly labeled as mocked. The deterministic engine remains
authoritative; this stage explains and sanity-checks it.
"""
from __future__ import annotations

from packages.association.engine import AssociationResult
from packages.schemas.canonical import CanonicalObservation
from packages.schemas.verification import VerificationResult

MOCK_REASONER_MODEL = "mock-verifier/deterministic-1"

_STATUS_SENTENCES = {
    "CORRELATED": (
        "The structured evidence supports a plausible correlation between the two "
        "recorded events: the observations are semantically related and no decisive "
        "contradiction is present."
    ),
    "NOT_CORRELATED": (
        "The structured evidence does not support a correlation between the two "
        "recorded events; the observations diverge on decisive points."
    ),
    "INSUFFICIENT_EVIDENCE": (
        "The available evidence cannot justify either a positive or a negative "
        "correlation between the two recorded events."
    ),
}


class MockReasoningProvider:
    name = "mock"

    def verify(
        self,
        obs_a: CanonicalObservation,
        obs_b: CanonicalObservation,
        association: AssociationResult,
        thresholds: dict,
    ) -> VerificationResult:
        status = association.deterministic_status
        confidence = self._confidence(association)
        conclusion = (
            _STATUS_SENTENCES[status]
            + " Identity of any person or vehicle cannot be established from the "
            "available evidence."
        )
        uncertainty = self._uncertainty_statement(association)
        return VerificationResult(
            recommended_status=status,
            confidence=confidence,
            conclusion=conclusion,
            supporting_evidence=association.supporting_evidence[:6],
            contradicting_evidence=association.contradicting_evidence[:6],
            missing_evidence=association.missing_evidence[:6],
            uncertainty_statement=uncertainty,
            human_review_recommended=not (
                status == "NOT_CORRELATED" and confidence == "high"
            ),
            referenced_observation_ids=[
                association.observation_a_id,
                association.observation_b_id,
            ],
            provider=self.name,
            model_version=MOCK_REASONER_MODEL,
            mocked=True,
        )

    @staticmethod
    def _confidence(assoc: AssociationResult) -> str:
        triggered_rejects = [g for g in assoc.gates if g.triggered and g.action == "reject"]
        if assoc.deterministic_status == "NOT_CORRELATED":
            return "high" if triggered_rejects else "medium"
        if assoc.deterministic_status == "CORRELATED":
            margin = assoc.score - 0.70
            return "high" if margin >= 0.15 and assoc.coverage >= 0.75 else "medium"
        # INSUFFICIENT_EVIDENCE
        return "low"

    @staticmethod
    def _uncertainty_statement(assoc: AssociationResult) -> str:
        bits: list[str] = []
        if assoc.coverage < 1.0:
            bits.append(
                f"only {assoc.coverage:.0%} of scoring components had usable evidence"
            )
        if assoc.missing_evidence:
            bits.append(f"{len(assoc.missing_evidence)} evidence gaps were recorded")
        if assoc.contradictions:
            bits.append(f"{len(assoc.contradictions)} attribute conflicts were recorded")
        if not bits:
            bits.append("all scoring components had usable evidence")
        return (
            "This assessment is based on structured observations only; "
            + "; ".join(bits)
            + ". The association score is a ranking signal, not a calibrated probability."
        )
