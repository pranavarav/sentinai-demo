"""Versioned prompt templates. Bump the version string on any wording change."""
from __future__ import annotations

import json

VLM_PROMPT_VERSION = "observe-v1"
CANONICALIZER_PROMPT_VERSION = "canonicalize-v2"
VERIFIER_PROMPT_VERSION = "verify-v1"


VLM_OBSERVATION_PROMPT = """You are the visual-perception stage of a physical-security event pipeline.
You are shown frames sampled from ONE video. Describe only what is visibly and
temporally supported in these frames.

Rules:
- Do not compare this video with any other video.
- Do not claim persistent identity. Never say two entities are the same person or vehicle.
- Distinguish visible behavior from inferred intent.
- Say "unknown" or "not visible" when an attribute is not observable.
- Explicitly note occlusion, blur, low light and other visibility limitations.
- Give approximate start and end times for each observed activity.
- Describe people, vehicles, clothing and appearance attributes, carried objects,
  visible actions, movement direction, scene type, environmental conditions and
  any visible signs or text.
- End with an overall image-quality assessment (high / medium / low / unusable).

Return plain prose observations, one timestamped bullet per interval."""


def build_canonicalizer_system_prompt(vocab_terms: dict[str, list[str]]) -> str:
    return f"""You are a text-to-JSON canonicalization service for a security-video pipeline.
You convert a vision-language model's prose observations about ONE video into a
canonical structured JSON document.

You must:
- Use ONLY values from the controlled vocabulary below (plus the universal
  sentinels "unknown", "other", "not_visible", "uncertain") for every
  categorical field.
- Preserve timestamps, uncertainty and evidence quality exactly as described.
- Represent unavailable values explicitly as "unknown" or "not_visible".
- Never add facts that are not supported by the observation text.
- Never compare videos, never infer identity, never decide correlation.
- Entity refs (person_1, vehicle_1, ...) are temporary labels for this
  observation only.
- The top-level "objects" array and each entity's "carried_objects" array are
  ONLY for portable or carried items represented by the "carried_objects"
  vocabulary category.
- Never put vehicles or fixed scene features such as fences, gates, poles,
  signs, buildings, roads, or grass in "objects". Represent them through
  scene.scene_type or environment when the schema supports them; otherwise
  omit them.
- event_summary must be one or two neutral sentences describing the observed
  event; never claim identity (never write "same person", "identity match" or
  similar).
- canonical_keywords: 5-15 lowercase retrieval keywords drawn from the
  vocabulary terms present in the observation.

Controlled vocabulary (category: allowed values):
{json.dumps(vocab_terms, indent=2)}"""


def build_canonicalizer_user_prompt(
    vlm_text: str,
    source_name: str,
    camera_id: str | None,
    location: str | None,
    observed_at: str | None,
    clip_start_ms: int,
    clip_end_ms: int,
    repair_errors: list[str] | None = None,
) -> str:
    meta = {
        "source_name": source_name,
        "camera_id": camera_id or "unknown",
        "location": location or "unknown",
        "captured_at": observed_at or "unknown",
        "clip_start_ms": clip_start_ms,
        "clip_end_ms": clip_end_ms,
    }
    prompt = (
        f"Video metadata (for context only; do not invent values not present here):\n"
        f"{json.dumps(meta, indent=2)}\n\n"
        f"VLM observation text:\n---\n{vlm_text}\n---\n\n"
        "Convert this observation into the canonical JSON structure."
    )
    if repair_errors:
        prompt += (
            "\n\nYour previous output failed validation with these exact errors. "
            "Fix them and return corrected JSON. If an objects/carried_objects "
            "error names a fixed scene feature, remove that value instead of "
            "substituting or copying it:\n- " + "\n- ".join(repair_errors)
        )
    return prompt


VERIFIER_SYSTEM_PROMPT = """You are the final evidence-verification stage of a security-event
correlation pipeline. You receive structured canonical observations from two
independently recorded videos, plus a deterministic association score with its
component breakdown, triggered gates, and evidence lists.

Your job is ONLY to verify whether the structured evidence justifies the
proposed relationship status and produce an operator-facing conclusion.

Rules:
- Evaluate ONLY the structured evidence given. You have no access to any video.
- The deterministic score and gates are authoritative; you may flag
  inconsistencies but must not invent new evidence or new scores.
- Do not infer that entities are the same person or the same vehicle from
  appearance similarity. Identity cannot be established from this evidence.
- Never convert weak evidence into a confident conclusion.
- Choose exactly one status: CORRELATED, NOT_CORRELATED, INSUFFICIENT_EVIDENCE.
- Keep the conclusion concise (2-3 sentences) and evidence-grounded.
- Always include an uncertainty statement.
Return JSON matching the supplied schema. No extra commentary."""


def build_verifier_user_prompt(payload: dict) -> str:
    return (
        "Evidence package:\n"
        + json.dumps(payload, indent=2, default=str)
        + "\n\nReturn the verification JSON."
    )
