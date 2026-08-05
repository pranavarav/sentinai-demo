"""Deterministic Event Association Engine.

Given two canonical observations (one per video) plus their semantic embeddings,
this engine:

  1. applies hard eligibility gates,
  2. calculates transparent component scores,
  3. applies contradiction penalties,
  4. adjusts for evidence quality,
  5. produces supporting / contradicting / missing evidence, and
  6. derives the deterministic final-status recommendation from the versioned
     policy configuration.

It never analyzes pixels, never calls a detector or tracker, never establishes
identity, and never asks an LLM to produce its numeric score. Appearance
similarity contributes to an *event association ranking*, not identity proof.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from packages.schemas.canonical import CanonicalObservation, ObservedEntity
from packages.schemas.verification import FinalStatus

from .config import AssociationConfig

_QUALITY_ORDER = {"unusable": 0, "low": 1, "medium": 2, "high": 3}
_SENTINELS = {"unknown", "other", "not_visible", "uncertain", "none_visible"}


class ComponentScore(BaseModel):
    name: str
    weight: float
    scorable: bool
    score: float | None = None
    detail: str = ""


class GateResult(BaseModel):
    name: str
    action: str
    triggered: bool
    detail: str = ""


class AssociationResult(BaseModel):
    config_version: str
    policy_id: str
    observation_a_id: str
    observation_b_id: str
    score: float
    normalized_component_score: float
    contradiction_penalty: float
    evidence_quality_multiplier: float
    coverage: float
    components: list[ComponentScore]
    gates: list[GateResult]
    contradictions: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    deterministic_status: FinalStatus
    status_reason: str


# ── vector helpers ───────────────────────────────────────────────────────────

def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        raise ValueError("embeddings must be same non-zero length")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _jaccard(a: set[str], b: set[str]) -> float | None:
    a = {x for x in a if x not in _SENTINELS}
    b = {x for x in b if x not in _SENTINELS}
    if not a and not b:
        return None
    if not a or not b:
        return None
    union = a | b
    return len(a & b) / len(union)


def _parse_ts(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp, always returning a timezone-aware value.

    Naive timestamps (no offset) are interpreted as UTC so that comparing two
    observations never mixes aware and naive datetimes (which raises TypeError).
    """
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


# ── attribute comparison ─────────────────────────────────────────────────────

def _entity_attribute_sets(ent: ObservedEntity) -> set[str]:
    attrs: set[str] = set()
    for item in ent.clothing:
        if item.color not in _SENTINELS:
            attrs.add(f"clothing_color:{item.color}")
        if item.category not in _SENTINELS:
            attrs.add(f"clothing:{item.category}")
    if ent.vehicle is not None:
        if ent.vehicle.vehicle_type.value not in _SENTINELS:
            attrs.add(f"vehicle_type:{ent.vehicle.vehicle_type.value}")
        if ent.vehicle.color.value not in _SENTINELS:
            attrs.add(f"vehicle_color:{ent.vehicle.color.value}")
    return attrs


def _find_contradictions(
    a: CanonicalObservation, b: CanonicalObservation, cfg: AssociationConfig
) -> tuple[list[str], list[str]]:
    """Return (decisive, minor) attribute contradictions across ALL entities of
    a shared type.

    Entities are NOT paired by arbitrary list order. For each attribute we
    compare the *sets* of observed values on each side and flag a contradiction
    only when NO compatible pairing exists — i.e. no value on side A is
    compatible with any value on side B. This means that if either side leaves
    an attribute open (multiple candidate values, one of which matches), it is
    not treated as a conflict, and unknown values never become negative facts.
    """
    decisive: list[str] = []
    minor: list[str] = []
    threshold = cfg.contradictions.decisive_confidence

    def of_type(obs: CanonicalObservation, etype: str) -> list[ObservedEntity]:
        return [e for e in obs.entities if e.entity_type == etype]

    shared_types = {e.entity_type for e in a.entities if e.entity_type not in _SENTINELS} & {
        e.entity_type for e in b.entities if e.entity_type not in _SENTINELS
    }
    for etype in sorted(shared_types):
        ents_a, ents_b = of_type(a, etype), of_type(b, etype)

        # Vehicle color / type across all vehicles of this type.
        for attr, compat, label in (
            ("color", _colors_compatible, "vehicle color"),
            ("vehicle_type", _exact_compatible, "vehicle type"),
        ):
            vals_a = _vehicle_values(ents_a, attr)
            vals_b = _vehicle_values(ents_b, attr)
            _record(vals_a, vals_b, compat, threshold, label, decisive, minor)

        # Clothing color per shared category across all persons of this type.
        cats_a = _clothing_by_category(ents_a)
        cats_b = _clothing_by_category(ents_b)
        for cat in sorted(set(cats_a) & set(cats_b)):
            _record(cats_a[cat], cats_b[cat], _colors_compatible, threshold,
                    f"clothing color on {cat!r}", decisive, minor)
    return decisive, minor


def _vehicle_values(entities: list[ObservedEntity], attr: str) -> list[tuple[str, float]]:
    """(value, confidence) pairs for a vehicle attribute over all vehicles."""
    out: list[tuple[str, float]] = []
    for e in entities:
        if e.vehicle is None:
            continue
        av = getattr(e.vehicle, attr)
        if av.value not in _SENTINELS:
            out.append((av.value, av.confidence))
    return out


def _clothing_by_category(entities: list[ObservedEntity]) -> dict[str, list[tuple[str, float]]]:
    """category -> [(color, confidence), ...] over all entities."""
    out: dict[str, list[tuple[str, float]]] = {}
    for e in entities:
        for item in e.clothing:
            if item.category in _SENTINELS or item.color in _SENTINELS:
                continue
            out.setdefault(item.category, []).append((item.color, item.confidence))
    return out


def _record(
    vals_a: list[tuple[str, float]],
    vals_b: list[tuple[str, float]],
    compat,
    threshold: float,
    label: str,
    decisive: list[str],
    minor: list[str],
) -> None:
    """Flag a decisive/minor conflict only when no compatible pairing exists."""
    if not vals_a or not vals_b:
        return

    def no_compatible(a_pairs, b_pairs) -> bool:
        return not any(compat(x, y) for x, _ in a_pairs for y, _ in b_pairs)

    confident_a = [(v, c) for v, c in vals_a if c >= threshold]
    confident_b = [(v, c) for v, c in vals_b if c >= threshold]
    names_a = sorted({v for v, _ in vals_a})
    names_b = sorted({v for v, _ in vals_b})
    msg = f"{label} conflict: {names_a} vs {names_b}"

    if confident_a and confident_b and no_compatible(confident_a, confident_b):
        decisive.append(msg)
    elif no_compatible(vals_a, vals_b):
        minor.append(msg)


# Colors that are shade-synonyms of one another (compatible, not conflicting).
_COLOR_SYNONYMS: list[frozenset[str]] = [
    frozenset({"dark", "black"}),
    frozenset({"light", "white"}),
    frozenset({"gray", "silver"}),
]


def _colors_compatible(a: str, b: str) -> bool:
    """Two color labels are compatible iff equal or a known shade-synonym.

    Distinct hues (e.g. blue vs green, red vs white) are NOT compatible.
    """
    if a == b:
        return True
    return any({a, b} <= group for group in _COLOR_SYNONYMS)


def _exact_compatible(a: str, b: str) -> bool:
    return a == b


# ── engine ───────────────────────────────────────────────────────────────────

def associate(
    obs_a: CanonicalObservation,
    obs_b: CanonicalObservation,
    embedding_a: list[float] | None,
    embedding_b: list[float] | None,
    cfg: AssociationConfig,
) -> AssociationResult:
    components: list[ComponentScore] = []
    gates: list[GateResult] = []
    supporting: list[str] = []
    contradicting: list[str] = []
    missing: list[str] = []

    def add_component(name: str, score: float | None, detail: str) -> None:
        weight = cfg.weights.get(name, 0.0)
        components.append(
            ComponentScore(
                name=name, weight=weight, scorable=score is not None,
                score=None if score is None else round(min(1.0, max(0.0, score)), 4),
                detail=detail,
            )
        )

    def add_gate(name: str, triggered: bool, detail: str = "") -> None:
        action = cfg.gates.get(name, "insufficient")
        gates.append(GateResult(name=name, action=action, triggered=triggered, detail=detail))

    # ── semantic similarity ──────────────────────────────────────────────
    if embedding_a and embedding_b:
        sim = max(0.0, cosine_similarity(embedding_a, embedding_b))
        add_component(
            "semantic_similarity", sim,
            f"cosine similarity of canonical-text embeddings = {sim:.3f}",
        )
    else:
        add_component("semantic_similarity", None, "embedding unavailable (degraded retrieval)")
        missing.append("Semantic embedding unavailable for one or both observations")

    # ── entity types ─────────────────────────────────────────────────────
    types_a = {e.entity_type for e in obs_a.entities if e.entity_type not in _SENTINELS}
    types_b = {e.entity_type for e in obs_b.entities if e.entity_type not in _SENTINELS}
    type_jac = _jaccard(types_a, types_b)
    incompatible_types = bool(types_a and types_b and not (types_a & types_b))
    add_gate(
        "incompatible_entity_types", incompatible_types,
        f"no shared entity types between {sorted(types_a)} and {sorted(types_b)}"
        if incompatible_types else "",
    )
    if type_jac is None:
        add_component("entity_type_compatibility", None, "entity types unknown on one or both sides")
        missing.append("Entity type could not be determined for one or both observations")
    else:
        shared = sorted(types_a & types_b)
        add_component(
            "entity_type_compatibility", type_jac,
            f"shared entity types: {shared or 'none'}",
        )
        if shared:
            supporting.append(f"Both observations contain a similar observed entity type: {', '.join(shared)}")
        elif incompatible_types:
            contradicting.append(
                f"Observed entity types do not overlap ({sorted(types_a)} vs {sorted(types_b)})"
            )

    # ── visible attributes ───────────────────────────────────────────────
    attrs_a: set[str] = set().union(*[_entity_attribute_sets(e) for e in obs_a.entities]) if obs_a.entities else set()
    attrs_b: set[str] = set().union(*[_entity_attribute_sets(e) for e in obs_b.entities]) if obs_b.entities else set()
    attr_jac = _jaccard(attrs_a, attrs_b)
    if attr_jac is None:
        add_component("attribute_compatibility", None, "no comparable visible attributes")
        missing.append("Visible attributes were not observable on one or both sides")
    else:
        shared_attrs = sorted(attrs_a & attrs_b)
        add_component(
            "attribute_compatibility", attr_jac,
            f"shared visible attributes: {shared_attrs or 'none'}",
        )
        if shared_attrs:
            supporting.append(
                "Visually consistent attributes: " + ", ".join(a.replace(":", " = ") for a in shared_attrs)
            )

    # ── contradictions ───────────────────────────────────────────────────
    decisive, minor = _find_contradictions(obs_a, obs_b, cfg)
    contradicting.extend(decisive + minor)
    add_gate(
        "decisive_attribute_contradiction", bool(decisive),
        "; ".join(decisive) if decisive else "",
    )
    penalty = 0.0
    if decisive:
        penalty += cfg.contradictions.decisive_penalty
    penalty += min(
        cfg.contradictions.minor_penalty_cap,
        cfg.contradictions.minor_penalty_each * len(minor),
    )

    # ── actions ──────────────────────────────────────────────────────────
    actions_a = set(obs_a.actions) | {a for e in obs_a.entities for a in e.actions}
    actions_b = set(obs_b.actions) | {a for e in obs_b.entities for a in e.actions}
    act_jac = _jaccard(actions_a, actions_b)
    if act_jac is None:
        add_component("action_compatibility", None, "no observable actions on one or both sides")
        missing.append("Actions were not observable on one or both sides")
    else:
        shared_actions = sorted({a for a in actions_a & actions_b if a not in _SENTINELS})
        add_component("action_compatibility", act_jac, f"shared actions: {shared_actions or 'none'}")
        if shared_actions:
            supporting.append("Similar observed behavior: " + ", ".join(shared_actions))

    # ── objects ──────────────────────────────────────────────────────────
    objs_a = set(obs_a.objects) | {o.value for e in obs_a.entities for o in e.carried_objects}
    objs_b = set(obs_b.objects) | {o.value for e in obs_b.entities for o in e.carried_objects}
    obj_jac = _jaccard(objs_a, objs_b)
    if obj_jac is None:
        add_component("object_compatibility", None, "no observable carried objects")
    else:
        shared_objs = sorted({o for o in objs_a & objs_b if o not in _SENTINELS})
        add_component("object_compatibility", obj_jac, f"shared objects: {shared_objs or 'none'}")
        if shared_objs:
            supporting.append("Similar carried/visible objects: " + ", ".join(shared_objs))

    # ── scene ────────────────────────────────────────────────────────────
    scene_parts: list[tuple[str, str, str, float]] = [
        ("scene type", obs_a.scene.scene_type, obs_b.scene.scene_type, 0.70),
        ("lighting", obs_a.scene.lighting, obs_b.scene.lighting, 0.15),
        ("weather", obs_a.scene.weather, obs_b.scene.weather, 0.15),
    ]
    usable = [(n, va, vb, w) for n, va, vb, w in scene_parts
              if va not in _SENTINELS and vb not in _SENTINELS]
    if not usable:
        add_component("scene_compatibility", None, "scene context unknown on one or both sides")
        missing.append("Scene context could not be determined for one or both observations")
    else:
        total_w = sum(w for *_, w in usable)
        score = sum(w * (1.0 if va == vb else 0.0) for _, va, vb, w in usable) / total_w
        matched = [n for n, va, vb, _ in usable if va == vb]
        add_component("scene_compatibility", score, f"matching scene aspects: {matched or 'none'}")
        if any(n == "scene type" and va == vb for n, va, vb, _ in usable):
            supporting.append(f"Both scenes appear consistent with: {obs_a.scene.scene_type}")

    # ── temporal ─────────────────────────────────────────────────────────
    ts_a, ts_b = _parse_ts(obs_a.observed_at), _parse_ts(obs_b.observed_at)
    temporal_exceeded = False
    if ts_a is None or ts_b is None:
        add_component("temporal_compatibility", None, "capture timestamp missing on one or both videos")
        missing.append("Capture timestamp missing for one or both videos")
    else:
        delta = abs((ts_a - ts_b).total_seconds())
        t = cfg.temporal
        if delta > t.hard_limit_seconds:
            temporal_exceeded = True
            score = 0.0
        elif delta <= t.same_window_seconds:
            score = 1.0
        elif delta >= t.zero_window_seconds:
            score = 0.0
        else:
            score = 1.0 - (delta - t.same_window_seconds) / (t.zero_window_seconds - t.same_window_seconds)
        add_component(
            "temporal_compatibility", score,
            f"capture times {delta/3600:.1f} h apart",
        )
        if score >= 0.6:
            supporting.append(f"Events were recorded close in time ({delta/60:.0f} minutes apart)")
        elif temporal_exceeded:
            contradicting.append(
                f"Capture times are {delta/86400:.1f} days apart, beyond the configured hard limit"
            )
    add_gate("temporal_window_exceeded", temporal_exceeded,
             "timestamps exceed the configured temporal hard limit" if temporal_exceeded else "")

    # ── location + camera ──────────────────────────────────────────────────
    loc_a = (obs_a.location or "").strip().lower()
    loc_b = (obs_b.location or "").strip().lower()
    cam_a = (obs_a.camera_id or "").strip().lower()
    cam_b = (obs_b.camera_id or "").strip().lower()
    same_camera = bool(cam_a and cam_b and cam_a == cam_b)
    incompatible_loc = False
    if not loc_a and not loc_b and not same_camera:
        add_component("location_compatibility", None, "location metadata missing on one or both videos")
        missing.append("Location metadata missing for one or both videos")
    else:
        if same_camera:
            score = 1.0
            supporting.append(f"Both videos are from the same camera: {obs_a.camera_id}")
        elif loc_a and loc_b:
            pair = {loc_a, loc_b}
            incompatible_loc = any(set(map(str.lower, p)) == pair for p in cfg.location.incompatible_pairs)
            if incompatible_loc:
                score = 0.0
                contradicting.append(f"Locations {loc_a!r} and {loc_b!r} are configured as incompatible")
            elif loc_a == loc_b:
                score = cfg.location.exact_match_score
                supporting.append(f"Both videos are tagged with the same location: {obs_a.location}")
            else:
                score = cfg.location.different_score
        else:
            score = cfg.location.different_score
        add_component("location_compatibility", score,
                      f"same camera {cam_a!r}" if same_camera
                      else f"locations: {loc_a!r} vs {loc_b!r}")
    add_gate("incompatible_locations", incompatible_loc,
             f"{loc_a!r} vs {loc_b!r}" if incompatible_loc else "")

    # ── evidence quality / metadata gates ────────────────────────────────
    worse_quality = min(
        (obs_a.evidence_quality, obs_b.evidence_quality),
        key=lambda q: _QUALITY_ORDER[q],
    )
    quality_multiplier = cfg.evidence_quality_adjustment[worse_quality]
    unusable = worse_quality == "unusable"
    add_gate("insufficient_usable_evidence", unusable,
             "evidence quality is unusable for one or both observations" if unusable else "")
    if worse_quality in ("low", "unusable"):
        missing.append(f"Visual evidence quality is {worse_quality} for at least one observation")

    missing_meta: list[str] = []
    for field_name in cfg.required_metadata:
        for label, obs in (("A", obs_a), ("B", obs_b)):
            if not getattr(obs, field_name, None):
                missing_meta.append(f"video {label} missing required metadata {field_name!r}")
    add_gate("missing_required_metadata", bool(missing_meta), "; ".join(missing_meta))
    # invalid_canonical_observation is enforced upstream (validation stage);
    # recorded here as an untriggered gate for transparency.
    add_gate("invalid_canonical_observation", False, "")

    # ── aggregate ────────────────────────────────────────────────────────
    scorable = [c for c in components if c.scorable]
    scorable_weight = sum(c.weight for c in scorable)
    coverage = round(scorable_weight, 4)  # weights sum to 1.0 overall
    if scorable_weight > 0:
        normalized = sum(c.weight * (c.score or 0.0) for c in scorable) / scorable_weight
    else:
        normalized = 0.0
    penalized = max(0.0, normalized - penalty)
    final_score = round(min(1.0, max(0.0, penalized * quality_multiplier)), 4)

    # Uncertainty-derived missing evidence
    for label, obs in (("A", obs_a), ("B", obs_b)):
        for unc in obs.uncertainties:
            missing.append(f"Video {label}: {unc.category}" + (f" — {unc.description}" if unc.description else ""))

    status, reason = _decide_status(final_score, coverage, worse_quality, gates, cfg)

    return AssociationResult(
        config_version=cfg.version,
        policy_id=cfg.policy_id,
        observation_a_id=obs_a.observation_id,
        observation_b_id=obs_b.observation_id,
        score=final_score,
        normalized_component_score=round(normalized, 4),
        contradiction_penalty=round(penalty, 4),
        evidence_quality_multiplier=quality_multiplier,
        coverage=coverage,
        components=components,
        gates=gates,
        contradictions=decisive + minor,
        supporting_evidence=supporting,
        contradicting_evidence=contradicting,
        missing_evidence=_dedupe(missing),
        deterministic_status=status,
        status_reason=reason,
    )


def _decide_status(
    score: float,
    coverage: float,
    worse_quality: str,
    gates: list[GateResult],
    cfg: AssociationConfig,
) -> tuple[FinalStatus, str]:
    triggered = [g for g in gates if g.triggered]
    rejects = [g for g in triggered if g.action == "reject"]
    insuffs = [g for g in triggered if g.action == "insufficient"]
    if rejects:
        return "NOT_CORRELATED", (
            "hard gate rejected the candidate: " + ", ".join(g.name for g in rejects)
        )
    if insuffs:
        return "INSUFFICIENT_EVIDENCE", (
            "hard gate forced insufficient evidence: " + ", ".join(g.name for g in insuffs)
        )
    if coverage < cfg.minimum_coverage:
        return "INSUFFICIENT_EVIDENCE", (
            f"evidence coverage {coverage:.2f} below the configured minimum {cfg.minimum_coverage:.2f}"
        )
    if score >= cfg.thresholds.correlated:
        min_q = cfg.minimum_quality_for_correlated
        if _QUALITY_ORDER[worse_quality] < _QUALITY_ORDER[min_q]:
            return "INSUFFICIENT_EVIDENCE", (
                f"score {score:.2f} meets the correlation threshold but evidence quality "
                f"({worse_quality}) is below the required minimum ({min_q})"
            )
        return "CORRELATED", (
            f"score {score:.2f} >= correlation threshold {cfg.thresholds.correlated:.2f} "
            "with sufficient evidence quality and no decisive contradiction"
        )
    if score < cfg.thresholds.not_correlated:
        return "NOT_CORRELATED", (
            f"score {score:.2f} < rejection threshold {cfg.thresholds.not_correlated:.2f} "
            "with sufficient evidence"
        )
    return "INSUFFICIENT_EVIDENCE", (
        f"score {score:.2f} falls in the ambiguous range "
        f"[{cfg.thresholds.not_correlated:.2f}, {cfg.thresholds.correlated:.2f})"
    )


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
