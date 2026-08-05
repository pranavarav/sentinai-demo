"""Deterministic embedding-input serialization.

The embedding service only ever receives canonical text derived from the
structured observation — never frames, never raw model prose. The serialization
is versioned: changing this format without bumping EMBEDDING_INPUT_VERSION
would silently change retrieval behavior.
"""
from __future__ import annotations

from packages.schemas.canonical import CanonicalObservation

EMBEDDING_INPUT_VERSION = "1.1.0"

_SENTINELS = {"unknown", "other", "not_visible", "uncertain", "none_visible"}


def build_embedding_text(obs: CanonicalObservation) -> str:
    lines: list[str] = []

    entity_types = sorted({e.entity_type for e in obs.entities if e.entity_type not in _SENTINELS})
    if entity_types:
        lines.append("entity_types: " + ", ".join(entity_types))

    attrs: set[str] = set()
    for ent in obs.entities:
        for item in ent.clothing:
            if item.category not in _SENTINELS:
                color = f"{item.color} " if item.color not in _SENTINELS else ""
                attrs.add(f"{color}{item.category}")
        if ent.vehicle is not None:
            vt, vc = ent.vehicle.vehicle_type.value, ent.vehicle.color.value
            if vt not in _SENTINELS:
                color = f"{vc} " if vc not in _SENTINELS else ""
                attrs.add(f"{color}{vt}")
            if ent.vehicle.make_model:
                attrs.add(f"make_model:{ent.vehicle.make_model}")
            if ent.vehicle.distinguishing_features:
                attrs.add(f"features:{ent.vehicle.distinguishing_features}")
            if ent.vehicle.partial_plate:
                attrs.add(f"plate:{ent.vehicle.partial_plate}")
    if attrs:
        lines.append("appearance: " + ", ".join(sorted(attrs)))

    actions = sorted(
        ({a for a in obs.actions} | {a for e in obs.entities for a in e.actions}) - _SENTINELS
    )
    if actions:
        lines.append("actions: " + ", ".join(actions))

    objects = sorted(
        (set(obs.objects) | {o.value for e in obs.entities for o in e.carried_objects})
        - _SENTINELS
    )
    if objects:
        lines.append("objects: " + ", ".join(objects))

    scene_bits = [
        v
        for v in (obs.scene.scene_type, obs.scene.lighting, obs.scene.weather)
        if v not in _SENTINELS
    ]
    if scene_bits:
        lines.append("scene: " + ", ".join(scene_bits))

    visible = [t for t in obs.visible_text if t.strip()]
    if visible:
        lines.append("visible_text: " + ", ".join(visible))

    entity_notes = [ent.notes for ent in obs.entities if ent.notes and ent.notes.strip()]
    if entity_notes:
        lines.append("notes: " + "; ".join(entity_notes))

    if obs.camera_id:
        lines.append("camera: " + obs.camera_id)
    if obs.location:
        lines.append("location: " + obs.location)

    if obs.canonical_keywords:
        lines.append("keywords: " + ", ".join(sorted(set(obs.canonical_keywords))))
    if obs.event_summary:
        lines.append("summary: " + obs.event_summary)

    return "\n".join(lines) if lines else "empty observation"
