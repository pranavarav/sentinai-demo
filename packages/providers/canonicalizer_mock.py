"""Deterministic mock canonicalization service.

A rule-based text→JSON normalizer that stands in for the Claude API in local
development and tests. It performs real work: extracting controlled-vocabulary
terms from VLM prose, deriving confidences from hedging language, preserving
uncertainty, and emitting the same schema shape the Claude provider returns.
No randomness anywhere.
"""
from __future__ import annotations

import re
import time

from packages.schemas.vocabulary import Vocabulary

from .base import CanonicalizationContext, CanonicalizationMeta
from .prompts import CANONICALIZER_PROMPT_VERSION

MOCK_CANONICALIZER_MODEL = "mock-canonicalizer/deterministic-1"

# Multi-word phrases → vocabulary terms (checked before single words).
_PHRASE_MAP: dict[str, tuple[str, str]] = {
    # phrase: (category, term)
    "hooded top": ("clothing_categories", "hooded_top"),
    "t-shirt": ("clothing_categories", "t_shirt"),
    "slow pass": ("actions", "slow_pass"),
    "temporary stop": ("actions", "temporary_stop"),
    "looking around": ("actions", "looking_around"),
    "picking up": ("actions", "picking_up_object"),
    "rectangular object": ("carried_objects", "rectangular_object"),
    "residential entrance": ("scene_types", "residential_entrance"),
    "parking lot": ("scene_types", "parking_lot"),
    "building perimeter": ("scene_types", "building_perimeter"),
    "loading dock": ("scene_types", "loading_dock"),
    "artificial light": ("lighting_conditions", "artificial_light"),
    "low light": ("lighting_conditions", "low_light"),
}

_ACTION_WORDS = {
    "walking": "walking", "walks": "walking", "running": "running", "runs": "running",
    "standing": "standing", "stands": "standing", "loitering": "loitering",
    "entering": "entering", "enters": "entering", "exiting": "exiting", "exits": "exiting",
    "approaching": "approaching", "approaches": "approaching", "carrying": "carrying",
    "carry": "carrying", "carries": "carrying", "parking": "parking", "driving": "driving",
    "waiting": "waiting", "crouching": "crouching", "climbing": "climbing",
    "knocking": "knocking", "riding": "riding", "reversing": "reversing",
}

_VEHICLE_WORDS = {"sedan", "suv", "van", "truck", "pickup", "bus", "motorcycle",
                  "bicycle", "hatchback", "scooter"}
_CLOTHING_WORDS = {"jacket", "coat", "sweater", "shirt", "pants", "jeans", "shorts",
                   "skirt", "dress", "hat", "cap", "helmet", "mask", "shoes", "boots",
                   "gloves"}
_COLOR_WORDS = {"black", "white", "gray", "silver", "red", "blue", "green", "yellow",
                "orange", "brown", "purple", "pink", "dark", "light"}
_CARRIED_WORDS = {"backpack", "bag", "box", "tool", "phone", "umbrella", "package",
                  "ladder", "case"}
_SCENE_WORDS = {"street", "alley", "gate", "lobby", "hallway", "storefront", "park",
                "driveway", "stairwell", "garage"}
_LIGHT_WORDS = {"daylight", "night", "dusk", "dawn"}
_WEATHER_WORDS = {"clear", "rain", "snow", "fog", "overcast"}
_DIRECTION_PHRASES = {
    "toward the camera": "toward_camera",
    "away from the camera": "away_from_camera",
    "left to right": "left_to_right",
    "right to left": "right_to_left",
}
_UNCERTAINTY_TRIGGERS = {
    "occlu": ("occlusion", "occlusion noted by the VLM"),
    "low resolution": ("low_resolution", "low resolution noted by the VLM"),
    "low light": ("poor_lighting", "low-light conditions noted by the VLM"),
    "blur": ("motion_blur", "motion blur noted by the VLM"),
    "distance": ("distance", "subject far from camera"),
    "partially visible": ("partial_view", "subject partially visible"),
    "backlighting": ("poor_lighting", "backlighting noted by the VLM"),
    "overexposed": ("poor_lighting", "overexposure noted by the VLM"),
    "uncertain": ("ambiguous_object", "attribute reported as uncertain"),
}
# Phrases meaning the VLM could not classify entities at all.
_UNCLASSIFIABLE = (
    "entity type is uncertain",
    "cannot be confirmed",
    "cannot be classified",
    "cannot be reliably distinguished",
    "entity type is unknown",
)


class MockCanonicalizerProvider:
    name = "mock"

    def __init__(self, vocabulary: Vocabulary):
        self._vocab = vocabulary

    def canonicalize(
        self,
        vlm_text: str,
        ctx: CanonicalizationContext,
        repair_errors: list[str] | None = None,
    ) -> tuple[dict, CanonicalizationMeta]:
        started = time.monotonic()
        text = vlm_text.lower()

        evidence_quality = self._extract_quality(text)
        uncertainties = self._extract_uncertainties(text)
        scene = self._extract_scene(text)
        # Strip negated-entity sentences ("no people are visible", "no vehicles
        # are visible") so negations never become positive observations.
        entity_text = re.sub(
            r"no (?:people|person|persons|vehicles?|animals?|entities)[^.]*\.", "", text
        )
        actions = self._extract_actions(entity_text)
        entities = self._extract_entities(entity_text, actions, evidence_quality)
        objects = sorted({o["value"] for e in entities for o in e["carried_objects"]
                          if o["value"] not in ("unknown", "none_visible")})

        keywords = self._keywords(scene, actions, entities, objects)
        summary = self._summary(scene, actions, entities, objects, evidence_quality)

        payload = {
            "scene": scene,
            "entities": entities,
            "actions": actions,
            "objects": objects,
            "visible_text": [],
            "event_summary": summary,
            "canonical_keywords": keywords,
            "uncertainties": uncertainties,
            "evidence_quality": evidence_quality,
        }
        meta = CanonicalizationMeta(
            provider=self.name,
            model_version=MOCK_CANONICALIZER_MODEL,
            prompt_version=CANONICALIZER_PROMPT_VERSION,
            retry_count=1 if repair_errors else 0,
            latency_ms=int((time.monotonic() - started) * 1000),
            mocked=True,
        )
        return payload, meta

    # ── extraction helpers ───────────────────────────────────────────────

    @staticmethod
    def _extract_quality(text: str) -> str:
        if "quality is unusable" in text or "unusable for analysis" in text:
            return "unusable"
        if "quality is low" in text:
            return "low"
        if "quality is high" in text:
            return "high"
        return "medium"

    @staticmethod
    def _confidence(text: str, term: str) -> float:
        """Confidence from hedging language near the term (deterministic)."""
        idx = text.find(term)
        window = text[max(0, idx - 80): idx + 80] if idx >= 0 else text
        if "clearly" in window or "high confidence" in window:
            return 0.9
        if "uncertain" in window or "may be" in window:
            return 0.4
        return 0.7

    def _extract_uncertainties(self, text: str) -> list[dict]:
        found: dict[str, str] = {}
        for trigger, (category, description) in _UNCERTAINTY_TRIGGERS.items():
            if trigger in text:
                found.setdefault(category, description)
        return [{"category": c, "description": d} for c, d in sorted(found.items())]

    def _extract_scene(self, text: str) -> dict:
        scene_type = "unknown"
        for phrase, (cat, term) in _PHRASE_MAP.items():
            if cat == "scene_types" and phrase in text:
                scene_type = term
                break
        if scene_type == "unknown":
            for word in sorted(_SCENE_WORDS):
                if re.search(rf"\b{word}\b", text):
                    scene_type = word
                    break
        lighting = "unknown"
        for phrase, (cat, term) in _PHRASE_MAP.items():
            if cat == "lighting_conditions" and phrase in text:
                lighting = term
                break
        if lighting == "unknown":
            for word in sorted(_LIGHT_WORDS):
                if re.search(rf"\b{word}\b", text):
                    lighting = word
                    break
        weather = "unknown"
        for word in sorted(_WEATHER_WORDS):
            if re.search(rf"\bweather appears {word}\b|\b{word} weather\b|\bappears {word}\b", text):
                weather = word
                break
        confidence = 0.8 if scene_type != "unknown" else 0.3
        return {"scene_type": scene_type, "lighting": lighting, "weather": weather,
                "confidence": confidence}

    def _extract_actions(self, text: str) -> list[str]:
        actions: set[str] = set()
        for phrase, (cat, term) in _PHRASE_MAP.items():
            if cat == "actions" and phrase in text:
                actions.add(term)
        for word, term in _ACTION_WORDS.items():
            if re.search(rf"\b{word}\b", text):
                actions.add(term)
        return sorted(actions)

    def _extract_entities(self, text: str, actions: list[str], quality: str) -> list[dict]:
        entities: list[dict] = []

        if any(p in text for p in _UNCLASSIFIABLE):
            entities.append(self._entity("entity_1", "unknown", 0.2, quality))
            return entities

        # People
        person_count = 0
        if re.search(r"\btwo people\b", text):
            person_count = 2
        elif re.search(r"\bperson\b|\bpeople\b|\brider\b|\bfigure\b", text):
            person_count = 1
        for i in range(person_count):
            ent = self._entity(f"person_{i+1}", "person",
                               self._confidence(text, "person"), quality)
            ent["clothing"] = self._extract_clothing(text)
            ent["carried_objects"] = self._extract_carried(text)
            ent["actions"] = [a for a in actions if a not in ("driving", "parking", "reversing", "slow_pass")]
            ent["movement_direction"] = self._extract_direction(text)
            entities.append(ent)

        # Vehicles
        for word in sorted(_VEHICLE_WORDS):
            if re.search(rf"\b{word}\b", text):
                ent = self._entity(f"vehicle_{len([e for e in entities if e['entity_type']=='vehicle'])+1}",
                                   "vehicle", self._confidence(text, word), quality)
                color = self._color_before(text, word)
                ent["vehicle"] = {
                    "vehicle_type": {"value": word, "confidence": self._confidence(text, word)},
                    "color": {"value": color,
                              "confidence": self._confidence(text, f"{color} {word}") if color != "unknown" else 0.0},
                }
                ent["actions"] = [a for a in actions if a in
                                  ("driving", "parking", "reversing", "slow_pass", "temporary_stop", "waiting")]
                ent["movement_direction"] = self._extract_direction(text)
                entities.append(ent)
                break  # one vehicle entity per observation in the mock

        # Animals
        if re.search(r"\bdog\b|\banimal\b|\bcat\b", text):
            entities.append(self._entity("animal_1", "animal", 0.7, quality))

        if not entities:
            # Nothing observed — an empty scene is valid.
            return entities
        return entities

    @staticmethod
    def _entity(ref: str, etype: str, confidence: float, quality: str) -> dict:
        return {
            "ref": ref,
            "entity_type": etype,
            "entity_type_confidence": confidence,
            "clothing": [],
            "vehicle": None,
            "carried_objects": [],
            "actions": [],
            "movement_direction": "unknown",
            "visibility_quality": quality if quality != "unusable" else "unusable",
            "notes": None,
        }

    def _extract_clothing(self, text: str) -> list[dict]:
        items: list[dict] = []
        seen: set[str] = set()
        # phrase-mapped categories first (e.g. "dark hooded top")
        for phrase, (cat, term) in _PHRASE_MAP.items():
            if cat != "clothing_categories" or phrase not in text:
                continue
            color = self._color_before(text, phrase)
            if term not in seen:
                seen.add(term)
                items.append({"category": term, "color": color,
                              "confidence": self._confidence(text, phrase)})
        for word in sorted(_CLOTHING_WORDS):
            if re.search(rf"\b{word}\b", text) and word not in seen:
                seen.add(word)
                items.append({"category": word, "color": self._color_before(text, word),
                              "confidence": self._confidence(text, word)})
        return items

    def _extract_carried(self, text: str) -> list[dict]:
        out = []
        for word in sorted(_CARRIED_WORDS):
            if re.search(rf"\b{word}\b", text):
                out.append({"value": word, "confidence": self._confidence(text, word)})
        return out

    @staticmethod
    def _color_before(text: str, term: str) -> str:
        """Find a color word immediately preceding the term (e.g. 'white van')."""
        m = re.search(rf"(\w[\w-]*)\s+{re.escape(term)}", text)
        if m and m.group(1) in _COLOR_WORDS:
            return m.group(1)
        return "unknown"

    @staticmethod
    def _extract_direction(text: str) -> str:
        for phrase, term in _DIRECTION_PHRASES.items():
            if phrase in text:
                return term
        return "unknown"

    def _keywords(self, scene: dict, actions: list[str], entities: list[dict],
                  objects: list[str]) -> list[str]:
        kws: set[str] = set(actions) | set(objects)
        if scene["scene_type"] != "unknown":
            kws.add(scene["scene_type"])
        if scene["lighting"] != "unknown":
            kws.add(scene["lighting"])
        for ent in entities:
            if ent["entity_type"] != "unknown":
                kws.add(ent["entity_type"])
            for item in ent["clothing"]:
                kws.add(item["category"])
                if item["color"] != "unknown":
                    kws.add(item["color"])
            if ent["vehicle"]:
                if ent["vehicle"]["vehicle_type"]["value"] != "unknown":
                    kws.add(ent["vehicle"]["vehicle_type"]["value"])
                if ent["vehicle"]["color"]["value"] != "unknown":
                    kws.add(ent["vehicle"]["color"]["value"])
        return sorted(kws)

    def _summary(self, scene: dict, actions: list[str], entities: list[dict],
                 objects: list[str], quality: str) -> str:
        if not entities:
            base = "No entities were observed during the sampled interval"
        else:
            parts = []
            for ent in entities:
                desc = ent["entity_type"]
                if ent["vehicle"] and ent["vehicle"]["color"]["value"] != "unknown":
                    desc = f"{ent['vehicle']['color']['value']} {ent['vehicle']['vehicle_type']['value']}"
                elif ent["clothing"]:
                    c = ent["clothing"][0]
                    color = f"{c['color']} " if c["color"] != "unknown" else ""
                    desc = f"{ent['entity_type']} wearing a {color}{c['category']}"
                parts.append(f"a {desc}" if desc != "unknown" else "an entity of uncertain type")
            base = "Observed " + " and ".join(parts)
        if actions:
            base += f"; observed activity: {', '.join(actions)}"
        if scene["scene_type"] != "unknown":
            base += f"; scene appears consistent with a {scene['scene_type'].replace('_', ' ')}"
        base += f". Evidence quality: {quality}."
        return base
