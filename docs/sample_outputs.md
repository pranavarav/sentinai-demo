# Sample outputs

All outputs below are **real, deterministic** results produced by the mock-mode
pipeline (identical every run). Retrieve the full JSON from
`GET /api/analyses/{id}/result`.

## Six seed scenarios (deterministic)

| Scenario | Videos | Score | Triggered gate | Final status |
|---|---|---|---|---|
| Strong plausible correlation | `scenario1_a/b` | ~0.90 | — | **CORRELATED** |
| Clear non-correlation | `scenario2_a/b` | ~0.17 | `incompatible_entity_types` | **NOT_CORRELATED** |
| Insufficient evidence | `scenario3_a/b` | ~0.12 | — (low coverage) | **INSUFFICIENT_EVIDENCE** |
| Conflicting attributes | `scenario4_a/b` | ~0.32 | `decisive_attribute_contradiction` | **NOT_CORRELATED** |
| Missing timestamp/location | `scenario5_a/b` | ~0.57 | — (ambiguous range) | **INSUFFICIENT_EVIDENCE** |
| Low-quality visual evidence | `scenario6_a/b` | 0.00 | `insufficient_usable_evidence` | **INSUFFICIENT_EVIDENCE** |

Scores shift slightly with the optional `camera_id`/`location`/`captured_at`
metadata supplied at upload (they enable the temporal and location components).

## Scenario 1 — CORRELATED (with metadata)

Video A + Video B uploaded with `location=Site 01` and capture times 12 minutes
apart.

### Raw VLM observation (Video A, excerpt)

> Timestamped observations for the sampled clip:
> [0.0s - 4.0s] A person is visible walking toward the camera along a driveway.
> The person appears to be wearing a dark hooded top and dark pants. The person
> appears to carry a backpack on one shoulder. …

### Canonical observation (Video A)

- **event_summary**: "Observed a person wearing a dark hooded_top; observed
  activity: approaching, carrying, looking_around, standing, walking; scene
  appears consistent with a residential entrance. Evidence quality: high."
- **canonical_keywords**: approaching, backpack, carrying, dark, daylight,
  hooded_top, looking_around, pants, person, residential_entrance, standing,
  walking

### Deterministic association

```json
{
  "score": 0.9201,
  "coverage": 1.0,
  "contradiction_penalty": 0.0,
  "evidence_quality_multiplier": 1.0,
  "deterministic_status": "CORRELATED",
  "status_reason": "score 0.92 >= correlation threshold 0.70 with sufficient evidence quality and no decisive contradiction",
  "components": {
    "semantic_similarity": 0.90,
    "entity_type_compatibility": 1.0,
    "attribute_compatibility": 1.0,
    "action_compatibility": 0.5,
    "object_compatibility": 1.0,
    "scene_compatibility": 1.0,
    "temporal_compatibility": 1.0,
    "location_compatibility": 1.0
  },
  "triggered_gates": [],
  "supporting_evidence": [
    "Both observations contain a similar observed entity type: person",
    "Visually consistent attributes: clothing = hooded_top, clothing = pants, clothing_color = dark",
    "Similar observed behavior: carrying, looking_around, walking",
    "Similar carried/visible objects: backpack",
    "Both scenes appear consistent with: residential_entrance",
    "Events were recorded close in time (12 minutes apart)",
    "Both videos are tagged with the same location: Site 01"
  ],
  "contradicting_evidence": [],
  "missing_evidence": ["Video A: distance — subject far from camera"]
}
```

### Verification (Cosmos — mocked)

```json
{
  "recommended_status": "CORRELATED",
  "confidence": "high",
  "conclusion": "The structured evidence supports a plausible correlation between the two recorded events: the observations are semantically related and no decisive contradiction is present. Identity of any person or vehicle cannot be established from the available evidence.",
  "uncertainty_statement": "This assessment is based on structured observations only; 1 evidence gaps were recorded. The association score is a ranking signal, not a calibrated probability.",
  "human_review_recommended": true,
  "mocked": true
}
```

### Versions recorded on the result

```json
{
  "schema_version": "1.0.0",
  "vocabulary_version": "1.0.0",
  "association_policy_version": "1.0.0",
  "association_policy_id": "event-association-v1",
  "embedding_input_version": "1.0.0"
}
```

## Scenario 4 — NOT_CORRELATED via decisive contradiction

`scenario4_a` (a **red** sedan, high confidence) vs `scenario4_b` (a **white**
sedan, high confidence). The `decisive_attribute_contradiction` gate fires
(`vehicle color conflict: 'red' (conf 0.90) vs 'white' (conf 0.90)`), a 0.50
penalty is applied, and the final status is forced to **NOT_CORRELATED**
regardless of the otherwise-high semantic similarity — appearance similarity is
never treated as proof, and a decisive conflict is decisive.

## Scenario 6 — INSUFFICIENT_EVIDENCE via unusable evidence

Both clips report unusable footage. The worse-of-pair evidence quality is
`unusable`, which zeroes the quality multiplier (score 0.00) and triggers the
`insufficient_usable_evidence` gate → **INSUFFICIENT_EVIDENCE**. The system does
not guess.
