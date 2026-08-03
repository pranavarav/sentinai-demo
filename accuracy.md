# SentinAI — Fundamental Logic

## What It Does

SentinAI answers one question: **are these two independently recorded videos showing the same real-world event?**

It never identifies who or what is in the video. It only determines whether two observations are semantically related.

Three possible outputs: `CORRELATED`, `NOT_CORRELATED`, `INSUFFICIENT_EVIDENCE`.

---

## How It Works

### Stage 1: Observation Extraction (per-video)

Each video goes through an independent pipeline:

1. **Validate** — ffprobe confirms the file is a real video, checks duration/resolution
2. **Sample** — Extract N evenly-spaced JPEG frames from the video
3. **VLM Analysis** — A vision-language model (Cosmos-Reason2-8B on Modal) looks at the frames and produces free-form prose describing what it observes: scene type, entities, actions, attributes, objects, environmental conditions
4. **Canonicalize** — Claude (Sonnet 4.6) normalizes the prose into structured JSON using a controlled vocabulary. Fixed categories: entity types, actions, attributes, scene descriptors, carried objects. This eliminates synonyms and forces consistent terminology across all observations
5. **Embed** — The canonical text is embedded into a vector (Qwen3-VL-Embedding-8B, 4096-d). This captures semantic meaning in a way that enables fast similarity comparison

### Stage 2: Association (between two videos)

Once both videos reach READY, a **deterministic scoring engine** (no LLM) evaluates their relationship:

#### 8 Weighted Components

| Component | Weight | What It Measures |
|-----------|--------|-----------------|
| semantic_similarity | 0.30 | Cosine similarity between embedding vectors |
| attribute_compatibility | 0.15 | Do visible attributes (clothing color, size, gait) match? |
| entity_type_compatibility | 0.10 | Same kind of entity? (person vs vehicle vs animal) |
| action_compatibility | 0.10 | Compatible actions? (walking vs running vs stationary) |
| scene_compatibility | 0.10 | Same scene type? (parking lot, corridor, intersection) |
| temporal_compatibility | 0.10 | Are timestamps within a plausible window? |
| location_compatibility | 0.10 | Same or nearby location metadata? |
| object_compatibility | 0.05 | Same carried objects? (backpack, bag, umbrella) |

#### Scoring Formula

```
weighted_sum   = sum(weight_i * score_i) for all scorable components
normalized     = weighted_sum / sum(weights of scorable components)
penalized      = max(0, normalized - contradiction_penalty)
final_score    = clamp(penalized * evidence_quality_multiplier, 0, 1)
```

The `evidence_quality_multiplier` is key — if the VLM flagged issues (blur, occlusion, bad lighting), the score gets suppressed regardless of how high the raw match is. This prevents false positives from low-quality footage.

#### 7 Hard Gates (override everything)

Before the score even matters, hard gates can force a verdict:

- **temporal_window_exceeded** → timestamps too far apart → NOT_CORRELATED
- **incompatible_locations** → contradictory locations → NOT_CORRELATED
- **incompatible_entity_types** → person vs vehicle → NOT_CORRELATED
- **decisive_attribute_contradiction** → e.g. red jacket vs blue jacket, with high confidence → NOT_CORRELATED
- **insufficient_usable_evidence** → VLM couldn't extract enough from frames → INSUFFICIENT_EVIDENCE
- **missing_required_metadata** → canonical observation is incomplete → INSUFFICIENT_EVIDENCE
- **invalid_canonical_observation** → failed schema validation → INSUFFICIENT_EVIDENCE

#### Verdict Policy

1. Gates decide first (hard override, no appeal)
2. Coverage below 50% → INSUFFICIENT_EVIDENCE (not enough components were scorable)
3. Score >= 0.70 with sufficient evidence quality → CORRELATED
4. Score < 0.35 → NOT_CORRELATED
5. Everything in between → INSUFFICIENT_EVIDENCE

### Stage 3: Verification (optional, for pairwise compare)

For the Compare flow (not Library), a reasoning model reviews the deterministic verdict with access to both canonical observations + the scoring breakdown. It can agree, disagree, or flag edge cases. This is advisory — it doesn't override gates.

---

## Why This Architecture

**LLMs observe. Code decides.**

The VLM and canonicalizer are used strictly for perception — converting visual information into structured data. The actual correlation decision is made by deterministic application code with explicit weights, thresholds, and gates.

This means:
- Scoring is reproducible and auditable (same inputs → same output, always)
- You can tune weights and thresholds without retraining anything
- Gates enforce hard constraints that no amount of "similarity" can override
- False positive rate is controlled by evidence quality multipliers and coverage minimums
- The system fails safe — when in doubt, it says INSUFFICIENT_EVIDENCE, never CORRELATED

**Controlled vocabulary prevents drift.** Without canonicalization, the same person could be described as "wearing a red coat", "in a crimson jacket", "red outerwear" — all meaning the same thing but looking different to a simple comparison. The canonicalizer maps everything to a fixed vocabulary so attribute matching is reliable.

**Embedding captures what structured fields miss.** The 8 components handle known dimensions (color, entity type, action). The embedding vector captures overall semantic similarity that isn't covered by explicit fields — subtle contextual cues, scene composition, behavioral patterns.

---

## Accuracy Characteristics

| Scenario | Expected Behavior |
|----------|------------------|
| Same event, good footage from two angles | CORRELATED (high semantic sim + matching attributes) |
| Same event, one camera has bad footage | INSUFFICIENT_EVIDENCE (quality gate suppresses score) |
| Different events, same location | NOT_CORRELATED or INSUFFICIENT_EVIDENCE (attributes won't match) |
| Same person, different events | NOT_CORRELATED (temporal gate, different actions/context) |
| Ambiguous / partial overlap | INSUFFICIENT_EVIDENCE (coverage too low or middle-ground score) |

The system is deliberately conservative. It would rather say "I don't know" than produce a false correlation.
