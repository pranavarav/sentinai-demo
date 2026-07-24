# Architecture

## Pipeline

```
Video A + Video B
  │
  ├── deterministic sampling      packages/media.py          ffprobe/ffmpeg only
  │        · validate (mime/size/duration), probe metadata
  │        · sample N evenly-spaced frames, resize, encode JPEG, thumbnail
  │        · NO detection / tracking / segmentation / classification
  │
  ├── VLM observation             providers/vlm_*            Qwen3-VL-8B (Modal) | mock
  │        · one video at a time, frames only
  │        · grounded, hedged, timestamped prose; no cross-video, no identity
  │
  ├── canonicalization            providers/canonicalizer_*  Claude Haiku 4.5 | mock
  │        · text → canonical JSON, controlled vocabulary
  │        · Structured Outputs + local Pydantic + vocab validation + repair
  │        · never sees frames/embeddings/scores/the other video
  │
  ├── embedding                   providers/embedding_*       BGE-M3 (Modal) | mock
  │        · canonical text only (deterministic serialization)
  │
  ├── Event Association Engine     packages/association/       deterministic (app code)
  │        · hard gates · component scores · contradiction penalties
  │        · evidence-quality adjustment · coverage · status decision
  │        · authoritative for score, gates and final status
  │
  └── verification                 providers/reasoner_*        Cosmos-Reason2-8B | mock
           · structured evidence only, never video
           · 3-state recommendation + operator conclusion
           · may flag inconsistency, cannot override the engine
  →  CORRELATED | NOT_CORRELATED | INSUFFICIENT_EVIDENCE
```

## Component responsibilities (strictly separated)

| Component | Owns | Must not |
|---|---|---|
| API (`apps/api`) | uploads, reads, validation, health, demo reset | long-running inference |
| Worker (`workers`) | stage orchestration, retries, stage state | UI rendering |
| Media (`packages/media`) | ffprobe/ffmpeg preprocessing | any visual inference |
| VLM provider | visible-evidence observation of one video | cross-video / identity claims |
| Canonicalizer | text → canonical JSON, vocabulary mapping | visual analysis, comparison, identity, scoring |
| Embedding provider | canonical-text embeddings | receiving frames |
| Event Association Engine | filters, scoring, gates, evidence, status | pixels, detectors, ReID, LLM-generated scores |
| Reasoner | 3-state evidence conclusion | changing scores, ignoring gates, inventing evidence, identity |
| Database | durable source of truth, audit, stage runs | media bytes |
| Object store | videos, frames, thumbnails | canonical metadata |

## Data model (`packages/db/models.py`)

| Table | Purpose |
|---|---|
| `analyses` | one two-video comparison: lifecycle, retrieval, association, verification, latencies, versions |
| `videos` | per-video immutable metadata + independent pipeline stage/progress |
| `vlm_observations` | raw VLM output (persisted before normalization) + provenance |
| `canonical_observations` | canonical JSON payload + validation result + provenance |
| `embeddings` | 1024-d vector + embedding input text + model/input versions |
| `stage_runs` | per-stage audit: attempt, idempotency key, timing, status, error |

## Stage machine

Per-video (tracked independently for A and B):
`UPLOADED → VALIDATING → SAMPLING → VLM_ANALYSIS → CANONICALIZING → EMBEDDING → READY | FAILED`

Per-analysis (once both videos are READY):
`RETRIEVING → SCORING → VERIFYING → COMPLETED | FAILED`

- Each stage commits its output and completion atomically.
- Idempotency key: `subject_id:stage:input_hash:attempt`. Completed stages are
  skipped on re-entry, making the pipeline restart-safe.
- Bounded retries with backoff for transient/recoverable errors.
- Degraded modes: embedding outage → lexical/concept-only scoring; verifier
  outage → deterministic result preserved, verification marked unavailable.

## Event Association Engine scoring (`config/association.v1.yaml`)

```
weighted_sum   = Σ weightᵢ · scoreᵢ   (over components with usable evidence)
normalized     = weighted_sum / Σ weightᵢ(scorable)
penalized      = max(0, normalized − contradiction_penalty)
final_score    = clamp(penalized · evidence_quality_multiplier, 0, 1)
```

Components (weights sum to 1.0): semantic similarity (0.30), entity-type (0.10),
visible-attribute (0.15), action (0.10), object (0.05), scene (0.10), temporal
(0.10), location (0.10).

Hard gates: temporal window exceeded, incompatible locations, incompatible
entity types, decisive attribute contradiction (all → NOT_CORRELATED);
insufficient usable evidence, missing required metadata, invalid canonical
observation (→ INSUFFICIENT_EVIDENCE).

Status policy: gates decide first; else coverage below minimum →
INSUFFICIENT_EVIDENCE; else score ≥ 0.70 (with sufficient quality) → CORRELATED;
score < 0.35 → NOT_CORRELATED; otherwise the ambiguous middle →
INSUFFICIENT_EVIDENCE.

## Versioning

Everything that affects behavior is versioned and recorded on each result:
schema (1.0.0), controlled vocabulary (1.0.0), association policy (1.0.0),
embedding-input serialization (1.0.0), plus per-stage model/prompt versions in
provenance. Raw model outputs are preserved (`vlm_observations`,
`canonical_observations`).
