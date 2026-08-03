# SentinAI System Context

## What This Is

SentinAI is a physical security intelligence layer that correlates events across cameras and time. It watches video feeds, extracts structured observations, and determines whether independently recorded events are semantically related — without ever identifying people or vehicles by identity.

The system produces exactly one of three verdicts: **CORRELATED**, **NOT_CORRELATED**, or **INSUFFICIENT_EVIDENCE**.

---

## Architecture Overview

```
                         ┌──────────────────────────────────────┐
                         │           Frontend (UI)              │
                         │  copy_UI.html served at /ui          │
                         │  OR React app at :5173               │
                         └───────────────┬─────────────────────┘
                                         │ HTTP
                         ┌───────────────▼─────────────────────┐
                         │      FastAPI Server (:8000)          │
                         │      apps/api/main.py                │
                         └───────────────┬─────────────────────┘
                                         │
                    ┌────────────────────┼────────────────────┐
                    │                    │                    │
           ┌────────▼──────┐   ┌────────▼──────┐   ┌────────▼──────┐
           │  Pairwise API  │   │  Library API  │   │  Demo Reset   │
           │  /api/analyses │   │  /api/library │   │  /api/demo/   │
           └────────┬──────┘   └────────┬──────┘   └───────────────┘
                    │                    │
                    └────────┬───────────┘
                             │
                    ┌────────▼──────────────────┐
                    │   Background Worker        │
                    │   workers/worker.py        │
                    │   (polls DB, drives stages)│
                    └────────┬──────────────────┘
                             │
              ┌──────────────┼──────────────────────┐
              │              │                      │
     ┌────────▼────┐  ┌─────▼──────┐  ┌───────────▼───────────┐
     │  Pipeline   │  │  Library    │  │  Association Engine   │
     │  (pairwise) │  │  Pipeline   │  │  packages/association │
     │  workers/   │  │  workers/   │  │  (deterministic)      │
     │  pipeline.py│  │  library_   │  └───────────────────────┘
     └─────────────┘  │  pipeline.py│
                      └─────────────┘
```

---

## Two Modes of Operation

### 1. Pairwise Compare

Upload Video A + Video B. The system processes each independently through the pipeline, then runs the association engine to determine if they're related.

**Flow:**
```
POST /api/analyses              → create job
POST /api/analyses/:id/videos/a → upload video A
POST /api/analyses/:id/videos/b → upload video B
POST /api/analyses/:id/start    → kick off pipeline
GET  /api/analyses/:id          → poll status
GET  /api/analyses/:id/result   → get verdict + scoring breakdown
```

### 2. Library (Persistent Memory)

Upload single videos into a persistent store. Each video is processed independently, then auto-matched against all previously stored videos.

**Flow:**
```
POST /api/library/upload        → upload single video
GET  /api/library               → list all stored videos
GET  /api/library/:id           → get video details
GET  /api/library/:id/thumbnail → get thumbnail JPEG
GET  /api/library/:id/matches   → get ranked matches with verdicts
```

---

## Pipeline Stages (Per-Video)

Both pairwise and library videos go through the same stages:

```
UPLOADED → VALIDATING → SAMPLING → VLM_ANALYSIS → CANONICALIZING → EMBEDDING → READY
```

| Stage | What Happens | Provider |
|-------|-------------|----------|
| VALIDATING | ffprobe checks duration/resolution/codec | local ffmpeg |
| SAMPLING | Extract N evenly-spaced JPEG frames + thumbnail | local ffmpeg |
| VLM_ANALYSIS | Vision-language model observes frames, produces prose | Qwen3-VL-8B (Modal) or mock |
| CANONICALIZING | Prose → structured JSON with controlled vocabulary | Claude Haiku 4.5 or mock |
| EMBEDDING | Canonical text → 1024-d vector | BGE-M3 (Modal) or mock |

Each stage is idempotent (keyed by `subject_id:stage:input_hash:attempt`), retryable, and commits atomically.

---

## Association Engine (Deterministic Scoring)

Once both videos reach READY, the engine scores their relationship:

```
weighted_sum   = Σ weightᵢ × scoreᵢ  (components with usable evidence)
normalized     = weighted_sum / Σ weightᵢ(scorable)
penalized      = max(0, normalized − contradiction_penalty)
final_score    = clamp(penalized × evidence_quality_multiplier, 0, 1)
```

### 8 Scoring Components

| Component | Weight |
|-----------|--------|
| semantic_similarity | 0.30 |
| attribute_compatibility | 0.15 |
| entity_type_compatibility | 0.10 |
| action_compatibility | 0.10 |
| scene_compatibility | 0.10 |
| temporal_compatibility | 0.10 |
| location_compatibility | 0.10 |
| object_compatibility | 0.05 |

### 7 Hard Gates (override score)

These force a verdict regardless of score:
- temporal_window_exceeded → NOT_CORRELATED
- incompatible_locations → NOT_CORRELATED
- incompatible_entity_types → NOT_CORRELATED
- decisive_attribute_contradiction → NOT_CORRELATED
- insufficient_usable_evidence → INSUFFICIENT_EVIDENCE
- missing_required_metadata → INSUFFICIENT_EVIDENCE
- invalid_canonical_observation → INSUFFICIENT_EVIDENCE

### Verdict Policy

1. Gates decide first (hard override)
2. Coverage below minimum → INSUFFICIENT_EVIDENCE
3. Score ≥ 0.70 (with sufficient quality) → CORRELATED
4. Score < 0.35 → NOT_CORRELATED
5. Middle ground → INSUFFICIENT_EVIDENCE

---

## Provider System

All inference is abstracted through a provider interface. Each role has a mock and real implementation:

| Role | Mock | Real |
|------|------|------|
| VLM | Deterministic canned output | Qwen3-VL-8B on Modal |
| Canonicalizer | Deterministic JSON | Claude Haiku 4.5 (Anthropic API) |
| Embedding | Deterministic 1024-d vector | BGE-M3 on Modal |
| Reasoner/Verifier | Deterministic verdict | Cosmos-Reason2-8B on Modal |

Set `MODEL_MODE=mock` to use all mocks (no API keys needed).

---

## Modal Integration (Production/Live Mode)

The parent system (Tessera at `/Users/pranavaraveti/sentinai/Persistent_Memory_Working/`) connects to Modal like this:

```
Node/TS server
    │
    │  spawns subprocess
    ▼
cosmos_observation_bridge.py
    │
    │  modal.Cls.from_name("cosmos-reasoner", "CosmosReasoner")
    │  or
    │  modal.Cls.from_name("cosmos-reasoner-vllm", "CosmosReasoner")
    ▼
Modal GPU container (A10G)
    │
    │  CosmosReasoner.reason_about_video.remote(frames, prompt)
    ▼
Structured JSON observation
```

**Two backends:**
- `cosmos-reasoner` — HuggingFace Transformers (default)
- `cosmos-reasoner-vllm` — vLLM serving (faster inference)

**Warm endpoint:** `POST /api/tessera/warm` pings the container so it cold-starts before the user clicks "Upload & Analyze" (GPU containers sleep after ~10 min).

**Settings:** `cosmosBackend` is toggled via `PUT /api/tessera/settings` and stored in-memory (resets to env var on restart). `sampleFps` and `batchSize` are client-side only — sent with each upload as form fields.

---

## Data Model

| Table | Purpose |
|-------|---------|
| `analyses` | One two-video comparison job: lifecycle, results, latencies |
| `videos` | Per-video metadata + pipeline stage/progress |
| `vlm_observations` | Raw VLM prose output + provenance |
| `canonical_observations` | Structured JSON + validation + provenance |
| `embeddings` | 1024-d vector + embedding text + model version |
| `stage_runs` | Per-stage audit trail (attempts, timing, errors) |
| `library_videos` | Persistent single-video store (denormalized embedding/canonical) |
| `library_matches` | Scored pairs between library videos |

SQLite for local demo, PostgreSQL + pgvector for production.

---

## File Layout

```
demo_implementation/
├── apps/
│   ├── api/main.py              # FastAPI server (all endpoints)
│   └── web/                     # React frontend (Vite, TypeScript)
│       └── src/
│           ├── App.tsx           # Original pairwise UI + Library below
│           ├── components/
│           │   ├── Library.tsx   # Library view component
│           │   ├── Progress.tsx  # Pipeline progress display
│           │   ├── Result.tsx    # Association result display
│           │   └── UploadPanel.tsx
│           ├── api.ts            # API client functions
│           ├── types.ts          # TypeScript interfaces
│           └── styles.css        # All styles
├── workers/
│   ├── worker.py                # Background poller (drives pipelines)
│   ├── pipeline.py              # Per-video stage functions (pairwise)
│   └── library_pipeline.py      # Per-video stages + auto-match (library)
├── packages/
│   ├── association/             # Deterministic scoring engine
│   ├── db/
│   │   ├── models.py            # SQLAlchemy models
│   │   └── session.py           # DB connection
│   ├── media.py                 # ffprobe/ffmpeg frame sampling
│   ├── providers/               # VLM, canonicalizer, embedding, reasoner
│   ├── schemas/                 # Pydantic models for canonical observations
│   └── settings.py              # Configuration (env vars)
├── config/
│   ├── association.v1.yaml      # Scoring weights, gates, thresholds
│   └── vocabulary.v1.yaml       # Controlled vocabulary for canonicalization
├── copy_UI.html                 # Full UI with Tessera + Library + Compare tabs
├── start.sh                     # Simple startup script
└── scripts/run_mock_demo.sh     # Original startup script (venv, alembic, seed)
```

---

## Running

**Quick start (mock mode):**
```bash
./start.sh
# API at http://localhost:8000
# React UI at http://localhost:5173
# Full UI at http://localhost:8000/ui
```

**What mock mode gives you:**
- Deterministic VLM observations (canned text)
- Deterministic canonical JSON (fixed structured output)
- Deterministic embeddings (reproducible 1024-d vectors)
- Deterministic verification (always produces a verdict)
- No API keys, no GPU, no network calls

---

## UI (copy_UI.html)

Served at `/ui` on the API server. Three tabs:

1. **Tessera** — The original persistent memory demo UI (observation panels, pattern timeline, operator decisions, audit log). Talks to `/api/tessera/*` which requires the Tessera Node backend — this tab won't function against the Python backend alone.

2. **Library** — Upload videos to persistent store, see thumbnails/progress, view auto-match results with cosine similarity + association scores + verdicts + per-component breakdowns. Talks to `/api/library`.

3. **Compare** — Pairwise correlation: upload Video A + B, watch pipeline progress per-video, see full association result (score, coverage, verification, 8 components, gates). Talks to `/api/analyses`.

---

## Settings Panel

The settings popover (gear icon, top-right) controls:

| Setting | What It Does | Scope |
|---------|-------------|-------|
| Defense / Enterprise | Border radius (sharp vs rounded) | Client CSS only |
| Dark / Light | Color theme | Client CSS only |
| Sample fps | Frames extracted per second of video | Sent with upload |
| Batch frames | Frames per VLM inference batch | Sent with upload |
| HF / vLLM | Which Modal backend processes video | Server-side (PUT /settings) |
| Warm Cosmos | Ping GPU container to pre-warm | Fire-and-forget POST |
| Demo Polish | Stage analysis cards sequentially | Client animation only |

---

## Key Design Principles

1. **Never identify** — The system correlates events, never identifies people or vehicles
2. **Deterministic scoring** — The association engine is pure application code, no LLM in the scoring loop
3. **Gates override score** — Hard constraints can force a verdict regardless of high scores
4. **Pipeline is restart-safe** — Idempotency keys prevent duplicate work
5. **Provider abstraction** — Switch between mock/real with one env var
6. **Audit everything** — Every stage run is recorded with timing, attempts, errors
7. **Operator in the loop** — Recommendations require human approval (approve/dismiss)
