# Sentinai — Event Correlation Proof of Concept

Sentinai evaluates whether **two independently recorded video events may be
semantically correlated**, using VLM-generated observations. It assesses
*relationships between events* — it does **not** establish the identity of a
person or vehicle.

Upload two videos. Each is analyzed independently, its observations are
normalized to canonical structured data, semantic embeddings are generated, a
deterministic **Event Association Engine** scores and gates the candidate
relationship, and a reasoning model verifies the structured evidence. The
result is exactly one of:

- `CORRELATED`
- `NOT_CORRELATED`
- `INSUFFICIENT_EVIDENCE`

```
Video A + Video B
  → deterministic frame/clip sampling  (ffmpeg / ffprobe only)
  → Qwen3-VL visual observations       (VLM — the ONLY visual perception)
  → Claude canonical JSON normalization (Structured Outputs; never sees frames)
  → BGE-M3 semantic embeddings          (canonical text only)
  → deterministic Event Association Engine  (scores + hard gates)
  → Cosmos Reason2-8B evidence verification (structured evidence only)
  → final conclusion (one of three statuses)
```

**What this system does NOT use** (by design — see [docs/known_limitations.md](docs/known_limitations.md)):
YOLO or any object detector · person/vehicle ReID · face recognition · face or
biometric embeddings · multi-object tracking · pose estimation · segmentation ·
separate OCR/license-plate models · persistent identity tracking. All visual
understanding originates from the VLM. OpenCV/FFmpeg are used only for
validation, metadata, frame sampling, resizing, encoding and thumbnails.

---

## Quick start (deterministic mock mode, zero credentials)

Mock mode runs the **entire real application** — schemas, validation, controlled
vocabulary, scoring, gates, thresholds, persistence, API and UI — with
deterministic mock model providers. No Anthropic key, no Modal, no GPUs, no
cloud storage required.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
cp .env.example .env                     # defaults are already mock mode
bash scripts/make_sample_videos.sh       # writes sample_data/*.mp4
bash scripts/run_mock_demo.sh            # API (:8000) + frontend (:5173)
```

Open **http://localhost:5173**, upload `sample_data/scenario1_a.mp4` and
`sample_data/scenario1_b.mp4`, click **Start analysis**.

---

## Documentation index

| Doc | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Components, data flow, service boundaries |
| [docs/api.md](docs/api.md) | HTTP API reference |
| [docs/demo_runbook.md](docs/demo_runbook.md) | Live demo script + warming Modal services |
| [docs/modal_deployment.md](docs/modal_deployment.md) | Deploying the GPU services |
| [docs/claude_setup.md](docs/claude_setup.md) | Enabling the Claude canonicalizer |
| [docs/failure_recovery.md](docs/failure_recovery.md) | Every failure mode + recovery |
| [docs/security_privacy.md](docs/security_privacy.md) | Security & privacy notes |
| [docs/assumptions.md](docs/assumptions.md) | Assumptions & deviations from the brief |
| [docs/known_limitations.md](docs/known_limitations.md) | Known limitations + the no-ReID guarantee |
| [docs/sample_outputs.md](docs/sample_outputs.md) | Sample end-to-end outputs |

---

## Exact commands

### 1. Install dependencies

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
# Optional extras: '.[postgres]'  '.[s3]'  '.[modal]'
# Frontend:
cd apps/web && npm install && cd ../..
```

### 2. Start local services (only needed for the full Postgres/MinIO stack)

Mock mode needs **no** containers (SQLite + local filesystem). For the
production-shaped stack:

```bash
docker compose up -d          # PostgreSQL 16 + pgvector, Redis, MinIO
export DATABASE_URL=postgresql+psycopg://sentinai:sentinai@localhost:5432/sentinai
export OBJECT_STORAGE_BACKEND=s3 S3_ENDPOINT_URL=http://localhost:9000 \
       S3_BUCKET=sentinai-media S3_ACCESS_KEY_ID=sentinai S3_SECRET_ACCESS_KEY=sentinai-secret
```

### 3. Apply database migrations

```bash
.venv/bin/python -m alembic upgrade head
```

(The API also auto-creates the schema on startup, so this is optional for the
SQLite mock demo but required/idempotent for Postgres.)

### 4. Start the API

```bash
.venv/bin/python -m apps.api.main
# → http://127.0.0.1:8000  (health: /api/health, readiness: /api/ready)
```

### 5. Start the worker

The worker runs **inside the API process** by default (`INLINE_WORKER=true`).
To run it as a separate process instead:

```bash
export INLINE_WORKER=false
.venv/bin/python -m workers.worker
```

### 6. Start the frontend

```bash
cd apps/web
npm run dev            # → http://localhost:5173  (proxies /api → :8000)
```

### 7. Run the complete mock demo (one command)

```bash
bash scripts/run_mock_demo.sh
```

### 8. Run tests

```bash
.venv/bin/python -m pytest
# 90 passed, 1 skipped
```

### 9. Deploy Modal services

```bash
.venv/bin/pip install '.[modal]'
modal token new
modal secret create huggingface HF_TOKEN=hf_xxx
modal deploy modal_services/qwen3_vl_service.py
modal deploy modal_services/bge_m3_service.py
modal deploy modal_services/cosmos_service.py
```

See [docs/modal_deployment.md](docs/modal_deployment.md).

The parent Sentinai `.env` naming is accepted as well: `MODEL_PROVIDER`,
`MODAL_COSMOS_REASONER_URL`, `MODAL_*_TIMEOUT`,
`NVIDIA_NIM_EMBEDDING_URL`, and the `ANTHROPIC_AWS_*`/standard AWS credential
variables resolve to dedicated compatibility adapters. Detector, weapon,
segmentation, and ReID endpoints are intentionally unused by this correlation
demo.

### 10. Configure the Anthropic API

```bash
export ANTHROPIC_API_KEY=sk-ant-...        # never commit this
export CANONICALIZER_PROVIDER=claude
export CANONICALIZER_MODEL=claude-haiku-4-5   # any supported Claude model
```

See [docs/claude_setup.md](docs/claude_setup.md).

### 11. Enable Claude canonicalization

Set `CANONICALIZER_PROVIDER=claude` (above). The provider uses native Structured
Outputs and re-validates every response locally (stop-reason checks, Pydantic,
controlled-vocabulary validation, bounded retries). Verify:

```bash
.venv/bin/python scripts/preflight.py    # checks ANTHROPIC_API_KEY is set
```

### 12. Configure real model endpoints

```bash
export VLM_PROVIDER=modal EMBEDDING_PROVIDER=modal REASONING_PROVIDER=modal
export VLM_MODAL_URL=https://<workspace>--sentinai-qwen3-vl-qwen3vl-web.modal.run
export EMBEDDING_MODAL_URL=https://<workspace>--sentinai-bge-m3-bgem3-web.modal.run
export REASONING_MODAL_URL=https://<workspace>--sentinai-cosmos-reason2-cosmosreason2-web.modal.run
```

### 13. Configure S3-compatible storage

```bash
export OBJECT_STORAGE_BACKEND=s3
export S3_ENDPOINT_URL=http://localhost:9000        # or your S3 endpoint
export S3_BUCKET=sentinai-media
export S3_ACCESS_KEY_ID=... S3_SECRET_ACCESS_KEY=...
```

### 14. Run the demo preflight

```bash
.venv/bin/python scripts/preflight.py
```

Checks: config files, ffmpeg/ffprobe, database, object storage, and — per the
active provider configuration — the Anthropic key and Modal endpoints.

### 15. Reset demo data

```bash
curl -X POST http://127.0.0.1:8000/api/demo/reset
# or, from the UI: "Reset demo"
```

---

## Provider modes at a glance

| Variable | `mock` (default) | real |
|---|---|---|
| `VLM_PROVIDER` | deterministic scripted observations | `modal` (Qwen3-VL-8B) |
| `CANONICALIZER_PROVIDER` | deterministic rule-based normalizer | `claude` (Haiku 4.5) |
| `EMBEDDING_PROVIDER` | deterministic hashed bag-of-words | `modal` (BGE-M3) |
| `REASONING_PROVIDER` | deterministic evidence verifier | `modal` (Cosmos-Reason2-8B) |

Every provider sits behind a typed interface (`packages/providers/base.py`); the
Event Association Engine never changes when providers are swapped.

## Repository layout

```
demo_implementation/
  apps/
    api/          FastAPI routes and app wiring
    web/          React + TypeScript operator UI (Vite)
  workers/        pipeline stage machine + background worker
  modal_services/ deploy-ready Modal GPU apps (VLM, embedding, reasoner)
  packages/
    schemas/      Pydantic canonical schema, vocabulary, verification, language policy
    association/  deterministic Event Association Engine + versioned policy loader
    providers/    VLM / canonicalizer / embedding / reasoner interfaces + mocks + real
    db/           SQLAlchemy models + session
    media.py      ffprobe/ffmpeg preprocessing (no visual inference)
    settings.py   env-driven configuration
  config/         vocabulary.v1.yaml, association.v1.yaml, seed_scenarios.v1.yaml
  migrations/     Alembic migrations
  tests/          unit + integration tests
  docs/           architecture, api, runbook, assumptions, limitations, ...
  sample_data/    generated sample videos
  scripts/        make_sample_videos, preflight, run_mock_demo, export_schema
  docker-compose.yml, .env.example, pyproject.toml
```
