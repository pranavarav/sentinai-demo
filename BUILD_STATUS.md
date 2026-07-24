# BUILD_STATUS — Sentinai demo_implementation

> Session-resume log. If the build session is interrupted, continue from the
> first unchecked item. Keep this file updated after every completed phase.
> Authority docs: the user prompt (takes precedence) + `Sentinai_Claude_Implementation_and_Build_Brief.pdf`
> (28 pages, in ~/Downloads). Architecture: Video A+B → deterministic sampling →
> Qwen3-VL (Modal) → Claude canonicalization (Haiku 4.5, structured outputs) →
> BGE-M3 embeddings → deterministic Event Association Engine → Cosmos Reason2-8B
> verification → exactly one of CORRELATED / NOT_CORRELATED / INSUFFICIENT_EVIDENCE.
> Hard constraints: NO YOLO/detectors/ReID/face-rec/tracking/OCR — VLM is the only
> visual perception. Claude never sees frames. Full deterministic mock mode required.

## Environment facts (this machine)

- Project root: `/Users/pranavaraveti/sentinai/demo_implementation`
- Python 3.12.0 at `python3.12`; venv at `.venv` (installed `-e .[dev]`, imports verified)
- Node v23.10.0 / npm 11.10.0; ffmpeg+ffprobe 7.1.1 on PATH; redis-server exists
- **No Docker runtime** (CLI exists, no daemon/colima) → docker-compose.yml is shipped
  but verification runs on SQLite + local FS + inline worker (documented in assumptions)
- Local demo path: SQLite `data/sentinai_demo.db`, storage `data/media`, INLINE_WORKER=true

## Completed

- [x] Scaffold: pyproject.toml, .env.example, docker-compose.yml (pg16+pgvector, redis, minio), .gitignore
- [x] config/vocabulary.v1.yaml (controlled vocab + sentinels), config/association.v1.yaml
      (weights sum 1.0, gates, thresholds 0.70/0.35, temporal/location rules),
      config/seed_scenarios.v1.yaml (6 scenarios, filename-substring matching + sha256 default bank)
- [x] packages/settings.py (pydantic-settings, all env-driven)
- [x] packages/schemas/: vocabulary.py, canonical.py (Pydantic + claude_output_schema for
      structured outputs), language_policy.py (banned identity-language regexes),
      verification.py (3-status enforcement), __init__.py exports
- [x] packages/association/: config.py (validated policy loader), engine.py
      (components/gates/penalties/coverage/status decision), __init__.py
- [x] packages/providers/: base.py (Protocols+errors), prompts.py (versioned),
      vlm_mock.py, canonicalizer_mock.py (deterministic parser w/ negation handling),
      canonicalizer_claude.py (messages.create + output_config json_schema, refusal/
      max_tokens/retry handling), embedding_text.py (EMBEDDING_INPUT_VERSION),
      embedding_mock.py (hashed BoW, deterministic), reasoner_mock.py,
      modal_providers.py (VLM/embed/verify HTTP contracts), storage.py (local+S3),
      registry.py (factories + provider_status)
- [x] packages/media.py (ffprobe validate, deterministic frame sampling, thumbnail)
- [x] packages/db/: models.py (analyses/videos/vlm_observations/canonical_observations/
      embeddings/stage_runs), session.py (sqlite WAL + pg vector ext)
- [x] migrations/: alembic.ini, env.py, versions/0001_initial.py (pgvector guarded)
- [x] workers/pipeline.py (stage machine: VALIDATING→SAMPLING→VLM_ANALYSIS→
      CANONICALIZING→EMBEDDING→READY per video; RETRIEVING→SCORING→VERIFYING per
      analysis; idempotency keys, bounded retries, embedding-degraded mode,
      verification-unavailable preservation, latency aggregation)
- [x] workers/worker.py (poll loop, inline thread mode)
- [x] apps/api/main.py (all endpoints: health/ready/providers/analyses/upload/start/
      status/result/candidates/retry/videos/observations/thumbnail/demo reset;
      structured error envelope, correlation IDs, size/type/timestamp validation)
- [x] venv install + import smoke test passed

## Completed (continued)

- [x] tests/: conftest.py (tmp sqlite+storage per test, ffmpeg-generated sample videos,
      TestClient + synchronous worker driver) + test_vocabulary_and_schema.py,
      test_language_policy.py, test_association_engine.py, test_providers.py,
      test_claude_canonicalizer.py (stubbed anthropic client), test_pipeline_scenarios.py,
      test_failures_and_api.py
- [x] **pytest GREEN: 90 passed, 1 skipped** (skip = frontend lint, self-skips until UI exists)

## Completed (continued 2)

- [x] apps/web/: Vite+React+TS — package.json, vite.config.ts (proxy /api→:8000,
      VITE_API_TARGET env), tsconfig, index.html, src/{types,api,main,styles},
      components/{UploadPanel,Progress,Result}, App.tsx (polling, status banner
      green/red/amber+icon, score+component bars, gates, 3 evidence columns,
      verification, observations A/B + raw VLM + canonical JSON, versions/latency
      footer, MOCK badge, reset). **`npm install` + `npm run build` GREEN**
      (157KB bundle; astro-tsconfig warning is from PARENT repo, harmless)

## Completed (continued 3)

- [x] sample_data/: 12 ffmpeg color clips via scripts/make_sample_videos.sh
- [x] modal_services/: qwen3_vl_service.py (L40S /observe), bge_m3_service.py
      (L4 /embed), cosmos_service.py (L40S /verify) + README — deploy-ready, NOT deployed
- [x] scripts/: make_sample_videos.sh, preflight.py (PASS), export_schema.py
      (→ docs/schemas/*.json), run_mock_demo.sh; alembic env.py sqlite path fix
      (`alembic upgrade head` creates all 6 tables)
- [x] **END-TO-END BROWSER VERIFICATION PASSED**: API+Vite, injected two sample
      videos into real file inputs, Start → pipeline → CORRELATED result screen
      (green banner, score 0.90, 8 component bars, 7 gates, 4 evidence cols, 2 obs
      cards, versions footer, NO identity-language leak). All 6 scenarios via live
      API give intended statuses.

## Completed (continued 4)

- [x] docs/: README.md (all 15 command sections), assumptions.md,
      known_limitations.md, architecture.md, api.md, demo_runbook.md,
      modal_deployment.md, claude_setup.md, failure_recovery.md, security_privacy.md,
      sample_outputs.md (real captured output), docs/schemas/*.json
- [x] **FINAL: 91 passed (frontend-lint test now runs); frontend build GREEN;
      all 6 scenarios verified via live API + browser E2E CORRELATED confirmed**

## BUILD COMPLETE ✅

Every acceptance criterion met. Mock mode runs the full real pipeline with zero
credentials. Real-provider activation documented (Claude + Modal + S3 + Postgres).
No YOLO/detector/tracker/ReID/identity-matching present or depended on.

## Key decisions already made (do not re-litigate)

1. User prompt overrides PDF: Claude API (claude-haiku-4-5, env-configurable) replaces
   Qwen3-4B SLM; final statuses are CORRELATED/NOT_CORRELATED/INSUFFICIENT_EVIDENCE.
2. Deterministic engine is authoritative; verifier can only flag inconsistency.
3. DB-backed job queue (no Celery/Redis dependency for mock demo) — assumption doc'd.
4. Vectors stored as JSON portably; pgvector column+HNSW provisioned in migration on
   PostgreSQL only.
5. Mock VLM: filename-substring seed scenarios, else sha256-indexed default bank.
6. Mock canonicalizer: rule-based vocab extraction with negation stripping;
   confidence from hedging words ("clearly"=0.9, "appears"=0.7, "may be/uncertain"=0.4).
7. Embedding failure → degraded mode (semantic component unscorable, noted);
   verification failure → verification_status=unavailable, deterministic result kept.
8. Thresholds NOT tuned to demo videos (0.70/0.35, coverage 0.50).
