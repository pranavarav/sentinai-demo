# Assumptions

Recorded per the build brief's instruction to document unavoidable changes and
assumptions rather than silently altering the architecture.

## Deviations from the original brief (authorized by the task prompt)

The task prompt takes precedence over the attached PDF where they conflict. The
following deviations follow the prompt:

1. **Canonicalization uses the Claude API, not a local Qwen3-4B SLM.** The
   component is called the **Canonicalization Service**. The model is
   configurable via `CANONICALIZER_MODEL` (default `claude-haiku-4-5`). Claude is
   used only as a text→JSON normalizer with native Structured Outputs and never
   receives frames, images, embeddings, candidate matches, association scores, or
   the other video's observations.

2. **Final statuses are exactly `CORRELATED` / `NOT_CORRELATED` /
   `INSUFFICIENT_EVIDENCE`.** The PDF's internal relation vocabulary
   (`same_event`, `related_sequence`, `recurring_pattern`, …) is preserved as the
   verifier's allowed relationship types but the enforced final status is the
   three-value set from the prompt.

3. **The component is the Event Association Engine (EAE).** "FCA" is not used.

## Infrastructure assumptions

4. **A database-backed job queue is used instead of Celery+Redis for the mock
   demo.** The pipeline is a resumable, idempotent stage machine backed by
   `stage_runs` rows (idempotency key `subject:stage:input_hash:attempt`). This
   removes the Redis/broker dependency for local mock mode while preserving every
   required property (idempotent stage creation, bounded retries, resumability,
   partial-result preservation, correlation IDs, structured stage records). Redis
   is still provided in `docker-compose.yml` and configurable via `REDIS_URL` for
   teams that want a Celery deployment.

5. **The worker runs inline in the API process by default** (`INLINE_WORKER=true`)
   for a one-command demo. Set `INLINE_WORKER=false` and run
   `python -m workers.worker` to run it as a separate process.

6. **SQLite is the zero-dependency default database; PostgreSQL 16 + pgvector is
   the production target.** Embedding vectors are stored in a portable JSON column
   so the identical code runs on both. On PostgreSQL the migration additionally
   provisions the `vector` extension and a `vector(1024)` column with an HNSW
   index for ANN retrieval at scale. The demo's single-pair comparison computes
   cosine similarity directly, so pgvector is not required for correctness.

7. **Local filesystem object storage is the default; any S3-compatible endpoint
   (MinIO/AWS S3) is supported** via `OBJECT_STORAGE_BACKEND=s3`. Storage keys are
   always application-generated (uuid-based); user filenames are never used as
   paths.

## Model / demo assumptions

8. **The initial clip limit is 120 seconds and configurable**
   (`MAX_VIDEO_DURATION_SECONDS`). The upload byte limit is 250 MB
   (`MAX_UPLOAD_BYTES`).

9. **Model endpoints may run externally and are not required for mock mode.** The
   full application and all tests run with deterministic fixture/mock adapters
   before any GPU endpoint is required.

10. **Latency budgets are provisional** until measured on target hardware. The
    application instruments and stores per-stage timings (`analyses.latencies`).

11. **The ontology (controlled vocabulary) and association policy begin at
    version 1.0.0.** Any weight or threshold change must create a new policy
    version file.

12. **Event correlation is in scope; ReID and appearance-based identity are
    not.** See [known_limitations.md](known_limitations.md).

13. **Thresholds are not tuned to the supplied/generated demo videos.** The
    correlation threshold (0.70), rejection threshold (0.35), and minimum coverage
    (0.50) are initial policy defaults chosen before seeing scenario outcomes.

## Mock-provider design assumptions

14. **The mock VLM selects a scripted, grounded observation** by filename
    substring match against `config/seed_scenarios.v1.yaml`, falling back to a
    SHA-256-indexed deterministic bank. The scripted texts are what a real VLM
    would plausibly produce (hedged, visible-evidence-only, no identity claims).
    They are never random.

15. **The mock canonicalizer is a real rule-based text→JSON normalizer** that
    extracts controlled-vocabulary terms, derives attribute confidences from
    hedging language, preserves uncertainty, and strips negated observations. It
    emits the same schema the Claude provider returns and is fully deterministic.

16. **The mock embedding provider is a deterministic hashed bag-of-words** that
    produces genuinely higher cosine similarity for texts sharing vocabulary
    terms — so the Event Association Engine's semantic component behaves
    meaningfully in mock mode without random scores.

17. **The mock verifier derives its recommendation from the deterministic
    association result** (never from pixels, never randomly) and is labeled
    `mocked` in the output and UI.
