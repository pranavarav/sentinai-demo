# Failure recovery & degraded modes

Every stage fails visibly and recovers safely. Failed verification never erases
the observation; degraded retrieval never masquerades as full operation; the
system never fabricates a successful output when a required stage fails.

## Recovery matrix

| Failure | Automatic behavior | Operator-visible state |
|---|---|---|
| Unsupported format / wrong media type | Rejected before storage | `415 UNSUPPORTED_MEDIA_TYPE` |
| Empty upload | Rejected | `400 EMPTY_FILE` |
| Excessive file size | Rejected during streaming | `413 FILE_TOO_LARGE` |
| Excessive duration | Rejected in VALIDATING | video `FAILED` / `DURATION_EXCEEDED` |
| Corrupted / unreadable video | Stop after validation | video `FAILED` / `UNREADABLE_MEDIA` |
| Frame-extraction failure | Bounded retry, then stop | video `FAILED` / `FRAME_EXTRACTION_FAILED` |
| Modal VLM timeout / 5xx | Bounded retries with backoff | retried; then `FAILED` / `MAX_ATTEMPTS_EXCEEDED` |
| Malformed VLM response | Treated as recoverable, retried | retried; then `FAILED` |
| Anthropic API timeout / rate limit | Bounded retries with backoff | retried; then `FAILED` |
| Claude refusal | Not retried verbatim | video `FAILED` / `CANONICALIZER_REFUSAL`; VLM output preserved |
| Claude token truncation | Retried with larger budget | retried transparently |
| Canonical schema/vocab failure | One structured repair attempt | video `FAILED` / `NORMALIZATION_FAILED`; both outputs preserved |
| Embedding service unavailable | **Degraded mode**: lexical/concept scoring only | `COMPLETED`; result flagged "degraded retrieval" |
| Database write failure | Transaction retry; stage not advanced | stage retried |
| No candidate above threshold | Complete without forcing a relationship | one of the three statuses |
| Cosmos timeout / unavailable | Deterministic result preserved | `COMPLETED`; `verification_status=unavailable` |
| Malformed / policy-violating Cosmos output | One clean retry; then unavailable | verification retryable |
| Worker restart | Idempotent stage keys skip completed work | resumes from the failed/pending stage |
| Duplicate upload (same slot) | Replaces the prior upload for that slot | `replaced_previous: true` |
| Duplicate start | Idempotent no-op | unchanged status |

## Retry semantics

- Bounded exponential backoff for transient/recoverable failures
  (`STAGE_MAX_ATTEMPTS`, `STAGE_RETRY_BACKOFF_SECONDS`).
- A manual retry (`POST /api/analyses/{id}/retry`) resumes from the **failed
  stage**, not from upload. Prior successful artifacts remain immutable.
- If Claude canonicalization fails, the original VLM observation is preserved and
  the stage can be retried.
- If Cosmos fails after deterministic association succeeds, the score and evidence
  are preserved, verification is marked unavailable, and it can be retried
  independently.

## Degraded modes explained

- **Embedding down → degraded retrieval.** The semantic-similarity component
  becomes unscorable (excluded from the weighted average; coverage drops). The
  Event Association Engine still runs on controlled-concept, attribute, action,
  scene, temporal and location evidence. The result and UI both display a
  "degraded retrieval" notice. It never silently masquerades as full operation.
- **Verifier down → verification unavailable.** The deterministic score, gates,
  evidence and final status stand. The UI shows a "verification pending /
  unavailable" notice and offers a retry.

## Idempotency & restart safety

Each stage records a `stage_runs` row keyed by
`subject_id:stage:input_hash:attempt`. A completed stage for a given input hash
is skipped on re-entry, so a worker restart (or the inline worker resuming after
an API restart) never duplicates work or corrupts partial results. Results
persist across an application restart (verified by
`tests/test_failures_and_api.py::test_results_survive_restart`).
