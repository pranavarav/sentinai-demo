# Claude canonicalization setup

The Canonicalization Service converts VLM prose into schema-valid canonical JSON
using the Anthropic Claude API with native Structured Outputs. Claude is used
**only** as a text→JSON normalizer.

## Enable it

```bash
export CANONICALIZER_PROVIDER=claude
export CANONICALIZER_MODEL=claude-haiku-4-5     # configurable; any supported Claude model
export ANTHROPIC_API_KEY=sk-ant-...             # never commit
# optional tuning:
export CANONICALIZER_TIMEOUT_SECONDS=30
export CANONICALIZER_MAX_RETRIES=2
export CANONICALIZER_MAX_TOKENS=4096
```

Verify:

```bash
.venv/bin/python scripts/preflight.py     # checks ANTHROPIC_API_KEY is present
```

## What Claude receives

- VLM-generated text
- Video metadata (source name, camera id, location, capture timestamp, clip
  bounds)
- The controlled vocabulary (as allowed values per category)
- The constrained canonical JSON schema

## What Claude never receives

Video files · frames · images · embeddings · candidate matches · association
scores · the other video's observations · any instruction to decide correlation.

## Contract handling (always applied after each response)

The provider (`packages/providers/canonicalizer_claude.py`) does not rely on
prompting alone:

1. Uses `output_config.format` = `json_schema` with the canonical output schema.
2. Checks the API **stop reason**:
   - `refusal` → raised as a non-retryable refusal; the original VLM observation
     is preserved and the stage can be retried later.
   - `max_tokens` (truncation) → retried once with a larger token budget.
3. Parses the JSON; invalid JSON is retried (bounded).
4. Validates locally with **Pydantic**.
5. Validates every controlled-vocabulary value against `vocabulary.v1.yaml`.
6. On validation failure, performs **one structured repair attempt** with the
   exact validation errors fed back to the model; if it still fails, the stage is
   marked `NORMALIZATION_FAILED` and both outputs are preserved.
7. Transient errors (timeout, rate limit, connection, 5xx) use bounded retries
   with backoff.

## What is stored

Claude model name, request id (when available), schema version, prompt version,
input VLM observation reference, canonical output, validation result, latency,
and retry count. Chain-of-thought is never stored or exposed — only the concise
canonical JSON.

## Model selection

`CANONICALIZER_MODEL` accepts any supported Claude model id. `claude-haiku-4-5`
is the default (fast, low cost, sufficient for canonicalization). Change it to
another supported model without code changes.
