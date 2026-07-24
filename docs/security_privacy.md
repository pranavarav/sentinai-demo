# Security & privacy notes

## Secrets

- All secrets come from environment variables (`.env` is git-ignored;
  `.env.example` contains no real values).
- **Never committed**: Anthropic API keys, Modal tokens, storage credentials,
  database passwords, Redis credentials, model-access tokens.
- The frontend never receives credentials; it talks only to the backend API.

## Input validation & storage safety

- MIME type, file size, and (via ffprobe) duration are validated **before** the
  file is accepted into the pipeline.
- Uploads are streamed to a temp file with a hard byte cap enforced mid-stream;
  oversize uploads are rejected without buffering the whole file in memory.
- Storage keys are **application-generated** (uuid-based) — user filenames are
  never used as storage paths. The local storage backend additionally rejects any
  key that would escape the storage root.
- Arbitrary user file paths are never passed to model servers; the VLM receives
  sampled JPEG frames (bytes), not paths.

## Model-boundary privacy

- The VLM receives only sampled frames of a single video.
- Claude (canonicalizer) receives only text + metadata + vocabulary + schema —
  never frames, images, embeddings, scores, or the other video.
- The embedding service receives only canonical text — never frames.
- The reasoner receives only the structured evidence package — never video.

## Audit & provenance

- Every stage attempt is recorded in `stage_runs` (attempt, timing, status,
  error) with a correlation id.
- Raw model outputs are preserved (`vlm_observations`, `canonical_observations`)
  with model name, prompt version, and — for Claude — request id.
- Chain-of-thought is never stored or displayed; only the concise canonical JSON
  and the concise verification conclusion + evidence summary are retained.

## Identity & data-minimization

- The system assesses event relationships, not identity. It does not build a
  persistent identity graph, does not perform ReID/face/biometric matching, and
  rejects identity-claim language in generated text
  (`packages/schemas/language_policy.py`).
- Temporary entity refs (`person_1`, `vehicle_1`) are scoped to a single
  observation and are never used as cross-video identity keys.

## Hardening notes for a real deployment (beyond this demo)

- Put model endpoints on a private network; do not expose them publicly.
- Add authentication/authorization to the API (the demo is unauthenticated).
- Enable TLS and a reverse proxy; restrict CORS (the demo allows all origins for
  local convenience).
- Do not log raw media, secrets, or full prompts containing sensitive metadata.
- Use append-only audit records for operator feedback and retries.
