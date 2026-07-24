# Known limitations

## The system does NOT use — and does not contain — any of the following

This is a hard architectural guarantee, enforced by design and by automated
tests:

- **YOLO** or any object-detection model
- **Object detection** of any kind
- **Person ReID** (re-identification)
- **Vehicle ReID**
- **Face recognition**, face embeddings, or face matching
- **Biometric identification** or biometric matching
- **Persistent identity tracking** or a global identity graph
- **Multi-object tracking** / tracking-by-detection
- **Pose estimation**
- **Image segmentation**
- **Separate OCR models** or license-plate recognition
- **Identity-resolution systems**
- **Conventional computer-vision inference pipelines**

OpenCV/FFmpeg/ffprobe/PyAV are used **only** for deterministic preprocessing:
validation, reading metadata, extracting timestamps, sampling frames, sampling
short clips, resizing frames, encoding frames, and generating thumbnails.
Preprocessing never detects, identifies, classifies, segments, or tracks visual
entities. **All** descriptions of visible entities, attributes, actions,
objects, text and scenes originate from the VLM.

### How this is enforced

- No detector/ReID/tracking/segmentation library is a dependency (see
  `pyproject.toml`).
- The VLM is the sole visual-perception provider; the canonicalizer, embedding,
  and reasoning stages operate only on text/structured data.
- `packages/schemas/language_policy.py` defines banned identity-claim patterns.
  Canonical summaries, association evidence, and verification conclusions are
  checked against them at runtime; the pipeline fails the stage if a violation is
  produced.
- `tests/test_language_policy.py` asserts no disallowed identity language appears
  in seed scenarios, mock templates, or the frontend source, and that the
  detector catches representative violations.

## Identity and language policy

Sentinai assesses **event relationships, not identity**. Even when attributes
strongly align, the system describes the result as event correlation, never
identity confirmation.

- Allowed: "visually consistent attributes", "similar observed entity", "possible
  event relationship", "semantically related observations", "evidence supports a
  plausible correlation", "insufficient evidence to establish a relationship",
  "identity cannot be established from the available evidence".
- Disallowed: "same person confirmed", "identity match", "ReID confidence",
  "biometric match", "same vehicle confirmed", "suspect identified", or any
  unsupported identity claim.

## Functional / scope limitations

- **First build is sequential two-video comparison**, not real-time multi-camera
  stream processing. Persistent memory is a single-pair archive in this demo.
- **The association score is a retrieval/ranking signal, not a calibrated
  probability.** The UI labels it as such and never presents it as a probability.
- **No autonomous threat decision.** Human review is recommended by default,
  especially for CORRELATED and INSUFFICIENT_EVIDENCE outcomes.
- **The deterministic Event Association Engine is authoritative.** The reasoning
  (Cosmos) stage can flag an inconsistency but can never override the
  deterministic score, gates, or final status.
- **Mock providers are deterministic approximations**, not real model behavior.
  They exist so the full application, persistence, and UI can be exercised
  without GPUs or credentials. Real behavior requires the Modal and Claude
  providers (documented activation steps in the README).
- **The mock VLM matches scenarios by filename**, not by pixels — it does not
  look at the uploaded video content. Real visual understanding requires
  `VLM_PROVIDER=modal`.
- **Latency budgets are provisional** and unmeasured on GPU hardware; the app
  records real per-stage timings for whatever providers are active.

## Requires credentials or model weights (not exercised by the mock demo)

- **Claude canonicalization** requires `ANTHROPIC_API_KEY`
  (`CANONICALIZER_PROVIDER=claude`).
- **Qwen3-VL / BGE-M3 / Cosmos-Reason2** require deployed Modal endpoints and a
  Hugging Face token for gated weights (`*_PROVIDER=modal`,
  `modal secret create huggingface`).
- **S3-compatible storage** requires an endpoint and credentials
  (`OBJECT_STORAGE_BACKEND=s3`).
- **PostgreSQL + pgvector** requires a running database (`DATABASE_URL=...`).
