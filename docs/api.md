# HTTP API reference

Base URL: `http://127.0.0.1:8000`. All responses are JSON. Every request accepts
and echoes an `X-Correlation-ID` header. Errors use a structured envelope:

```json
{ "error": { "code": "FILE_TOO_LARGE", "message": "...", "retryable": false,
             "correlation_id": "..." } }
```

## Health & metadata

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Liveness. |
| GET | `/api/ready` | Readiness: database, object storage, ffmpeg/ffprobe, config, providers. |
| GET | `/api/providers` | Active providers, model versions, config versions, thresholds. |

## Analysis lifecycle

| Method | Path | Description |
|---|---|---|
| POST | `/api/analyses` | Create an analysis. → `{ analysis_id, status, correlation_id }` |
| POST | `/api/analyses/{id}/videos/{a\|b}` | Upload a video (multipart). Form fields: `file` (required), `camera_id`, `location`, `captured_at` (ISO-8601). |
| POST | `/api/analyses/{id}/start` | Start the pipeline. Idempotent. Requires both videos. |
| GET | `/api/analyses/{id}` | Status: per-video stage/progress, overall status, current stage, errors. |
| GET | `/api/analyses/{id}/result` | Full result: observations, canonical JSON, retrieval, association, verification, latencies, versions. |
| GET | `/api/analyses/{id}/candidates` | Retrieval + association only. |
| POST | `/api/analyses/{id}/retry` | Resume from the failed stage, or re-run verification if it was unavailable/failed. |

## Videos

| Method | Path | Description |
|---|---|---|
| GET | `/api/videos/{id}` | Video metadata + stage. |
| GET | `/api/videos/{id}/observations` | VLM observations, canonical observations, embeddings for one video. |
| GET | `/api/videos/{id}/thumbnail` | JPEG thumbnail. |

## Demo control

| Method | Path | Description |
|---|---|---|
| POST | `/api/demo/reset` | Delete all analyses, videos, observations, embeddings, stage runs, and stored media. |

## Upload example

```bash
AID=$(curl -s -X POST http://127.0.0.1:8000/api/analyses | jq -r .analysis_id)
curl -s -X POST -F "file=@sample_data/scenario1_a.mp4;type=video/mp4" \
     -F "camera_id=east_gate" -F "location=Site 01" \
     -F "captured_at=2026-07-20T10:00:00+00:00" \
     http://127.0.0.1:8000/api/analyses/$AID/videos/a
curl -s -X POST -F "file=@sample_data/scenario1_b.mp4;type=video/mp4" \
     http://127.0.0.1:8000/api/analyses/$AID/videos/b
curl -s -X POST http://127.0.0.1:8000/api/analyses/$AID/start
curl -s http://127.0.0.1:8000/api/analyses/$AID/result | jq .final_status
```

> Note: set the multipart part's content type (`;type=video/mp4`). The API
> validates the declared media type against `ALLOWED_MEDIA_TYPES` and returns
> `415 UNSUPPORTED_MEDIA_TYPE` otherwise.

## Error codes (selected)

| Code | HTTP | Meaning |
|---|---|---|
| `ANALYSIS_NOT_FOUND` / `VIDEO_NOT_FOUND` | 404 | Unknown id. |
| `INVALID_LABEL` | 400 | Label must be `a` or `b`. |
| `INVALID_TIMESTAMP` | 400 | `captured_at` is not ISO-8601. |
| `UNSUPPORTED_MEDIA_TYPE` | 415 | Media type not in `ALLOWED_MEDIA_TYPES`. |
| `FILE_TOO_LARGE` | 413 | Exceeds `MAX_UPLOAD_BYTES`. |
| `EMPTY_FILE` | 400 | Zero-byte upload. |
| `MISSING_VIDEOS` | 409 | Start requires both A and B. |
| `ANALYSIS_ALREADY_STARTED` | 409 | Cannot replace a video after start. |
| `NOTHING_TO_RETRY` | 409 | No retryable state. |

Pipeline stage errors (surfaced on the analysis/video, not as an HTTP status):
`UNREADABLE_MEDIA`, `NO_VIDEO_STREAM`, `DURATION_EXCEEDED`,
`FRAME_EXTRACTION_FAILED`, `NORMALIZATION_FAILED`, `CANONICALIZER_REFUSAL`,
`EMBEDDING_DEGRADED` (degraded, not fatal), `MAX_ATTEMPTS_EXCEEDED`,
`VERIFICATION_LANGUAGE_VIOLATION`.
