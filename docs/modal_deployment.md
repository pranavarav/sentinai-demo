# Modal deployment

The three GPU-backed providers deploy as Modal apps. None are required for the
mock demo. See also `modal_services/README.md`.

## Prerequisites

```bash
.venv/bin/pip install '.[modal]'
modal token new                                   # one-time auth
modal secret create huggingface HF_TOKEN=hf_xxx   # gated model weights
```

## Deploy

```bash
modal deploy modal_services/qwen3_vl_service.py   # Qwen3-VL-8B-Instruct, L40S
modal deploy modal_services/bge_m3_service.py     # BGE-M3, L4
modal deploy modal_services/cosmos_service.py     # Cosmos-Reason2-8B, L40S
```

Each deploy prints a web-endpoint URL. The base URL (minus the trailing
`/observe`, `/embed`, or `/verify`) goes into `.env`:

```
VLM_PROVIDER=modal
EMBEDDING_PROVIDER=modal
REASONING_PROVIDER=modal
VLM_MODAL_URL=https://<workspace>--sentinai-qwen3-vl-qwen3vl-web.modal.run
EMBEDDING_MODAL_URL=https://<workspace>--sentinai-bge-m3-bgem3-web.modal.run
REASONING_MODAL_URL=https://<workspace>--sentinai-cosmos-reason2-cosmosreason2-web.modal.run
```

Confirm with `.venv/bin/python scripts/preflight.py`.

## HTTP contracts

| Service | Endpoint | Request | Response |
|---|---|---|---|
| VLM | `POST /observe` | `{frames_b64:[...], prompt, metadata}` | `{text, model}` |
| Embedding | `POST /embed` | `{texts:[...]}` | `{embeddings:[[float×1024]], model}` |
| Verifier | `POST /verify` | `{system, prompt, schema}` | `{text (JSON string), model}` |

These match `packages/providers/modal_providers.py`. The application re-validates
the verifier's JSON with Pydantic and enforces the three allowed statuses.

The parent Sentinai environment is also supported. With `MODEL_PROVIDER=modal`
and `MODAL_COSMOS_REASONER_URL` set, the demo selects its `parent_cosmos`
adapter, which calls the single pickle-based endpoint directly. It uses Cosmos
for per-video visual observation and sends a neutral placeholder frame during
the final structured-evidence verification because the parent endpoint requires
at least one frame.

If `NVIDIA_NIM_EMBEDDING_URL` is present, the demo calls its OpenAI-compatible
`/v1/embeddings` route. Claude can use either `ANTHROPIC_API_KEY` or the parent
AWS variables (`AWS_ACCESS_KEY_ID`/`ANTHROPIC_AWS_API_KEY`,
`AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, and
`ANTHROPIC_AWS_WORKSPACE_ID`).

## GPU / cost notes

| Service | GPU | ~VRAM | First cold start |
|---|---|---|---|
| Qwen3-VL-8B | L40S | ~20 GB | downloads weights to Volume (minutes) |
| BGE-M3 | L4 (or T4/CPU) | ~4 GB | minutes |
| Cosmos-Reason2-8B | L40S | ~20 GB | downloads ~16 GB to Volume (minutes) |

Suggested initial allocation: VLM and Cosmos on separate GPUs; BGE-M3 on a
smaller/cheaper GPU or CPU. Cosmos uses a 120s `scaledown_window`, reset after
every inference; `timeout` is 1200s to
accommodate first-download.

## Gotchas

- Gated HF weights are downloaded into a persistent `modal.Volume` inside
  `@modal.enter()`, never during image build (Modal's build env returns 403 on
  gated repos). Subsequent cold starts load from the volume in seconds.
- `HF_HUB_ENABLE_HF_TRANSFER=1` is set for 5–10× faster downloads.
- These services never receive raw video files — only sampled frames (VLM),
  canonical text (embeddings), or structured evidence JSON (verifier).
