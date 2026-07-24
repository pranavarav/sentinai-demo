# Modal GPU services

Deploy-ready Modal apps for the three GPU-backed providers. These are **not
deployed** by the build; the mock demo needs none of them. Deploy them only to
run the pipeline against real models.

| Service | File | Model | GPU | Endpoint |
|---|---|---|---|---|
| VLM observation | `qwen3_vl_service.py` | `Qwen/Qwen3-VL-8B-Instruct` | L40S | `POST /observe` |
| Embeddings | `bge_m3_service.py` | `BAAI/bge-m3` (1024-d) | L4 | `POST /embed` |
| Verification | `cosmos_service.py` | `nvidia/Cosmos-Reason2-8B` | L40S | `POST /verify` |

## Deploy

```bash
pip install '.[modal]'
modal token new                                   # one-time auth
modal secret create huggingface HF_TOKEN=hf_xxx   # for gated model weights
modal deploy modal_services/qwen3_vl_service.py
modal deploy modal_services/bge_m3_service.py
modal deploy modal_services/cosmos_service.py
```

Each deploy prints a web-endpoint URL. Put them in `.env` and switch the
providers to `modal`:

```
VLM_PROVIDER=modal
EMBEDDING_PROVIDER=modal
REASONING_PROVIDER=modal
VLM_MODAL_URL=https://<workspace>--sentinai-qwen3-vl-qwen3vl-web.modal.run
EMBEDDING_MODAL_URL=https://<workspace>--sentinai-bge-m3-bgem3-web.modal.run
REASONING_MODAL_URL=https://<workspace>--sentinai-cosmos-reason2-cosmosreason2-web.modal.run
```

The full base URL (minus the trailing `/observe` `/embed` `/verify`) goes in
the `*_MODAL_URL` variables — the providers append the path.

## Notes / gotchas

- Gated HF weights download into a persistent `modal.Volume` in `@modal.enter()`,
  never during image build (Modal's build env returns 403 on gated repos).
- First cold start downloads weights (minutes); subsequent starts load from the
  volume in seconds. `timeout` is 1200s to accommodate the first download.
- `HF_HUB_ENABLE_HF_TRANSFER=1` gives 5–10× faster downloads.
- Warm the services before a live demo by sending one small request to each
  endpoint (see `docs/demo_runbook.md`).
- These services never receive raw video files — only sampled frames (VLM),
  canonical text (embeddings), or structured evidence JSON (verifier).
