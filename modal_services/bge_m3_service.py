"""Modal service: BGE-M3 dense embeddings (1024-d).

Receives only canonical text derived from the structured observation — never
video frames. Returns L2-normalized dense vectors for pgvector cosine search.

HTTP contract (packages/providers/modal_providers.ModalEmbeddingProvider):
    POST /embed   { "texts": ["...", ...] }
    -> { "embeddings": [[float x1024], ...], "model": "BAAI/bge-m3" }

Deploy:
    modal deploy modal_services/bge_m3_service.py
"""
from __future__ import annotations

import modal

MODEL_NAME = "BAAI/bge-m3"
DIMENSION = 1024
GPU = "L4"  # BGE-M3 also runs on T4 or CPU; L4 is a good latency/cost balance.

app = modal.App("sentinai-bge-m3")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("FlagEmbedding>=1.2.10", "torch>=2.4", "hf-transfer", "fastapi")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

weights = modal.Volume.from_name("sentinai-bge-m3-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"


@app.cls(
    image=image,
    gpu=GPU,
    volumes={WEIGHTS_DIR: weights},
    timeout=600,
    scaledown_window=300,
)
class BGEM3:
    @modal.enter()
    def load(self) -> None:
        import os

        from FlagEmbedding import BGEM3FlagModel

        os.environ.setdefault("HF_HOME", WEIGHTS_DIR)
        self.model = BGEM3FlagModel(MODEL_NAME, use_fp16=True, cache_dir=WEIGHTS_DIR)
        weights.commit()

    @modal.asgi_app()
    def web(self):
        # Single ASGI app exposing the documented `POST /embed` route so the
        # client uses <base_url>/embed (see ModalEmbeddingProvider).
        from fastapi import FastAPI

        api = FastAPI()

        @api.post("/embed")
        def embed(payload: dict) -> dict:
            texts = payload.get("texts", [])
            if not texts:
                return {"embeddings": [], "model": MODEL_NAME, "dimension": DIMENSION}
            out = self.model.encode(texts, batch_size=16, max_length=1024)
            vectors = [[float(x) for x in vec] for vec in out["dense_vecs"]]
            return {"embeddings": vectors, "model": MODEL_NAME, "dimension": DIMENSION}

        @api.get("/health")
        def health() -> dict:
            return {"status": "ok", "service": "bge-m3", "model": MODEL_NAME}

        return api
