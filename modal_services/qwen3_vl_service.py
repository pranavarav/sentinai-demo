"""Modal service: Qwen3-VL-8B-Instruct visual observation.

The VLM is the ONLY source of visual understanding in Sentinai. It receives
sampled frames from ONE video and returns grounded, timestamped prose. It does
not detect, track, re-identify, or compare across videos.

HTTP contract (consumed by packages/providers/modal_providers.ModalVLMProvider):
    POST /observe
      { "frames_b64": [<jpeg base64>, ...],
        "prompt": "<observation prompt>",
        "metadata": { "camera_id", "location", "captured_at", "duration_ms" } }
    -> { "text": "<prose observations>", "model": "Qwen/Qwen3-VL-8B-Instruct" }

Deploy:
    modal deploy modal_services/qwen3_vl_service.py
"""
from __future__ import annotations

import base64
import io

import modal

MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
GPU = "L40S"

app = modal.App("sentinai-qwen3-vl")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "transformers>=4.46",
        "torch>=2.4",
        "accelerate>=0.34",
        "pillow>=10.0",
        "qwen-vl-utils",
        "hf-transfer",
        "fastapi",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

# Gated/large weights are downloaded into a persistent Volume on first cold
# start, never during image build (Modal build env cannot fetch gated models).
weights = modal.Volume.from_name("sentinai-qwen3-vl-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"


@app.cls(
    image=image,
    gpu=GPU,
    volumes={WEIGHTS_DIR: weights},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=1200,
    scaledown_window=300,
)
class Qwen3VL:
    @modal.enter()
    def load(self) -> None:
        import os

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        os.environ.setdefault("HF_HOME", WEIGHTS_DIR)
        self.processor = AutoProcessor.from_pretrained(MODEL_NAME, cache_dir=WEIGHTS_DIR)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            cache_dir=WEIGHTS_DIR,
        )
        weights.commit()

    def _run(self, frames_b64: list[str], prompt: str, metadata: dict) -> str:
        from PIL import Image

        images = [
            Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")
            for b in frames_b64
        ]
        context = (
            f"Video metadata (context only): camera={metadata.get('camera_id')}, "
            f"location={metadata.get('location')}, captured_at={metadata.get('captured_at')}, "
            f"duration_ms={metadata.get('duration_ms')}.\n"
        )
        content = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": context + prompt})
        messages = [{"role": "user", "content": content}]

        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        generated = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        trimmed = generated[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

    @modal.asgi_app()
    def web(self):
        # A single ASGI app exposes the documented `POST /observe` route, so the
        # client uses <base_url>/observe (see ModalVLMProvider). Exposing one
        # route per @fastapi_endpoint would give each its own URL with no path.
        from fastapi import FastAPI

        api = FastAPI()

        @api.post("/observe")
        def observe(payload: dict) -> dict:
            text = self._run(
                payload.get("frames_b64", []),
                payload.get("prompt", ""),
                payload.get("metadata", {}) or {},
            )
            return {"text": text, "model": MODEL_NAME}

        @api.get("/health")
        def health() -> dict:
            return {"status": "ok", "service": "qwen3-vl", "model": MODEL_NAME}

        return api
