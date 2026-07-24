"""Modal service: Cosmos Reason2-8B evidence verification.

Cosmos performs ONLY final evidence verification over the structured package —
it never receives video frames, never creates observations, never changes the
deterministic score or gates. It returns a constrained JSON conclusion.

HTTP contract (packages/providers/modal_providers.ModalReasoningProvider):
    POST /verify
      { "system": "<verifier system prompt>",
        "prompt":  "<evidence package + instruction>",
        "schema":  { <JSON schema for the conclusion> } }
    -> { "text": "<JSON string matching schema>", "model": "nvidia/Cosmos-Reason2-8B" }

The application always re-validates the returned JSON with Pydantic and enforces
the three allowed final statuses, so this endpoint only needs to emit JSON.

Deploy:
    modal deploy modal_services/cosmos_service.py
"""
from __future__ import annotations

import json

import modal

MODEL_NAME = "nvidia/Cosmos-Reason2-8B"
GPU = "L40S"

app = modal.App("sentinai-cosmos-reason2")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "transformers>=4.46",
        "torch>=2.4",
        "accelerate>=0.34",
        "hf-transfer",
        "fastapi",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

weights = modal.Volume.from_name("sentinai-cosmos-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"


@app.cls(
    image=image,
    gpu=GPU,
    volumes={WEIGHTS_DIR: weights},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=1200,
    scaledown_window=120,  # Keep warm 2 min after every inference
)
class CosmosReason2:
    @modal.enter()
    def load(self) -> None:
        import os

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        os.environ.setdefault("HF_HOME", WEIGHTS_DIR)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=WEIGHTS_DIR)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto", cache_dir=WEIGHTS_DIR
        )
        weights.commit()

    def _run(self, system: str, prompt: str, schema: dict) -> str:
        instruction = (
            system
            + "\n\nReturn ONLY a JSON object matching this schema (no prose, no code "
            "fences):\n" + json.dumps(schema)
            + "\n\n" + prompt
        )
        messages = [{"role": "user", "content": instruction}]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        generated = self.model.generate(inputs, max_new_tokens=1024, do_sample=False)
        text = self.tokenizer.decode(
            generated[0][inputs.shape[1]:], skip_special_tokens=True
        ).strip()
        return _extract_json(text)

    @modal.asgi_app()
    def web(self):
        # Single ASGI app exposing the documented `POST /verify` route so the
        # client uses <base_url>/verify (see ModalReasoningProvider).
        from fastapi import FastAPI

        api = FastAPI()

        @api.post("/verify")
        def verify(payload: dict) -> dict:
            text = self._run(
                payload.get("system", ""),
                payload.get("prompt", ""),
                payload.get("schema", {}),
            )
            return {"text": text, "model": MODEL_NAME}

        @api.get("/health")
        def health() -> dict:
            return {"status": "ok", "service": "cosmos-reason2", "model": MODEL_NAME}

        return api


def _extract_json(text: str) -> str:
    """Best-effort strip of code fences / surrounding prose to isolate the JSON."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    return text.strip()
