"""Deterministic mock VLM provider.

Selects a scripted observation from the versioned seed-scenario config:
  1. filename substring match against a seed scenario, else
  2. deterministic index into the default bank via SHA-256 of the video bytes.

No randomness, no vision models. Output is clearly labeled as mocked.
"""
from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

import yaml

from .base import VLMRequest, VLMResult
from .prompts import VLM_PROMPT_VERSION

MOCK_VLM_MODEL = "mock-vlm/deterministic-1"


@lru_cache
def _load_scenarios(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


class MockVLMProvider:
    name = "mock"

    def __init__(self, seed_scenarios_path: str):
        self._path = seed_scenarios_path

    def observe(self, request: VLMRequest) -> VLMResult:
        started = time.monotonic()
        data = _load_scenarios(self._path)
        text = self._match_scenario(data, request.filename)
        if text is None:
            bank = data["default_bank"]
            index = int(request.video_sha256, 16) % len(bank)
            text = bank[index]
        return VLMResult(
            text=text.strip(),
            provider=self.name,
            model_version=MOCK_VLM_MODEL,
            prompt_version=VLM_PROMPT_VERSION,
            frame_refs=request.frame_refs,
            mocked=True,
            latency_ms=int((time.monotonic() - started) * 1000),
        )

    @staticmethod
    def _match_scenario(data: dict, filename: str) -> str | None:
        lowered = filename.lower()
        for scenario in data.get("scenarios", []):
            for side in ("a", "b"):
                spec = scenario.get(side) or {}
                for pattern in spec.get("match", []):
                    if pattern.lower() in lowered:
                        return spec["text"]
        return None
