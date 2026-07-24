"""Deterministic mock embedding provider.

Hashed bag-of-words: each token maps (via SHA-256 seed) to a fixed unit vector;
the text embedding is the normalized token-vector sum. Texts sharing vocabulary
terms therefore have genuinely higher cosine similarity, and results are fully
deterministic across runs and machines. No model weights required.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from functools import lru_cache

from .base import EmbeddingResult
from .embedding_text import EMBEDDING_INPUT_VERSION

MOCK_EMBEDDING_MODEL = "mock-embedding/hashed-bow-1"


@lru_cache(maxsize=8192)
def _token_vector(token: str, dimension: int) -> tuple[float, ...]:
    out: list[float] = []
    counter = 0
    while len(out) < dimension:
        digest = hashlib.sha256(f"{token}:{counter}".encode()).digest()
        for i in range(0, len(digest) - 1, 2):
            if len(out) >= dimension:
                break
            # two bytes → value in [-1, 1)
            val = int.from_bytes(digest[i : i + 2], "big") / 32768.0 - 1.0
            out.append(val)
        counter += 1
    norm = math.sqrt(sum(v * v for v in out)) or 1.0
    return tuple(v / norm for v in out)


class MockEmbeddingProvider:
    name = "mock"

    def __init__(self, dimension: int = 1024):
        self._dimension = dimension

    def embed(self, text: str) -> EmbeddingResult:
        started = time.monotonic()
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        vector = [0.0] * self._dimension
        for token in tokens:
            tv = _token_vector(token, self._dimension)
            for i, v in enumerate(tv):
                vector[i] += v
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        vector = [v / norm for v in vector]
        return EmbeddingResult(
            vector=vector,
            provider=self.name,
            model_version=MOCK_EMBEDDING_MODEL,
            input_version=EMBEDDING_INPUT_VERSION,
            mocked=True,
            latency_ms=int((time.monotonic() - started) * 1000),
        )
