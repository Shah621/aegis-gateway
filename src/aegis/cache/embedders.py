"""Text embedders for the semantic cache. All return L2-normalised float32 vectors.

* ``model2vec`` (default): static embeddings distilled from a sentence transformer - no GPU, no attention
  layers, microseconds per query, so the cache lookup adds no meaningful latency (``pip install
  aegis-gateway[semantic]``; the model downloads once from the Hugging Face Hub).
* ``route``: any embeddings model group configured in the gateway (OpenAI, a local TEI/vLLM server, ...).
* ``hashing``: signed feature hashing of word uni/bigrams - dependency-free, deterministic; good enough for
  near-duplicate questions and used by the test suite.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import re
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import numpy as np

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        words = _TOKEN.findall(text.lower())
        features = words + [f"{a} {b}" for a, b in itertools.pairwise(words)]
        for feature in features:
            h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
            vec[h % self.dimensions] += 1.0 if (h >> 63) & 1 else -1.0
        return vec

    async def embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.stack([self._vector(t) for t in texts]))


class Model2VecEmbedder:
    def __init__(self, model: str) -> None:
        self.model_name = model
        self._model: Any = None
        self._lock = asyncio.Lock()

    async def _load(self) -> Any:
        async with self._lock:
            if self._model is None:
                try:
                    from model2vec import StaticModel
                except ImportError as exc:  # pragma: no cover - depends on the optional extra
                    raise RuntimeError(
                        "the model2vec embedder needs `pip install aegis-gateway[semantic]`"
                    ) from exc
                self._model = await asyncio.to_thread(
                    StaticModel.from_pretrained, self.model_name, force_download=False
                )
        return self._model

    async def embed(self, texts: list[str]) -> np.ndarray:
        model = await self._load()
        vectors = await asyncio.to_thread(model.encode, texts)
        return _normalise(np.asarray(vectors, dtype=np.float32))


class RouteEmbedder:
    """Embeds through the gateway's own router (``fn`` returns OpenAI ``data[].embedding`` lists)."""

    def __init__(self, fn: Callable[[list[str]], Awaitable[list[list[float]]]]) -> None:
        self.fn = fn

    async def embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.asarray(await self.fn(texts), dtype=np.float32))
