"""Embedding backends: a local ONNX MiniLM model and an offline hashing fallback."""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from app.config import Settings
from app.utils.logging import get_logger

log = get_logger("embeddings")


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LocalEmbedder:
    """all-MiniLM-L6-v2 through ONNX. The ~80 MB model is downloaded once and cached."""
    name = "local:all-MiniLM-L6-v2"

    def __init__(self):
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        self._fn = ONNXMiniLM_L6_V2()
        self.embed(["warm up"])  # download and load now, so failures surface here

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self._fn(texts)]


class HashEmbedder:
    """Lexical feature hashing. No download and no semantics; used in tests and as a last resort."""
    name = "hash:lexical-512"
    _STOP = set("a an the of to in on for and or is are was were our we do did does what which who how show me each with by".split())

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * 512
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in self._STOP:
                continue
            stem = re.sub(r"(ies|es|s|ing|ed)$", "", word) or word
            for feature, weight in [(stem, 1.0)] + [(stem[i:i + 4], .3) for i in range(max(0, len(stem) - 3))]:
                vec[int.from_bytes(hashlib.md5(feature.encode()).digest()[:4], "big") % 512] += weight
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def get_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hash":
        return HashEmbedder()
    try:
        return LocalEmbedder()
    except Exception as exc:  # no network on first run
        log.warning("local embedding model unavailable, using lexical fallback", extra={"error": str(exc)})
        return HashEmbedder()
