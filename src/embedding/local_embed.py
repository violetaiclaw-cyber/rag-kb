from __future__ import annotations

import os

from src.embedding.base import Embedder

_MODEL = None


def _get_model(name: str = "all-MiniLM-L6-v2"):
    global _MODEL
    if _MODEL is None:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(name)
    return _MODEL


class LocalEmbedder(Embedder):
    """sentence-transformers/all-MiniLM-L6-v2. 384-dim vectors, CPU-friendly."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._dim = 384

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = _get_model(self.model_name)
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]
