from __future__ import annotations

from src.reranking.base import Reranker
from src.types import Chunk

_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import CrossEncoder

        _MODEL = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _MODEL


class CrossEncoderReranker(Reranker):
    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        if not chunks:
            return []
        model = _get_model()
        pairs = [(query, c.content) for c in chunks]
        scores = model.predict(pairs)
        for c, s in zip(chunks, scores):
            c.score = float(s)
        return sorted(chunks, key=lambda c: c.score, reverse=True)[:top_k]


class NoopReranker(Reranker):
    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        return chunks[:top_k]
