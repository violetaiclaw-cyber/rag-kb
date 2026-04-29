from __future__ import annotations

import re
from typing import Optional

from rank_bm25 import BM25Okapi

from src.retrieval.base import Retriever, VectorStore
from src.types import Chunk

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


class BM25Retriever(Retriever):
    """Builds a BM25 index over all chunks in the vector store on demand."""

    def __init__(self, store: VectorStore) -> None:
        self.store = store
        self._chunks: list[Chunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._dirty = True

    def invalidate(self) -> None:
        self._dirty = True

    def _refresh(self) -> None:
        self._chunks = self.store.all_chunks()
        if not self._chunks:
            self._bm25 = None
        else:
            self._bm25 = BM25Okapi([_tokenize(c.content) for c in self._chunks])
        self._dirty = False

    def retrieve(self, query: str, top_k: int = 10, filters: Optional[dict] = None) -> list[Chunk]:
        if self._dirty or self._bm25 is None:
            self._refresh()
        if not self._chunks or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        max_score = float(max(scores)) if len(scores) else 0.0
        idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        out: list[Chunk] = []
        for i in idxs:
            if scores[i] <= 0:
                continue
            chunk = self._chunks[i]
            chunk.score = float(scores[i]) / max_score if max_score > 0 else 0.0
            out.append(chunk)
        return out
