from __future__ import annotations

from typing import Optional

from src.embedding.base import Embedder
from src.retrieval.vector_store import ChromaVectorStore
from src.types import Chunk


class NearestTopicFallback:
    """When a query is not in context, search the broader index for the
    nearest topic and return that single chunk for a friendly suggestion.
    """

    def __init__(self, store: ChromaVectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def suggest(self, query: str) -> Optional[Chunk]:
        if self.store.count() == 0:
            return None
        emb = self.embedder.embed_one(query)
        candidates = self.store.query(emb, top_k=1)
        if not candidates:
            return None
        return candidates[0]

    def suggest_top(self, query: str, n: int = 3) -> list[Chunk]:
        if self.store.count() == 0:
            return []
        emb = self.embedder.embed_one(query)
        return self.store.query(emb, top_k=n)
