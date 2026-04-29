from __future__ import annotations

from typing import Optional

from src.embedding.base import Embedder
from src.retrieval.base import Retriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_store import ChromaVectorStore
from src.types import Chunk


def reciprocal_rank_fusion(
    rankings: list[list[Chunk]], k: int = 60
) -> list[Chunk]:
    """Standard RRF: score = sum over rankings of 1/(k + rank).

    Returns chunks sorted by fused score, with the score field overwritten.
    """
    fused: dict[str, tuple[float, Chunk]] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking):
            inc = 1.0 / (k + rank + 1)
            if chunk.id in fused:
                prev_score, prev_chunk = fused[chunk.id]
                fused[chunk.id] = (prev_score + inc, prev_chunk)
            else:
                fused[chunk.id] = (inc, chunk)
    result: list[Chunk] = []
    for cid, (score, chunk) in sorted(fused.items(), key=lambda kv: kv[1][0], reverse=True):
        chunk.score = score
        result.append(chunk)
    return result


class HybridRetriever(Retriever):
    """Combine vector + BM25 with Reciprocal Rank Fusion."""

    def __init__(
        self,
        store: ChromaVectorStore,
        embedder: Embedder,
        bm25: BM25Retriever,
        vector_top: int = 20,
        bm25_top: int = 20,
        fused_top: int = 10,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.bm25 = bm25
        self.vector_top = vector_top
        self.bm25_top = bm25_top
        self.fused_top = fused_top

    def retrieve(self, query: str, top_k: int = 10, filters: Optional[dict] = None) -> list[Chunk]:
        emb = self.embedder.embed_one(query)
        where = self._filters_to_where(filters)
        vec_results = self.store.query(emb, top_k=self.vector_top, where=where)
        bm25_results = self.bm25.retrieve(query, top_k=self.bm25_top, filters=filters)
        fused = reciprocal_rank_fusion([vec_results, bm25_results])
        return fused[: max(top_k, self.fused_top)][:top_k] if top_k else fused[: self.fused_top]

    @staticmethod
    def _filters_to_where(filters: Optional[dict]) -> Optional[dict]:
        if not filters:
            return None
        clauses: list[dict] = []
        for k, v in filters.items():
            if k == "tags":
                clauses.append({"frontmatter_tags": {"$contains": v}})
            else:
                clauses.append({k: v})
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}
