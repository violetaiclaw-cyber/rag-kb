from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
logging.getLogger("chromadb").setLevel(logging.WARNING)

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.retrieval.base import VectorStore
from src.types import Chunk


class ChromaVectorStore(VectorStore):
    def __init__(self, persist_dir: Path, collection_name: str = "kb_main") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=embeddings,
            documents=[c.content for c in chunks],
            metadatas=[c.to_metadata() for c in chunks],
        )

    def query(self, embedding: list[float], top_k: int, where: Optional[dict] = None) -> list[Chunk]:
        if self.collection.count() == 0:
            return []
        kwargs = {"query_embeddings": [embedding], "n_results": min(top_k, self.collection.count())}
        if where:
            kwargs["where"] = where
        results = self.collection.query(**kwargs)
        return self._results_to_chunks(results)

    def delete_by_source(self, source_file: str) -> None:
        try:
            self.collection.delete(where={"source_file": source_file})
        except Exception:
            pass

    def all_chunks(self) -> list[Chunk]:
        if self.collection.count() == 0:
            return []
        results = self.collection.get()
        chunks: list[Chunk] = []
        ids = results.get("ids", [])
        docs = results.get("documents", [])
        metas = results.get("metadatas", [])
        for i, cid in enumerate(ids):
            chunks.append(Chunk.from_metadata(cid, docs[i] if i < len(docs) else "", metas[i] if i < len(metas) else {}))
        return chunks

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection.name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name="kb_main", metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def _results_to_chunks(results: dict) -> list[Chunk]:
        chunks: list[Chunk] = []
        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]
        for i, cid in enumerate(ids):
            chunk = Chunk.from_metadata(cid, docs[i] if i < len(docs) else "", metas[i] if i < len(metas) else {})
            if i < len(distances):
                chunk.score = max(0.0, 1.0 - float(distances[i]))
            chunks.append(chunk)
        return chunks
