from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Optional

from src.config import Settings, get_settings
from src.embedding.openai_embed import get_embedder
from src.guardrails.contradiction import (
    ConflictStore,
    NLIContradictionDetector,
    detect_contradictions_for_chunk,
)
from src.ingestion.chunker import get_chunker
from src.ingestion.link_graph import LinkGraph
from src.ingestion.markdown_loader import MarkdownLoader
from src.retrieval.vector_store import ChromaVectorStore
from src.types import Chunk


class IngestPipeline:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.loader = MarkdownLoader()
        self.embedder = get_embedder(self.settings.embedding_backend, self.settings.openai_api_key)
        self.chunker = get_chunker(self.settings.chunk_strategy, embedder=self.embedder)
        self.store = ChromaVectorStore(self.settings.chroma_persist_dir)
        self.link_graph = LinkGraph(self.settings.link_graph_file)
        self.conflict_store = ConflictStore(self.settings.conflicts_file)
        self.detector = NLIContradictionDetector()

    def ingest_file(self, path: Path, check_contradictions: bool = True) -> dict:
        path = Path(path)
        t0 = time.time()
        existing_before = self.store.all_chunks() if check_contradictions else []
        self.store.delete_by_source(str(path))
        self.link_graph.remove_file(str(path))
        self.conflict_store.remove_by_source(str(path))

        document = self.loader.load(path)
        chunks = self.chunker.chunk(document)
        if not chunks:
            return {"path": str(path), "chunks": 0, "duration": time.time() - t0, "conflicts": 0}

        embeddings = self.embedder.embed([c.content for c in chunks])
        self.store.upsert(chunks, embeddings)
        for c in chunks:
            self.link_graph.add_chunk(c.id, c.source_file, c.outbound_links)
        self.link_graph.save()

        conflicts_found = 0
        if check_contradictions and existing_before:
            for new_c in chunks:
                pairs = detect_contradictions_for_chunk(
                    new_c, existing_before, self.embedder, self.detector
                )
                for other, this in pairs:
                    added = self.conflict_store.add(
                        claim_a={
                            "text": other.content[:200],
                            "source": Path(other.source_file).name,
                            "chunk": other.chunk_index,
                        },
                        claim_b={
                            "text": this.content[:200],
                            "source": Path(this.source_file).name,
                            "chunk": this.chunk_index,
                        },
                    )
                    if added:
                        conflicts_found += 1
        return {
            "path": str(path),
            "chunks": len(chunks),
            "duration": time.time() - t0,
            "conflicts": conflicts_found,
        }

    def ingest_paths(self, paths: Iterable[Path]) -> list[dict]:
        results: list[dict] = []
        for p in paths:
            results.append(self.ingest_file(Path(p)))
        return results

    def remove_file(self, path: Path) -> None:
        self.store.delete_by_source(str(path))
        self.link_graph.remove_file(str(path))
        self.link_graph.save()
        self.conflict_store.remove_by_source(str(path))
