from __future__ import annotations

from src.ingestion.link_graph import LinkGraph
from src.retrieval.vector_store import ChromaVectorStore
from src.types import Chunk


class GraphExpander:
    def __init__(self, link_graph: LinkGraph, store: ChromaVectorStore, max_neighbors: int = 5) -> None:
        self.link_graph = link_graph
        self.store = store
        self.max_neighbors = max_neighbors

    def expand(self, base_chunks: list[Chunk]) -> list[Chunk]:
        if not base_chunks:
            return []
        existing_ids = {c.id for c in base_chunks}
        existing_id_to_score = {c.id: c.score for c in base_chunks}
        all_chunks = self.store.all_chunks()
        chunk_index = {c.id: c for c in all_chunks}
        expanded: list[Chunk] = list(base_chunks)
        added = 0
        for parent in base_chunks:
            if added >= self.max_neighbors:
                break
            for neighbor_id in self.link_graph.neighbors(parent.id):
                if neighbor_id in existing_ids:
                    continue
                if neighbor_id not in chunk_index:
                    continue
                neighbor = chunk_index[neighbor_id]
                neighbor.score = existing_id_to_score.get(parent.id, 0.0) * 0.7
                neighbor.extras = {"linked_from": parent.id, "linked_from_file": parent.source_file}
                expanded.append(neighbor)
                existing_ids.add(neighbor_id)
                added += 1
                if added >= self.max_neighbors:
                    break
        return expanded
