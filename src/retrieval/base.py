from abc import ABC, abstractmethod
from typing import Optional

from src.types import Chunk


class Retriever(ABC):
    """Returns a ranked list of chunks for a query."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 10, filters: Optional[dict] = None) -> list[Chunk]:
        ...


class VectorStore(ABC):
    """Persistent storage for embeddings + chunk metadata."""

    @abstractmethod
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...

    @abstractmethod
    def query(self, embedding: list[float], top_k: int, where: Optional[dict] = None) -> list[Chunk]: ...

    @abstractmethod
    def delete_by_source(self, source_file: str) -> None: ...

    @abstractmethod
    def all_chunks(self) -> list[Chunk]: ...

    @abstractmethod
    def count(self) -> int: ...
