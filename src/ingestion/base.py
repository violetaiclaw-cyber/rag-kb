from abc import ABC, abstractmethod
from pathlib import Path

from src.types import Chunk


class Loader(ABC):
    """Reads source files into raw text plus structured metadata."""

    @abstractmethod
    def load(self, path: Path) -> dict:
        """Return {"content": str, "frontmatter": dict, "path": Path}."""


class Chunker(ABC):
    """Splits a loaded document into retrievable chunks."""

    @abstractmethod
    def chunk(self, document: dict) -> list[Chunk]:
        """Produce a list of Chunk objects from a loaded document dict."""
