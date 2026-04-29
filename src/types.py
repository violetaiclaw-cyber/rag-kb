from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Chunk:
    """A retrievable unit of source content."""

    id: str
    content: str
    source_file: str
    chunk_index: int
    char_start: int = 0
    char_end: int = 0
    heading_path: list[str] = field(default_factory=list)
    frontmatter: dict[str, Any] = field(default_factory=dict)
    outbound_links: list[str] = field(default_factory=list)
    score: float = 0.0
    extras: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        """Flatten to a dict that ChromaDB will accept (only primitives)."""
        return {
            "source_file": self.source_file,
            "chunk_index": self.chunk_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "heading_path": "::".join(self.heading_path),
            "frontmatter_tags": ",".join(self.frontmatter.get("tags", []) or []),
            "outbound_links": ",".join(self.outbound_links),
        }

    @classmethod
    def from_metadata(cls, chunk_id: str, content: str, meta: dict[str, Any]) -> "Chunk":
        tags_raw = meta.get("frontmatter_tags", "")
        tags = [t for t in tags_raw.split(",") if t] if tags_raw else []
        links_raw = meta.get("outbound_links", "")
        links = [l for l in links_raw.split(",") if l] if links_raw else []
        heading_raw = meta.get("heading_path", "")
        heading_path = [h for h in heading_raw.split("::") if h] if heading_raw else []
        return cls(
            id=chunk_id,
            content=content,
            source_file=meta.get("source_file", ""),
            chunk_index=int(meta.get("chunk_index", 0)),
            char_start=int(meta.get("char_start", 0)),
            char_end=int(meta.get("char_end", 0)),
            heading_path=heading_path,
            frontmatter={"tags": tags} if tags else {},
            outbound_links=links,
        )


@dataclass
class GroundednessReport:
    score: float
    threshold: float
    sentence_scores: list[tuple[str, float, str]] = field(default_factory=list)
    ungrounded_indices: list[int] = field(default_factory=list)

    @property
    def passes(self) -> bool:
        return self.score >= self.threshold


@dataclass
class CitationReport:
    valid: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)

    @property
    def all_valid(self) -> bool:
        return not self.invalid


@dataclass
class Conflict:
    id: str
    claim_a: dict[str, Any]
    claim_b: dict[str, Any]
    detected_at: str
    resolved: bool = False


@dataclass
class QueryResult:
    query: str
    answer: str
    chunks: list[Chunk] = field(default_factory=list)
    groundedness: Optional[GroundednessReport] = None
    citations: Optional[CitationReport] = None
    warnings: list[str] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    not_in_context: bool = False
    nearest_topic: Optional[Chunk] = None
    mock_mode: bool = False
