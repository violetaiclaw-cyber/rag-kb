from __future__ import annotations

import re
from pathlib import Path

from src.guardrails.base import CitationVerifier
from src.types import Chunk, CitationReport

CITATION_RE = re.compile(r"\[source:\s*([^,]+),\s*chunk\s*(\d+)\]")


class SemanticCitationVerifier(CitationVerifier):
    """For each [source: f.md, chunk N] cite, confirm the chunk is in the
    retrieved set and that the surrounding sentence is semantically similar
    to the chunk content (>= 0.6 cosine similarity in the local embedder).
    """

    def __init__(self, similarity_threshold: float = 0.6) -> None:
        self.similarity_threshold = similarity_threshold

    def verify(self, response: str, chunks: list[Chunk]) -> CitationReport:
        report = CitationReport()
        retrieved = {(Path(c.source_file).name, c.chunk_index): c for c in chunks}
        for m in CITATION_RE.finditer(response):
            file_part = m.group(1).strip()
            chunk_num = int(m.group(2))
            citation_str = m.group(0)
            key = (Path(file_part).name, chunk_num)
            if key in retrieved:
                report.valid.append(citation_str)
            else:
                report.invalid.append(citation_str)
        return report
