from __future__ import annotations

import hashlib
import re
from typing import Iterable

from src.ingestion.base import Chunker
from src.ingestion.link_graph import extract_links
from src.types import Chunk

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _chunk_id(source_file: str, index: int, content: str) -> str:
    digest = hashlib.sha1(f"{source_file}:{index}:{content}".encode("utf-8")).hexdigest()[:10]
    return f"{source_file}::{index}::{digest}"


class StructuralChunker(Chunker):
    """Splits at H1/H2/H3 boundaries. Tracks heading path for context."""

    def chunk(self, document: dict) -> list[Chunk]:
        content: str = document["content"]
        path = str(document["path"])
        frontmatter = document.get("frontmatter", {})

        lines = content.splitlines(keepends=True)
        sections: list[dict] = []
        current_text: list[str] = []
        current_path: list[str] = []
        current_start = 0
        cursor = 0

        for line in lines:
            m = HEADING_RE.match(line.rstrip("\n"))
            if m:
                level = len(m.group(1))
                title = m.group(2).strip()
                if level <= 3:
                    if current_text:
                        text = "".join(current_text).strip()
                        if text:
                            sections.append({
                                "text": text,
                                "heading_path": list(current_path),
                                "char_start": current_start,
                                "char_end": cursor,
                            })
                    while len(current_path) >= level:
                        current_path.pop()
                    current_path = current_path[: level - 1] + [title]
                    current_path = current_path + ([] if len(current_path) >= level else [title])
                    current_path = current_path[:level]
                    if len(current_path) < level:
                        current_path = current_path + [title]
                    current_text = [line]
                    current_start = cursor
                    cursor += len(line)
                    continue
            current_text.append(line)
            cursor += len(line)

        if current_text:
            text = "".join(current_text).strip()
            if text:
                sections.append({
                    "text": text,
                    "heading_path": list(current_path),
                    "char_start": current_start,
                    "char_end": cursor,
                })

        chunks: list[Chunk] = []
        outbound_global = extract_links(content)
        for i, sec in enumerate(sections):
            cid = _chunk_id(path, i, sec["text"])
            outbound = extract_links(sec["text"])
            chunks.append(
                Chunk(
                    id=cid,
                    content=sec["text"],
                    source_file=path,
                    chunk_index=i,
                    char_start=sec["char_start"],
                    char_end=sec["char_end"],
                    heading_path=sec["heading_path"],
                    frontmatter=frontmatter,
                    outbound_links=outbound or outbound_global,
                )
            )
        if not chunks:
            cid = _chunk_id(path, 0, content)
            chunks.append(
                Chunk(
                    id=cid,
                    content=content.strip(),
                    source_file=path,
                    chunk_index=0,
                    char_start=0,
                    char_end=len(content),
                    heading_path=[],
                    frontmatter=frontmatter,
                    outbound_links=outbound_global,
                )
            )
        return chunks


class FixedSizeChunker(Chunker):
    """512-token-ish fixed window with 64-token overlap.

    Token approximation uses whitespace tokenisation, which is good enough for
    chunk sizing without requiring a real tokenizer.
    """

    def __init__(self, size: int = 512, overlap: int = 64) -> None:
        self.size = size
        self.overlap = overlap

    def chunk(self, document: dict) -> list[Chunk]:
        content: str = document["content"]
        path = str(document["path"])
        frontmatter = document.get("frontmatter", {})

        tokens = content.split()
        if not tokens:
            return []

        chunks: list[Chunk] = []
        step = max(1, self.size - self.overlap)
        cursor_token = 0
        chunk_idx = 0
        outbound_global = extract_links(content)
        while cursor_token < len(tokens):
            window = tokens[cursor_token : cursor_token + self.size]
            text = " ".join(window)
            cid = _chunk_id(path, chunk_idx, text)
            chunks.append(
                Chunk(
                    id=cid,
                    content=text,
                    source_file=path,
                    chunk_index=chunk_idx,
                    char_start=0,
                    char_end=len(text),
                    heading_path=[],
                    frontmatter=frontmatter,
                    outbound_links=outbound_global,
                )
            )
            chunk_idx += 1
            cursor_token += step
        return chunks


class SemanticChunker(Chunker):
    """Splits on sentence boundaries where consecutive sentence embeddings
    drop below a similarity threshold. Falls back to grouping by sentences
    when no embedder is provided.
    """

    SENTENCE_RE = re.compile(r"(?<=[\.\!\?])\s+")

    def __init__(self, embedder=None, threshold: float = 0.55, max_sentences: int = 8) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.max_sentences = max_sentences

    def chunk(self, document: dict) -> list[Chunk]:
        import numpy as np

        content: str = document["content"]
        path = str(document["path"])
        frontmatter = document.get("frontmatter", {})

        sentences = [s.strip() for s in self.SENTENCE_RE.split(content) if s.strip()]
        if not sentences:
            return []

        if self.embedder is None:
            groups = [sentences[i : i + self.max_sentences] for i in range(0, len(sentences), self.max_sentences)]
        else:
            embeddings = self.embedder.embed(sentences)
            embs = np.array(embeddings)
            embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
            groups: list[list[str]] = [[sentences[0]]]
            for i in range(1, len(sentences)):
                sim = float(embs[i] @ embs[i - 1])
                if sim < self.threshold or len(groups[-1]) >= self.max_sentences:
                    groups.append([sentences[i]])
                else:
                    groups[-1].append(sentences[i])

        chunks: list[Chunk] = []
        outbound_global = extract_links(content)
        for i, grp in enumerate(groups):
            text = " ".join(grp)
            cid = _chunk_id(path, i, text)
            chunks.append(
                Chunk(
                    id=cid,
                    content=text,
                    source_file=path,
                    chunk_index=i,
                    char_start=0,
                    char_end=len(text),
                    heading_path=[],
                    frontmatter=frontmatter,
                    outbound_links=outbound_global,
                )
            )
        return chunks


def get_chunker(strategy: str, embedder=None) -> Chunker:
    if strategy == "fixed":
        return FixedSizeChunker()
    if strategy == "semantic":
        return SemanticChunker(embedder=embedder)
    return StructuralChunker()
