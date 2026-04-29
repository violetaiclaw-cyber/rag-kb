from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

WIKILINK_RE = re.compile(r"\[\[([^\]\|\#]+)(?:#([^\]\|]+))?(?:\|[^\]]+)?\]\]")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+\.md)(?:#([^)]+))?\)")


def _norm(name: str) -> str:
    name = name.strip()
    if not name.endswith(".md"):
        name = f"{name}.md"
    return name


def extract_links(text: str) -> list[str]:
    """Return list of `file.md` or `file.md#heading` link targets."""
    out: list[str] = []
    for m in WIKILINK_RE.finditer(text):
        target = _norm(m.group(1))
        heading = m.group(2)
        out.append(f"{target}#{heading.strip()}" if heading else target)
    for m in MD_LINK_RE.finditer(text):
        target = m.group(2).strip()
        if not target.endswith(".md"):
            continue
        target = Path(target).name
        heading = m.group(3)
        out.append(f"{target}#{heading.strip()}" if heading else target)
    seen: set[str] = set()
    deduped: list[str] = []
    for x in out:
        if x not in seen:
            seen.add(x)
            deduped.append(x)
    return deduped


class LinkGraph:
    """Adjacency map: chunk_id -> [linked_chunk_ids]."""

    def __init__(self, persist_path: Optional[Path] = None) -> None:
        self.persist_path = Path(persist_path) if persist_path else None
        self.edges: dict[str, list[str]] = {}
        self.file_to_chunks: dict[str, list[str]] = {}
        if self.persist_path and self.persist_path.exists():
            self.load()

    def add_chunk(self, chunk_id: str, source_file: str, outbound_targets: list[str]) -> None:
        filename = Path(source_file).name
        self.file_to_chunks.setdefault(filename, []).append(chunk_id)
        self.edges[chunk_id] = list(outbound_targets)

    def remove_file(self, source_file: str) -> None:
        filename = Path(source_file).name
        chunk_ids = self.file_to_chunks.pop(filename, [])
        for cid in chunk_ids:
            self.edges.pop(cid, None)

    def neighbors(self, chunk_id: str) -> list[str]:
        """Return chunk_ids that this chunk links to."""
        targets = self.edges.get(chunk_id, [])
        out: list[str] = []
        for t in targets:
            if "#" in t:
                file_part, _heading = t.split("#", 1)
            else:
                file_part = t
            file_part = Path(file_part).name
            out.extend(self.file_to_chunks.get(file_part, []))
        seen: set[str] = set()
        deduped: list[str] = []
        for c in out:
            if c not in seen and c != chunk_id:
                seen.add(c)
                deduped.append(c)
        return deduped

    def save(self) -> None:
        if not self.persist_path:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        self.persist_path.write_text(json.dumps({
            "edges": self.edges,
            "file_to_chunks": self.file_to_chunks,
        }, indent=2))

    def load(self) -> None:
        if not self.persist_path or not self.persist_path.exists():
            return
        data = json.loads(self.persist_path.read_text())
        self.edges = data.get("edges", {})
        self.file_to_chunks = data.get("file_to_chunks", {})
