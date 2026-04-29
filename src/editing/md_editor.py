from __future__ import annotations

import re
from pathlib import Path

from src.editing.base import Editor

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


class MarkdownEditor(Editor):
    """Surgical edits on markdown files. Preserves all surrounding content."""

    def edit_section(self, file_path: Path, section_heading: str, new_content: str) -> str:
        text = Path(file_path).read_text(encoding="utf-8")
        lines = text.splitlines(keepends=True)
        start_idx = None
        section_level = 0
        target = section_heading.strip()
        for i, line in enumerate(lines):
            m = HEADING_RE.match(line.rstrip("\n"))
            if not m:
                continue
            if m.group(2).strip() == target:
                start_idx = i
                section_level = len(m.group(1))
                break
        if start_idx is None:
            raise ValueError(f"Section '{section_heading}' not found in {file_path}")

        end_idx = len(lines)
        for j in range(start_idx + 1, len(lines)):
            m = HEADING_RE.match(lines[j].rstrip("\n"))
            if m and len(m.group(1)) <= section_level:
                end_idx = j
                break

        head = "".join(lines[: start_idx + 1])
        tail = "".join(lines[end_idx:])
        body = new_content.rstrip() + "\n\n"
        return head + body + tail

    def find_replace(self, file_path: Path, search: str, replacement: str) -> str:
        text = Path(file_path).read_text(encoding="utf-8")
        if search not in text:
            raise ValueError(f"Search text not found in {file_path}")
        return text.replace(search, replacement)

    def write(self, file_path: Path, new_content: str) -> None:
        Path(file_path).write_text(new_content, encoding="utf-8")
