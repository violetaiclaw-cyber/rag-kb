from pathlib import Path

import frontmatter

from src.ingestion.base import Loader


class MarkdownLoader(Loader):
    """Frontmatter-aware markdown loader.

    Strips HTML comments at the very top of the file (used by example_docs to
    annotate what each test fixture exercises) before parsing frontmatter.
    """

    def load(self, path: Path) -> dict:
        path = Path(path)
        raw = path.read_text(encoding="utf-8")
        cleaned = self._strip_leading_comments(raw)
        post = frontmatter.loads(cleaned)
        return {
            "path": path,
            "content": post.content,
            "frontmatter": dict(post.metadata),
        }

    @staticmethod
    def _strip_leading_comments(text: str) -> str:
        out = text
        while out.lstrip().startswith("<!--"):
            stripped = out.lstrip()
            end = stripped.find("-->")
            if end == -1:
                break
            offset = len(out) - len(stripped)
            out = out[: offset] + stripped[end + 3 :]
            out = out.lstrip("\n")
        return out
