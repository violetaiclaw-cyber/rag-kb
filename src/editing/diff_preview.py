from __future__ import annotations

import difflib
from pathlib import Path


def render_unified_diff(original: str, updated: str, filename: str) -> str:
    diff = difflib.unified_diff(
        original.splitlines(keepends=True),
        updated.splitlines(keepends=True),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
    )
    return "".join(diff)


def render_rich_diff(original: str, updated: str, filename: str) -> str:
    """Returns the unified diff with simple +/- prefixes for terminal display."""
    return render_unified_diff(original, updated, filename)
