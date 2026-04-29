from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

from src.editing.diff_preview import render_unified_diff


def append_edit_log(log_path: Path, file_path: Path, original: str, updated: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    diff = render_unified_diff(original, updated, str(file_path))
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n=== {datetime.now(timezone.utc).isoformat()} :: {file_path} ===\n")
        f.write(diff)
        f.write("\n")
