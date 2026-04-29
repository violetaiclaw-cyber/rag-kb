from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.types import QueryResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    timestamp TEXT NOT NULL,
    query TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources TEXT,
    groundedness REAL,
    warnings TEXT,
    not_in_context INTEGER DEFAULT 0,
    mock_mode INTEGER DEFAULT 0
);
"""


class HistoryStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute(SCHEMA)
        self.conn.commit()

    def add(self, session_id: str, result: QueryResult) -> int:
        sources = json.dumps([
            {"file": c.source_file, "chunk": c.chunk_index, "score": c.score}
            for c in result.chunks
        ])
        groundedness = result.groundedness.score if result.groundedness else None
        warnings = json.dumps(result.warnings)
        cur = self.conn.execute(
            "INSERT INTO queries (session_id, timestamp, query, answer, sources, groundedness, warnings, not_in_context, mock_mode) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                datetime.now(timezone.utc).isoformat(),
                result.query,
                result.answer,
                sources,
                groundedness,
                warnings,
                int(result.not_in_context),
                int(result.mock_mode),
            ),
        )
        self.conn.commit()
        return cur.lastrowid or 0

    def fetch_all(self, since: Optional[str] = None) -> list[dict]:
        if since:
            rows = self.conn.execute(
                "SELECT * FROM queries WHERE timestamp >= ? ORDER BY id ASC", (since,)
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM queries ORDER BY id ASC"
            ).fetchall()
        cols = [c[0] for c in self.conn.execute("SELECT * FROM queries LIMIT 0").description]
        return [dict(zip(cols, row)) for row in rows]

    def close(self) -> None:
        self.conn.close()
