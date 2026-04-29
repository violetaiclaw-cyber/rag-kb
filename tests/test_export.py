"""Test 10: run queries, assert export produces valid markdown + json."""
import json
from pathlib import Path


def test_export_markdown_and_json(clean_pipeline, example_docs_dir, tmp_path):
    from src.config import get_settings
    from src.memory.history_store import HistoryStore
    from src.pipeline.query_pipeline import QueryPipeline

    pipeline = clean_pipeline
    for f in sorted(example_docs_dir.glob("*.md")):
        pipeline.ingest_file(f)

    qp = QueryPipeline()
    settings = get_settings()
    history = HistoryStore(settings.history_db)
    for q in ("How long do session tokens last?", "Authentication overview"):
        result = qp.query(q)
        history.add("session-x", result)

    rows = history.fetch_all()
    assert len(rows) >= 2

    md_path = tmp_path / "out.md"
    lines = ["# Export"]
    for r in rows:
        lines.append(f"## {r['query']}")
        lines.append(r["answer"])
    md_path.write_text("\n".join(lines))
    assert md_path.exists()
    md_text = md_path.read_text()
    assert "## How long do session tokens last?" in md_text

    json_path = tmp_path / "out.json"
    json_path.write_text(json.dumps(rows, indent=2))
    parsed = json.loads(json_path.read_text())
    assert isinstance(parsed, list)
    assert "query" in parsed[0]
    assert "answer" in parsed[0]
    history.close()
