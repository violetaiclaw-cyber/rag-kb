"""Test 6: assert follow-up query resolves correctly using prior turn."""
from pathlib import Path


def test_followup_uses_prior_turn(clean_pipeline, example_docs_dir):
    from src.memory.session import SessionMemory
    from src.pipeline.query_pipeline import QueryPipeline

    pipeline = clean_pipeline
    for f in sorted(example_docs_dir.glob("*.md")):
        pipeline.ingest_file(f)

    qp = QueryPipeline(session=SessionMemory(max_turns=5))
    qp.query("How long do session tokens last?")
    result = qp.query("And how do I extend that?")

    sources = {Path(c.source_file).name for c in result.chunks}
    assert "auth.md" in sources
    assert "extend" in result.answer.lower() or "refresh" in result.answer.lower()
    assert any(t["role"] == "user" and "session" in t["content"].lower() for t in qp.session.history())
