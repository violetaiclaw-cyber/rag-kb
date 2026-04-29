"""Test 7: query absent topic, assert NOT_IN_CONTEXT + nearest-topic suggestion."""
from pathlib import Path


def test_not_in_context_returns_suggestion(clean_pipeline, example_docs_dir):
    from src.pipeline.query_pipeline import QueryPipeline

    pipeline = clean_pipeline
    for f in sorted(example_docs_dir.glob("*.md")):
        pipeline.ingest_file(f)

    qp = QueryPipeline()
    result = qp.query("What is the deployment timeout?")

    assert result.not_in_context
    assert "NOT_IN_CONTEXT" in result.answer
    assert result.nearest_topic is not None
    assert any("NEAREST TOPIC" in w for w in result.warnings)
