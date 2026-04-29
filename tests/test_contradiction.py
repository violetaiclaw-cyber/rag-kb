"""Test 5: ingest two conflicting docs, assert conflict detected + stored."""
from pathlib import Path


def test_contradiction_detected_and_stored(clean_pipeline, tmp_path):
    a = tmp_path / "doc_a.md"
    a.write_text("# Auth\n\n## Session\n\nSession tokens are valid for 60 minutes from issuance.\n")
    b = tmp_path / "doc_b.md"
    b.write_text("# Config\n\n## Session timeout\n\nSession tokens last 90 minutes by default.\n")

    pipeline = clean_pipeline
    pipeline.ingest_file(a)
    pipeline.ingest_file(b)

    pipeline.conflict_store.load()
    assert len(pipeline.conflict_store.conflicts) >= 1
    pair = pipeline.conflict_store.conflicts[0]
    files = {Path(pair.claim_a["source"]).name, Path(pair.claim_b["source"]).name}
    assert "doc_a.md" in files and "doc_b.md" in files
