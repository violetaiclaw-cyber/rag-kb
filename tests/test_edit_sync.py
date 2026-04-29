"""Test 8: edit a file, assert stale chunks removed, new chunks indexed."""
from pathlib import Path


def test_edit_replaces_chunks_in_index(clean_pipeline, tmp_path):
    from src.pipeline.edit_pipeline import EditPipeline

    src = tmp_path / "doc.md"
    original = "# Doc\n\n## Section A\n\nFirst version of Section A content.\n\n## Section B\n\nB content.\n"
    src.write_text(original)
    pipeline = clean_pipeline
    pipeline.ingest_file(src)

    chunks_before = pipeline.store.all_chunks()
    section_a_text = next(c.content for c in chunks_before if "First version" in c.content)
    assert "First version" in section_a_text

    edit = EditPipeline(ingest=pipeline)
    edit.apply_section(src, "Section A", "Replaced Section A content with new wording.")

    chunks_after = pipeline.store.all_chunks()
    bodies = [c.content for c in chunks_after]
    assert any("Replaced Section A" in b for b in bodies)
    assert not any("First version" in b for b in bodies)
    assert any("B content" in b for b in bodies)
