from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.config import Settings, get_settings
from src.editing.diff_preview import render_unified_diff
from src.editing.md_editor import MarkdownEditor
from src.editing.sync import append_edit_log
from src.pipeline.ingest_pipeline import IngestPipeline


class EditPipeline:
    def __init__(self, settings: Optional[Settings] = None, ingest: Optional[IngestPipeline] = None) -> None:
        self.settings = settings or get_settings()
        self.editor = MarkdownEditor()
        self.ingest = ingest or IngestPipeline(self.settings)

    def preview_section(self, file_path: Path, section: str, content: str) -> str:
        original = Path(file_path).read_text(encoding="utf-8")
        updated = self.editor.edit_section(file_path, section, content)
        return render_unified_diff(original, updated, str(file_path))

    def preview_replace(self, file_path: Path, search: str, replacement: str) -> str:
        original = Path(file_path).read_text(encoding="utf-8")
        updated = self.editor.find_replace(file_path, search, replacement)
        return render_unified_diff(original, updated, str(file_path))

    def apply_section(self, file_path: Path, section: str, content: str) -> dict:
        original = Path(file_path).read_text(encoding="utf-8")
        updated = self.editor.edit_section(file_path, section, content)
        self.editor.write(file_path, updated)
        append_edit_log(self.settings.edits_log, file_path, original, updated)
        ingest_result = self.ingest.ingest_file(file_path)
        return {"diff": render_unified_diff(original, updated, str(file_path)), "ingest": ingest_result}

    def apply_replace(self, file_path: Path, search: str, replacement: str) -> dict:
        original = Path(file_path).read_text(encoding="utf-8")
        updated = self.editor.find_replace(file_path, search, replacement)
        self.editor.write(file_path, updated)
        append_edit_log(self.settings.edits_log, file_path, original, updated)
        ingest_result = self.ingest.ingest_file(file_path)
        return {"diff": render_unified_diff(original, updated, str(file_path)), "ingest": ingest_result}
