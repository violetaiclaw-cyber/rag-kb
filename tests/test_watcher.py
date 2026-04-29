"""Test 9: write a file to a watched dir, assert auto-reindex triggers."""
import time
from pathlib import Path
from threading import Event


def test_watcher_triggers_reindex(clean_pipeline, tmp_path):
    from src.ingestion.watcher import DirectoryWatcher

    pipeline = clean_pipeline
    seen = Event()
    paths_seen: list[str] = []

    def on_change(kind: str, path_str: str) -> None:
        paths_seen.append(f"{kind}:{path_str}")
        if kind in ("created", "modified") and path_str.endswith(".md"):
            try:
                pipeline.ingest_file(Path(path_str))
            except Exception:
                pass
            seen.set()

    watcher = DirectoryWatcher(tmp_path, on_change)
    watcher.start()
    try:
        time.sleep(0.4)
        target = tmp_path / "new_doc.md"
        target.write_text("# New\n\n## A\n\nNew content was added here.\n")
        seen.wait(timeout=8.0)
        time.sleep(0.4)
    finally:
        watcher.stop()

    assert seen.is_set(), f"watcher never fired; paths: {paths_seen}"
    bodies = [c.content for c in pipeline.store.all_chunks()]
    assert any("New content was added here" in b for b in bodies)
