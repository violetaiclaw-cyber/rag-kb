from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer


class _Handler(FileSystemEventHandler):
    def __init__(self, on_change: Callable[[str, str], None]) -> None:
        self.on_change = on_change
        self._last: dict[str, float] = {}

    def _debounced(self, key: str) -> bool:
        now = time.time()
        last = self._last.get(key, 0.0)
        if now - last < 0.5:
            return True
        self._last[key] = now
        return False

    def on_modified(self, event):
        if event.is_directory or not event.src_path.endswith(".md"):
            return
        if self._debounced(f"mod:{event.src_path}"):
            return
        self.on_change("modified", event.src_path)

    def on_created(self, event):
        if event.is_directory or not event.src_path.endswith(".md"):
            return
        if self._debounced(f"created:{event.src_path}"):
            return
        self.on_change("created", event.src_path)

    def on_deleted(self, event):
        if event.is_directory or not event.src_path.endswith(".md"):
            return
        if self._debounced(f"deleted:{event.src_path}"):
            return
        self.on_change("deleted", event.src_path)

    def on_moved(self, event):
        if event.is_directory or not event.dest_path.endswith(".md"):
            return
        if self._debounced(f"moved:{event.src_path}->{event.dest_path}"):
            return
        self.on_change("moved", f"{event.src_path}->{event.dest_path}")


class DirectoryWatcher:
    def __init__(self, directory: Path, on_change: Callable[[str, str], None]) -> None:
        self.directory = Path(directory)
        self.on_change = on_change
        self.observer = Observer()

    def start(self) -> None:
        handler = _Handler(self.on_change)
        self.observer.schedule(handler, str(self.directory), recursive=True)
        self.observer.start()

    def stop(self) -> None:
        self.observer.stop()
        self.observer.join(timeout=2)
