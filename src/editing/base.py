from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional


class Editor(ABC):
    @abstractmethod
    def edit_section(self, file_path: Path, section_heading: str, new_content: str) -> str:
        """Return the new full file content (without writing)."""

    @abstractmethod
    def find_replace(self, file_path: Path, search: str, replacement: str) -> str:
        """Return the new full file content (without writing)."""

    @abstractmethod
    def write(self, file_path: Path, new_content: str) -> None:
        ...
