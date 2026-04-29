from abc import ABC, abstractmethod
from typing import Optional

from src.types import Chunk


class Generator(ABC):
    @abstractmethod
    def generate(
        self,
        query: str,
        chunks: list[Chunk],
        history: Optional[list[dict]] = None,
        system_prompt_extra: str = "",
    ) -> str:
        ...
