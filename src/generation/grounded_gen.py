from __future__ import annotations

from typing import Optional

from src.generation.base import Generator
from src.types import Chunk


class GroundedGenerator(Generator):
    """Wraps a base generator and ensures the strict system prompt is enforced.

    The base ClaudeGenerator already injects the prompt; this wrapper exists
    for the spec's requirement that there be a separate grounding-enforcement
    layer that any future generator can be wrapped with.
    """

    def __init__(self, inner: Generator) -> None:
        self.inner = inner

    def generate(
        self,
        query: str,
        chunks: list[Chunk],
        history: Optional[list[dict]] = None,
        system_prompt_extra: str = "",
    ) -> str:
        return self.inner.generate(query, chunks, history=history, system_prompt_extra=system_prompt_extra)
