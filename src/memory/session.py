from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Turn:
    role: str
    content: str
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


class SessionMemory:
    """Last N turns. New session resets state. Inactivity also resets."""

    def __init__(self, max_turns: int = 5, idle_timeout: int = 1800) -> None:
        self.max_turns = max_turns
        self.idle_timeout = idle_timeout
        self.buffer: deque[Turn] = deque(maxlen=max_turns * 2)
        self.last_activity = time.time()

    def add_turn(self, role: str, content: str, chunk_ids: Optional[list[str]] = None) -> None:
        now = time.time()
        if now - self.last_activity > self.idle_timeout:
            self.buffer.clear()
        self.buffer.append(Turn(role=role, content=content, retrieved_chunk_ids=chunk_ids or []))
        self.last_activity = now

    def reset(self) -> None:
        self.buffer.clear()
        self.last_activity = time.time()

    def history(self) -> list[dict]:
        return [{"role": t.role, "content": t.content} for t in self.buffer]
