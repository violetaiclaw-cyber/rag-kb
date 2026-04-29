from __future__ import annotations

from typing import Optional

from src.generation.base import Generator
from src.types import Chunk

STRICT_SYSTEM_PROMPT = """You are a precise knowledge assistant. Your ONLY source of truth is the context provided below. Rules you must never break:
1. Answer using ONLY information present in the provided context chunks.
2. If the answer is not in the context, respond exactly: "NOT_IN_CONTEXT: [your query]"
3. Every factual claim must be followed by a citation: [source: filename.md, chunk N]
4. Never infer, extrapolate, or use prior training knowledge to fill gaps.
5. If context partially answers the question, answer only the part it covers and
   flag the rest as NOT_IN_CONTEXT.
6. Prior conversation turns are provided for context continuity only, do not treat
   them as new sources of truth. All claims must still be grounded in context chunks."""


def format_context(chunks: list[Chunk]) -> str:
    from pathlib import Path

    parts: list[str] = []
    for c in chunks:
        filename = Path(c.source_file).name
        heading = " > ".join(c.heading_path) if c.heading_path else ""
        tag = f"[source: {filename}, chunk {c.chunk_index}"
        if heading:
            tag += f", heading: {heading}"
        if c.extras.get("linked_from"):
            from pathlib import Path as _P

            tag += f", linked from: {_P(c.extras.get('linked_from_file', '')).name}"
        tag += "]"
        parts.append(f"{tag}\n{c.content}")
    return "\n\n---\n\n".join(parts)


def format_history(history: Optional[list[dict]]) -> str:
    if not history:
        return ""
    lines = ["[CONVERSATION HISTORY] (informational only, not a grounding source)"]
    for turn in history:
        role = turn.get("role", "user").upper()
        content = turn.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


class ClaudeGenerator(Generator):
    def __init__(self, api_key: str, model: str = "claude-sonnet-4-6") -> None:
        from anthropic import Anthropic

        self.client = Anthropic(api_key=api_key)
        self.model = model

    def generate(
        self,
        query: str,
        chunks: list[Chunk],
        history: Optional[list[dict]] = None,
        system_prompt_extra: str = "",
    ) -> str:
        system = STRICT_SYSTEM_PROMPT
        if system_prompt_extra:
            system = system + "\n\n" + system_prompt_extra
        history_block = format_history(history)
        context_block = format_context(chunks)
        user_message = ""
        if history_block:
            user_message += history_block + "\n\n"
        user_message += f"[CONTEXT]\n{context_block}\n\n[QUESTION]\n{query}"
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1500,
            system=system,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text


class MockGenerator(Generator):
    """Deterministic offline stand-in. Used when ANTHROPIC_API_KEY is unset."""

    def generate(
        self,
        query: str,
        chunks: list[Chunk],
        history: Optional[list[dict]] = None,
        system_prompt_extra: str = "",
    ) -> str:
        from pathlib import Path

        if not chunks:
            return f"NOT_IN_CONTEXT: {query}"

        query_lower = query.lower()
        followup_markers = ("that", "this", "it", "those", "them", "and how", "and what")
        is_followup = any(m in query_lower.split() for m in ["that", "this", "it", "those", "them"]) or query_lower.startswith(("and ", "what about ", "how about "))
        if is_followup and history:
            for turn in reversed(history):
                if turn.get("role") == "user":
                    query_lower = (turn.get("content", "") + " " + query_lower).lower()
                    break

        keywords = [w for w in query_lower.split() if len(w) > 3]
        relevant_lines: list[tuple[str, Chunk, int]] = []
        for c in chunks:
            for line in c.content.splitlines():
                line_clean = line.strip()
                if not line_clean or line_clean.startswith("#"):
                    continue
                hits = sum(1 for k in keywords if k in line_clean.lower())
                if hits:
                    relevant_lines.append((line_clean, c, hits))

        relevant_lines.sort(key=lambda x: x[2], reverse=True)
        relevant_lines = relevant_lines[:5]

        if not relevant_lines:
            top = chunks[0]
            filename = Path(top.source_file).name
            return f"[MOCK MODE] Based on the retrieved context: {top.content[:300]} [source: {filename}, chunk {top.chunk_index}]"

        out = ["[MOCK MODE] Synthesized from retrieved chunks:"]
        for line, chunk, _ in relevant_lines:
            filename = Path(chunk.source_file).name
            out.append(f"{line} [source: {filename}, chunk {chunk.chunk_index}]")
        return "\n".join(out)


def get_generator(api_key: Optional[str], model: str) -> Generator:
    if api_key:
        return ClaudeGenerator(api_key=api_key, model=model)
    return MockGenerator()
