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
    """Deterministic offline stand-in. Used when ANTHROPIC_API_KEY is unset.

    Extracts complete sentences from the most relevant chunks and pairs each
    one with a citation so the grounding layer has clean sentence-to-chunk
    pairs to score.
    """

    STOPWORDS = {
        "what", "when", "where", "which", "who", "why", "how", "the", "a", "an",
        "is", "are", "was", "were", "do", "does", "did", "have", "has", "had",
        "will", "would", "should", "could", "may", "might", "can", "this", "that",
        "these", "those", "and", "or", "but", "for", "with", "from", "about",
        "into", "onto", "than", "then", "long", "much", "many", "your", "you",
    }

    def generate(
        self,
        query: str,
        chunks: list[Chunk],
        history: Optional[list[dict]] = None,
        system_prompt_extra: str = "",
    ) -> str:
        import re
        from pathlib import Path

        if not chunks:
            return f"NOT_IN_CONTEXT: {query}"

        query_text = query
        is_followup = bool(re.match(r"^(and |what about |how about |what if )", query.lower())) or any(
            f" {w} " in f" {query.lower()} " for w in ("that", "this", "it", "those", "them")
        )
        if is_followup and history:
            for turn in reversed(history):
                if turn.get("role") == "user":
                    query_text = turn.get("content", "") + " " + query
                    break

        summarize_intent = bool(re.search(r"\b(summari[sz]e|overview|tl;dr|main points|key points)\b", query.lower()))
        if summarize_intent:
            lines = ["[MOCK MODE] Summary synthesized from chunks (key sentences):"]
            for c in chunks[:6]:
                bodies = [ln for ln in c.content.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
                if not bodies:
                    continue
                first = re.split(r"(?<=[\.\!\?])\s+", " ".join(b.strip() for b in bodies))[0]
                if len(first) > 25:
                    fname = Path(c.source_file).name
                    lines.append(f"{first} [source: {fname}, chunk {c.chunk_index}]")
            if len(lines) > 1:
                return "\n".join(lines)

        keywords = {w for w in re.findall(r"[a-zA-Z]{3,}", query_text.lower()) if w not in self.STOPWORDS}

        sentence_candidates: list[tuple[str, Chunk, int, set]] = []
        for c in chunks:
            body_lines = [ln for ln in c.content.splitlines() if not ln.lstrip().startswith("#")]
            body = " ".join(line.strip() for line in body_lines if line.strip())
            for sent in re.split(r"(?<=[\.\!\?])\s+", body):
                sent_clean = sent.strip()
                if not sent_clean or len(sent_clean) < 25:
                    continue
                sent_words = set(re.findall(r"[a-zA-Z]{3,}", sent_clean.lower()))
                matched = keywords & sent_words
                if matched:
                    sentence_candidates.append((sent_clean, c, len(matched), matched))

        sentence_candidates.sort(key=lambda x: x[2], reverse=True)

        all_matched: set[str] = set()
        for _, _, _, m in sentence_candidates:
            all_matched |= m
        if keywords and len(all_matched) < max(1, len(keywords) - 1):
            return f"NOT_IN_CONTEXT: {query}"

        seen: set[str] = set()
        deduped: list[tuple[str, Chunk]] = []
        for sent, chunk, hits, _ in sentence_candidates:
            if len(keywords) >= 2 and hits < 2 and len(deduped) > 0:
                continue
            key = sent[:60]
            if key in seen:
                continue
            seen.add(key)
            deduped.append((sent, chunk))
            if len(deduped) >= 5:
                break

        if not deduped:
            return f"NOT_IN_CONTEXT: {query}"

        lines = ["[MOCK MODE] Synthesized from retrieved chunks:"]
        for sent, chunk in deduped:
            filename = Path(chunk.source_file).name
            if not sent.endswith(('.', '!', '?')):
                sent = sent + "."
            lines.append(f"{sent} [source: {filename}, chunk {chunk.chunk_index}]")
        return "\n".join(lines)


def get_generator(api_key: Optional[str], model: str) -> Generator:
    if api_key:
        return ClaudeGenerator(api_key=api_key, model=model)
    return MockGenerator()
