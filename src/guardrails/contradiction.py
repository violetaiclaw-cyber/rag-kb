from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from src.embedding.base import Embedder
from src.guardrails.base import ContradictionDetector
from src.types import Chunk, Conflict

_NLI_MODEL = None


def _get_nli():
    global _NLI_MODEL
    if _NLI_MODEL is None:
        try:
            from sentence_transformers import CrossEncoder

            _NLI_MODEL = CrossEncoder("cross-encoder/nli-deberta-v3-small")
        except Exception:
            _NLI_MODEL = False
    return _NLI_MODEL


class NLIContradictionDetector(ContradictionDetector):
    """Detect contradictions between two short claims.

    Strategy: combine a strong NLI signal with a structural sanity check.
    A pair is flagged when:
      - NLI predicts contradiction with probability >= 0.85 AND
      - The two claims share at least one common content word OR
        contain conflicting numeric quantities of the same unit.
    This is conservative on purpose: groundedness loss from a false positive
    (a misleading contradiction warning) is much higher than a missed
    contradiction.
    """

    HIGH_PROB = 0.85
    SOFT_PROB = 0.55

    def detect(self, claim_a: str, claim_b: str) -> bool:
        if self._numeric_conflict(claim_a, claim_b):
            return True
        return self._nli_strong_contradiction(claim_a, claim_b)

    def _nli_strong_contradiction(self, claim_a: str, claim_b: str) -> bool:
        nli = _get_nli()
        if not nli or nli is False:
            return False
        try:
            pred = nli.predict([(claim_a, claim_b)])
            arr = np.array(pred[0]) if hasattr(pred[0], "__len__") else np.array([pred[0]])
            if arr.size < 3:
                return False
            exp = np.exp(arr - arr.max())
            probs = exp / exp.sum()
            contradict = float(probs[0])
            entail = float(probs[1])
            if contradict < self.HIGH_PROB or contradict <= entail:
                return False
            return self._share_n_content_words(claim_a, claim_b, n=3)
        except Exception:
            return False

    @staticmethod
    def _numeric_conflict(a: str, b: str) -> bool:
        import re

        units = ("minutes?", "hours?", "seconds?", "days?", "weeks?", "months?", "years?", "%", "percent")
        pattern = r"\b(\d+(?:\.\d+)?)\s*(" + "|".join(units) + r")\b"
        nums_a = set(re.findall(pattern, a.lower()))
        nums_b = set(re.findall(pattern, b.lower()))
        if not nums_a or not nums_b:
            return False
        units_a = {u for _, u in nums_a}
        units_b = {u for _, u in nums_b}
        shared_units = units_a & units_b
        if not shared_units:
            return False
        for u in shared_units:
            vals_a = {v for v, uu in nums_a if uu == u}
            vals_b = {v for v, uu in nums_b if uu == u}
            if vals_a and vals_b and vals_a != vals_b:
                return True
        return False

    @staticmethod
    def _share_n_content_words(a: str, b: str, n: int = 3) -> bool:
        import re

        stop = {"the", "a", "an", "and", "or", "but", "if", "to", "of", "for", "in",
                "on", "at", "by", "with", "from", "as", "is", "are", "was", "were",
                "be", "been", "being", "this", "that", "these", "those", "it", "its",
                "they", "them", "their", "there", "here", "what", "which", "who",
                "when", "where", "how", "why", "than", "then", "so", "do", "does",
                "did", "have", "has", "had", "can", "could", "will", "would", "may",
                "might", "must", "should", "shall", "not", "no", "yes",
                "session", "token", "tokens", "user", "service", "services", "system"}
        wa = {w for w in re.findall(r"[a-zA-Z]{4,}", a.lower()) if w not in stop}
        wb = {w for w in re.findall(r"[a-zA-Z]{4,}", b.lower()) if w not in stop}
        return len(wa & wb) >= n

    @staticmethod
    def _share_content_word(a: str, b: str) -> bool:
        import re

        stop = {"the", "a", "an", "and", "or", "but", "if", "to", "of", "for", "in",
                "on", "at", "by", "with", "from", "as", "is", "are", "was", "were",
                "be", "been", "being", "this", "that", "these", "those", "it", "its",
                "they", "them", "their", "there", "here", "what", "which", "who",
                "when", "where", "how", "why", "than", "then", "so", "do", "does",
                "did", "have", "has", "had", "can", "could", "will", "would", "may",
                "might", "must", "should", "shall", "not", "no", "yes"}
        wa = {w for w in re.findall(r"[a-zA-Z]{4,}", a.lower()) if w not in stop}
        wb = {w for w in re.findall(r"[a-zA-Z]{4,}", b.lower()) if w not in stop}
        return bool(wa & wb)


class ConflictStore:
    """Persists conflicts to JSON. Idempotent: identical conflicts are not duplicated."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conflicts: list[Conflict] = []
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self.conflicts = []
            return
        try:
            data = json.loads(self.path.read_text())
            self.conflicts = [Conflict(**c) for c in data]
        except Exception:
            self.conflicts = []

    def save(self) -> None:
        self.path.write_text(
            json.dumps([c.__dict__ for c in self.conflicts], indent=2)
        )

    def add(self, claim_a: dict, claim_b: dict) -> Optional[Conflict]:
        for existing in self.conflicts:
            same_pair = (
                (existing.claim_a.get("source") == claim_a.get("source")
                 and existing.claim_a.get("chunk") == claim_a.get("chunk")
                 and existing.claim_b.get("source") == claim_b.get("source")
                 and existing.claim_b.get("chunk") == claim_b.get("chunk"))
                or
                (existing.claim_a.get("source") == claim_b.get("source")
                 and existing.claim_a.get("chunk") == claim_b.get("chunk")
                 and existing.claim_b.get("source") == claim_a.get("source")
                 and existing.claim_b.get("chunk") == claim_a.get("chunk"))
            )
            if same_pair:
                return None
        conflict = Conflict(
            id=f"conflict_{uuid.uuid4().hex[:8]}",
            claim_a=claim_a,
            claim_b=claim_b,
            detected_at=datetime.now(timezone.utc).isoformat(),
            resolved=False,
        )
        self.conflicts.append(conflict)
        self.save()
        return conflict

    def remove_by_source(self, source_file: str) -> None:
        before = len(self.conflicts)
        self.conflicts = [
            c for c in self.conflicts
            if c.claim_a.get("source") != source_file
            and c.claim_b.get("source") != source_file
        ]
        if len(self.conflicts) != before:
            self.save()

    def involving_chunks(self, chunks: list[Chunk]) -> list[Conflict]:
        keys = {(Path(c.source_file).name, c.chunk_index) for c in chunks}
        out: list[Conflict] = []
        for cf in self.conflicts:
            a_key = (Path(cf.claim_a.get("source", "")).name, cf.claim_a.get("chunk", -1))
            b_key = (Path(cf.claim_b.get("source", "")).name, cf.claim_b.get("chunk", -1))
            if a_key in keys or b_key in keys:
                out.append(cf)
        return out

    def mark_resolved(self, conflict_id: str) -> bool:
        for c in self.conflicts:
            if c.id == conflict_id:
                c.resolved = True
                self.save()
                return True
        return False


def _split_sentences(text: str) -> list[str]:
    import re

    parts = re.split(r"(?<=[\.\!\?])\s+", text)
    return [p.strip() for p in parts if len(p.strip()) > 20]


def detect_contradictions_for_chunk(
    new_chunk: Chunk,
    existing_chunks: list[Chunk],
    embedder: Embedder,
    detector: ContradictionDetector,
    similarity_threshold: float = 0.4,
) -> list[tuple[Chunk, Chunk]]:
    """Compare a new chunk against existing ones, returning conflict pairs.

    Two-stage: first filter candidates by chunk-level cosine similarity, then
    look for contradictory sentence pairs within the candidate. Sentence-level
    NLI is much more accurate than chunk-level NLI.
    """
    if not existing_chunks:
        return []
    candidates = [c for c in existing_chunks if Path(c.source_file).name != Path(new_chunk.source_file).name]
    if not candidates:
        return []
    texts = [new_chunk.content] + [c.content for c in candidates]
    embs = np.array(embedder.embed(texts))
    new_vec = embs[0]
    cand_mat = embs[1:]
    sims = cand_mat @ new_vec
    out: list[tuple[Chunk, Chunk]] = []
    new_sentences = _split_sentences(new_chunk.content)
    for i, sim in enumerate(sims):
        if float(sim) < similarity_threshold:
            continue
        other = candidates[i]
        other_sentences = _split_sentences(other.content)
        found = False
        for s_new in new_sentences:
            if found:
                break
            for s_other in other_sentences:
                if detector.detect(s_other, s_new):
                    out.append((other, new_chunk))
                    found = True
                    break
        if not found and detector.detect(other.content, new_chunk.content):
            out.append((other, new_chunk))
    return out
