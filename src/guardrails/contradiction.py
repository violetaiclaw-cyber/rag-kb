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
    """Returns True if the second sentence contradicts the first per NLI."""

    def detect(self, claim_a: str, claim_b: str) -> bool:
        nli = _get_nli()
        if not nli or nli is False:
            return self._heuristic(claim_a, claim_b)
        try:
            pred = nli.predict([(claim_a, claim_b)])
            arr = np.array(pred[0]) if hasattr(pred[0], "__len__") else np.array([pred[0]])
            if arr.size >= 3:
                exp = np.exp(arr - arr.max())
                probs = exp / exp.sum()
                contradict = float(probs[0])
                entail = float(probs[1])
                return contradict > 0.5 and contradict > entail
            return False
        except Exception:
            return self._heuristic(claim_a, claim_b)

    @staticmethod
    def _heuristic(a: str, b: str) -> bool:
        import re

        nums_a = set(re.findall(r"\b(\d+)\s*(?:minutes?|hours?|seconds?|days?)\b", a.lower()))
        nums_b = set(re.findall(r"\b(\d+)\s*(?:minutes?|hours?|seconds?|days?)\b", b.lower()))
        if nums_a and nums_b and nums_a != nums_b:
            return True
        return False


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


def detect_contradictions_for_chunk(
    new_chunk: Chunk,
    existing_chunks: list[Chunk],
    embedder: Embedder,
    detector: ContradictionDetector,
    similarity_threshold: float = 0.7,
) -> list[tuple[Chunk, Chunk]]:
    """Compare a new chunk against existing ones, returning conflict pairs."""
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
    for i, sim in enumerate(sims):
        if float(sim) < similarity_threshold:
            continue
        other = candidates[i]
        if detector.detect(other.content, new_chunk.content):
            out.append((other, new_chunk))
    return out
