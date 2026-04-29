from __future__ import annotations

import re
from typing import Optional

from src.guardrails.base import GroundednessScorer
from src.types import Chunk, GroundednessReport

SENTENCE_RE = re.compile(r"(?<=[\.\!\?])\s+")
CITATION_RE = re.compile(r"\[source:[^\]]+\]")

_NLI_MODEL = None
_EMBED_MODEL = None


def _get_nli():
    global _NLI_MODEL
    if _NLI_MODEL is None:
        try:
            from sentence_transformers import CrossEncoder

            _NLI_MODEL = CrossEncoder("cross-encoder/nli-deberta-v3-small")
        except Exception:
            _NLI_MODEL = False
    return _NLI_MODEL


def _get_embed():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from src.embedding.local_embed import LocalEmbedder

        _EMBED_MODEL = LocalEmbedder()
    return _EMBED_MODEL


def _split_sentences(text: str) -> list[str]:
    cleaned = CITATION_RE.sub("", text)
    cleaned = re.sub(r"\[MOCK MODE\][^\n]*", "", cleaned)
    cleaned = re.sub(r"^\s*-\s*", "", cleaned, flags=re.MULTILINE)
    parts = SENTENCE_RE.split(cleaned)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if not p.endswith(('.', '!', '?')):
            p = p + "."
        out.append(p)
    return out


def _best_chunk_for_sentence(sentence: str, chunks: list[Chunk], embedder) -> tuple[Chunk, float]:
    """Find chunk most semantically similar to the sentence."""
    import numpy as np

    if not chunks:
        return None, 0.0  # type: ignore
    texts = [c.content for c in chunks]
    embs = embedder.embed([sentence] + texts)
    sentence_vec = np.array(embs[0])
    chunk_mat = np.array(embs[1:])
    sims = chunk_mat @ sentence_vec
    best_idx = int(np.argmax(sims))
    return chunks[best_idx], float(sims[best_idx])


def _best_sentence_in_chunk(sentence: str, chunk: Chunk, embedder) -> str:
    """Pick the single sentence inside `chunk` most similar to `sentence`.

    Long premises drown out the per-sentence NLI signal, so we extract a
    short premise that's most likely to entail the response sentence.
    """
    import numpy as np

    candidates = [s.strip() for s in SENTENCE_RE.split(chunk.content) if len(s.strip()) > 15]
    if not candidates:
        return chunk.content
    embs = embedder.embed([sentence] + candidates)
    sv = np.array(embs[0])
    cm = np.array(embs[1:])
    sims = cm @ sv
    return candidates[int(np.argmax(sims))]


class NLIGroundednessScorer(GroundednessScorer):
    """Per-sentence groundedness using a local cross-encoder NLI model.

    For each sentence in the response, find the most similar chunk and ask the
    NLI model whether the chunk entails the sentence. Falls back to embedding
    similarity if the NLI model is unavailable.
    """

    def __init__(self, threshold: float = 0.75) -> None:
        self.threshold = threshold

    def score(self, response: str, chunks: list[Chunk]) -> GroundednessReport:
        sentences = _split_sentences(response)
        if not sentences:
            return GroundednessReport(score=1.0, threshold=self.threshold, sentence_scores=[], ungrounded_indices=[])

        if response.strip().startswith("NOT_IN_CONTEXT"):
            return GroundednessReport(score=1.0, threshold=self.threshold, sentence_scores=[(response, 1.0, "n/a")], ungrounded_indices=[])

        if not chunks:
            return GroundednessReport(
                score=0.0,
                threshold=self.threshold,
                sentence_scores=[(s, 0.0, "no_context") for s in sentences],
                ungrounded_indices=list(range(len(sentences))),
            )

        embedder = _get_embed()
        nli = _get_nli()

        scores: list[tuple[str, float, str]] = []
        ungrounded: list[int] = []

        for i, sent in enumerate(sentences):
            best, sim = _best_chunk_for_sentence(sent, chunks, embedder)
            premise = _best_sentence_in_chunk(sent, best, embedder)
            if nli and nli is not False:
                try:
                    pred = nli.predict([(premise, sent)])
                    import numpy as np

                    arr = np.array(pred[0]) if hasattr(pred[0], "__len__") else np.array([pred[0]])
                    if arr.size >= 3:
                        # Order from cross-encoder/nli-deberta-v3-small: [contradiction, entailment, neutral]
                        exp = np.exp(arr - arr.max())
                        probs = exp / exp.sum()
                        entail = float(probs[1])
                        contradict = float(probs[0])
                        sentence_score = entail
                        label = "entailment" if entail > 0.5 else ("contradiction" if contradict > entail else "neutral")
                    else:
                        sentence_score = float(arr[0])
                        label = "entailment" if sentence_score > 0 else "neutral"
                except Exception:
                    sentence_score = max(0.0, sim)
                    label = "similarity_fallback"
            else:
                sentence_score = max(0.0, sim)
                label = "similarity_fallback"

            scores.append((sent, sentence_score, label))
            if sentence_score < self.threshold:
                ungrounded.append(i)

        agg = sum(s for _, s, _ in scores) / max(1, len(scores))
        return GroundednessReport(
            score=agg, threshold=self.threshold, sentence_scores=scores, ungrounded_indices=ungrounded
        )
