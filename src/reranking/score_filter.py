from src.types import Chunk


def threshold_filter(chunks: list[Chunk], min_score: float = 0.3) -> list[Chunk]:
    """Drop chunks whose score is below `min_score`. Always keeps at least one."""
    if not chunks:
        return []
    kept = [c for c in chunks if c.score >= min_score]
    if not kept:
        return chunks[:1]
    return kept
