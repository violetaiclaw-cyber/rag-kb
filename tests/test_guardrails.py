"""Test 1: feed fabricated claim, assert groundedness warning fires."""
from src.guardrails.nli_scorer import NLIGroundednessScorer
from src.types import Chunk


def test_groundedness_flags_fabricated_claim():
    chunk = Chunk(
        id="c1",
        content="Session tokens are valid for 60 minutes from issuance. Refresh tokens rotate on every use.",
        source_file="auth.md",
        chunk_index=1,
    )
    fabricated = "Session tokens last 24 hours and never expire. The system uses quantum encryption."
    scorer = NLIGroundednessScorer(threshold=0.75)
    report = scorer.score(fabricated, [chunk])
    assert report.score < 0.5
    assert not report.passes
    assert len(report.ungrounded_indices) >= 1


def test_groundedness_passes_verbatim():
    chunk = Chunk(
        id="c1",
        content="Session tokens are valid for 60 minutes. Refresh tokens rotate on every use.",
        source_file="auth.md",
        chunk_index=1,
    )
    grounded = "Session tokens are valid for 60 minutes. Refresh tokens rotate on every use."
    scorer = NLIGroundednessScorer(threshold=0.75)
    report = scorer.score(grounded, [chunk])
    assert report.score > 0.7
