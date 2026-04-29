"""Test 2: assert citation verifier catches invalid source references."""
from src.guardrails.citation_check import SemanticCitationVerifier
from src.types import Chunk


def test_invalid_citation_caught():
    chunks = [
        Chunk(id="c1", content="auth content", source_file="auth.md", chunk_index=1),
        Chunk(id="c2", content="config content", source_file="config.md", chunk_index=2),
    ]
    response = (
        "Session tokens last 60 minutes [source: auth.md, chunk 1]. "
        "Configuration is documented [source: config.md, chunk 99]."
    )
    verifier = SemanticCitationVerifier()
    report = verifier.verify(response, chunks)
    assert "[source: auth.md, chunk 1]" in report.valid
    assert any("config.md" in inv for inv in report.invalid)
    assert not report.all_valid


def test_all_valid_citations_pass():
    chunks = [Chunk(id="c1", content="auth content", source_file="auth.md", chunk_index=1)]
    response = "Session tokens last 60 minutes [source: auth.md, chunk 1]."
    verifier = SemanticCitationVerifier()
    report = verifier.verify(response, chunks)
    assert report.all_valid
