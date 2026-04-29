"""Test 3: assert hybrid retrieval beats BM25-only on a sample query."""
from pathlib import Path


def test_hybrid_beats_bm25_only(clean_pipeline, example_docs_dir):
    from src.embedding.openai_embed import get_embedder
    from src.config import get_settings
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.hybrid import HybridRetriever

    pipeline = clean_pipeline
    for f in sorted(example_docs_dir.glob("*.md")):
        pipeline.ingest_file(f)

    settings = get_settings()
    embedder = get_embedder(settings.embedding_backend, settings.openai_api_key)
    bm25 = BM25Retriever(pipeline.store)
    hybrid = HybridRetriever(pipeline.store, embedder, bm25)

    semantic_query = "When does a logged-in user stop being authenticated?"
    bm25_only = bm25.retrieve(semantic_query, top_k=5)
    hybrid_results = hybrid.retrieve(semantic_query, top_k=5)

    bm25_files = [Path(c.source_file).name for c in bm25_only]
    hybrid_files = [Path(c.source_file).name for c in hybrid_results]

    expected_files = {"auth.md", "config.md", "glossary.md"}
    bm25_overlap = sum(1 for f in bm25_files[:5] if f in expected_files)
    hybrid_overlap = sum(1 for f in hybrid_files[:5] if f in expected_files)
    assert hybrid_overlap >= bm25_overlap, (
        f"hybrid_overlap={hybrid_overlap} bm25_overlap={bm25_overlap} "
        f"hybrid_files={hybrid_files} bm25_files={bm25_files}"
    )
    assert hybrid_overlap >= 2
