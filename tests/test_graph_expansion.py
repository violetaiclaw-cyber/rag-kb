"""Test 4: assert wikilink-linked chunks are pulled into context."""
from pathlib import Path


def test_graph_expansion_pulls_linked_files(clean_pipeline, example_docs_dir):
    from src.config import get_settings
    from src.embedding.openai_embed import get_embedder
    from src.ingestion.link_graph import LinkGraph
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.graph_expander import GraphExpander
    from src.retrieval.hybrid import HybridRetriever

    pipeline = clean_pipeline
    for f in sorted(example_docs_dir.glob("*.md")):
        pipeline.ingest_file(f)

    settings = get_settings()
    embedder = get_embedder(settings.embedding_backend, settings.openai_api_key)
    bm25 = BM25Retriever(pipeline.store)
    hybrid = HybridRetriever(pipeline.store, embedder, bm25)
    graph = LinkGraph(settings.link_graph_file)
    expander = GraphExpander(graph, pipeline.store)

    query = "Authentication overview"
    base = hybrid.retrieve(query, top_k=3)
    expanded = expander.expand(base)

    base_files = {Path(c.source_file).name for c in base}
    expanded_files = {Path(c.source_file).name for c in expanded}

    new_files = expanded_files - base_files
    assert len(expanded) > len(base)
    assert new_files, "graph expansion should pull at least one new file"
    assert any(c.extras.get("linked_from") for c in expanded)
