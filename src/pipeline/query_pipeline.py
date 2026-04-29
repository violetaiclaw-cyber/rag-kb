from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.config import Settings, get_settings
from src.embedding.openai_embed import get_embedder
from src.generation.claude_gen import get_generator
from src.generation.grounded_gen import GroundedGenerator
from src.guardrails.citation_check import SemanticCitationVerifier
from src.guardrails.contradiction import ConflictStore
from src.guardrails.fallback import NearestTopicFallback
from src.guardrails.nli_scorer import NLIGroundednessScorer
from src.ingestion.link_graph import LinkGraph
from src.memory.session import SessionMemory
from src.reranking.cross_encoder import CrossEncoderReranker, NoopReranker
from src.reranking.score_filter import threshold_filter
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.graph_expander import GraphExpander
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_store import ChromaVectorStore
from src.types import Chunk, QueryResult


class QueryPipeline:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        session: Optional[SessionMemory] = None,
        bm25: Optional[BM25Retriever] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = get_embedder(self.settings.embedding_backend, self.settings.openai_api_key)
        self.store = ChromaVectorStore(self.settings.chroma_persist_dir)
        self.bm25 = bm25 or BM25Retriever(self.store)
        self.hybrid = HybridRetriever(self.store, self.embedder, self.bm25)
        self.link_graph = LinkGraph(self.settings.link_graph_file)
        self.expander = GraphExpander(self.link_graph, self.store)
        self.reranker = CrossEncoderReranker() if self.settings.rerank_enabled else NoopReranker()
        self.scorer = NLIGroundednessScorer(threshold=self.settings.groundedness_threshold)
        self.cite_verifier = SemanticCitationVerifier()
        self.fallback = NearestTopicFallback(self.store, self.embedder)
        self.conflict_store = ConflictStore(self.settings.conflicts_file)
        base_gen = get_generator(self.settings.anthropic_api_key, self.settings.llm_model)
        self.generator = GroundedGenerator(base_gen)
        self.session = session or SessionMemory(
            max_turns=self.settings.conversation_turns,
            idle_timeout=self.settings.session_idle_timeout,
        )
        self.mock_mode = self.settings.anthropic_api_key in (None, "")

    def query(
        self,
        query: str,
        filters: Optional[dict] = None,
        skip_guardrails: bool = False,
        full_file: Optional[Path] = None,
    ) -> QueryResult:
        result = QueryResult(query=query, answer="", mock_mode=self.mock_mode)

        if full_file is not None:
            return self._query_full_file(query, Path(full_file), skip_guardrails)

        if self.store.count() == 0:
            result.answer = f"NOT_IN_CONTEXT: {query}"
            result.not_in_context = True
            result.warnings.append(f"!  NOT_IN_CONTEXT: \"{query}\", no source covers this")
            return result

        retrieved = self.hybrid.retrieve(query, top_k=self.settings.top_k * 4)

        if not retrieved:
            return self._not_in_context(query, result)

        reranked = self.reranker.rerank(query, retrieved, top_k=self.settings.top_k)
        filtered = threshold_filter(reranked, min_score=0.0)
        expanded = self.expander.expand(filtered)
        result.chunks = expanded

        conflicts = self.conflict_store.involving_chunks(expanded)
        result.conflicts = conflicts
        for cf in conflicts:
            warning = (
                f"!  CONFLICT DETECTED: {cf.claim_a['source']} (chunk {cf.claim_a['chunk']}) "
                f"and {cf.claim_b['source']} (chunk {cf.claim_b['chunk']}) "
                f"make contradictory claims. Showing both, verify which is authoritative."
            )
            result.warnings.append(warning)

        history = self.session.history()
        answer = self.generator.generate(query, expanded, history=history)
        result.answer = answer

        if answer.strip().startswith("NOT_IN_CONTEXT"):
            return self._not_in_context(query, result)

        if not skip_guardrails:
            self._run_guardrails(result)

        self.session.add_turn("user", query)
        self.session.add_turn("assistant", answer, [c.id for c in expanded])
        return result

    def _query_full_file(
        self, query: str, file_path: Path, skip_guardrails: bool
    ) -> QueryResult:
        result = QueryResult(query=query, answer="", mock_mode=self.mock_mode)
        from pathlib import Path as _P

        all_chunks = self.store.all_chunks()
        target_name = _P(file_path).name
        file_chunks = [c for c in all_chunks if _P(c.source_file).name == target_name]
        if not file_chunks:
            try:
                from src.ingestion.markdown_loader import MarkdownLoader
                from src.ingestion.chunker import get_chunker

                loader = MarkdownLoader()
                chunker = get_chunker(self.settings.chunk_strategy, embedder=self.embedder)
                doc = loader.load(file_path)
                file_chunks = chunker.chunk(doc)
            except Exception:
                file_chunks = []

        if not file_chunks:
            result.answer = f"NOT_IN_CONTEXT: {query}"
            result.not_in_context = True
            result.warnings.append(
                f"!  NOT_IN_CONTEXT: \"{query}\", file {target_name} not found in index"
            )
            return result

        file_chunks.sort(key=lambda c: c.chunk_index)
        result.chunks = file_chunks

        history = self.session.history()
        extra = (
            f"\nThis is a FULL FILE QUERY. The context below is the entire file '{target_name}'. "
            "Cite only chunks from this file."
        )
        answer = self.generator.generate(query, file_chunks, history=history, system_prompt_extra=extra)
        result.answer = answer

        if not skip_guardrails:
            self._run_guardrails(result)

        self.session.add_turn("user", query)
        self.session.add_turn("assistant", answer, [c.id for c in file_chunks])
        return result

    def _not_in_context(self, query: str, result: QueryResult) -> QueryResult:
        nearest = self.fallback.suggest(query)
        if nearest:
            result.nearest_topic = nearest
            heading = " > ".join(nearest.heading_path) if nearest.heading_path else "(no heading)"
            from pathlib import Path as _P

            result.warnings.append(
                f"!  NOT_IN_CONTEXT: \"{query}\", no source covers this"
            )
            result.warnings.append(
                f"!  NEAREST TOPIC: \"{heading}\" found in {_P(nearest.source_file).name}"
            )
            result.answer = (
                f"NOT_IN_CONTEXT: {query}\n\n"
                f"This exact question isn't covered in your knowledge base.\n"
                f"Closest topic found: \"{heading}\" in {_P(nearest.source_file).name}\n"
                f"Want me to show that section instead? (yes / no / show sources)"
            )
        else:
            result.answer = f"NOT_IN_CONTEXT: {query}"
            result.warnings.append(
                f"!  NOT_IN_CONTEXT: \"{query}\", no source covers this"
            )
        result.not_in_context = True
        return result

    def _run_guardrails(self, result: QueryResult) -> None:
        report = self.scorer.score(result.answer, result.chunks)
        result.groundedness = report
        if not report.passes:
            ungr = ", ".join(str(i + 1) for i in report.ungrounded_indices)
            result.warnings.insert(
                0,
                f"!  GROUNDEDNESS: {report.score:.2f}, response contains unsupported claims (sentences {ungr})",
            )
        cite_report = self.cite_verifier.verify(result.answer, result.chunks)
        result.citations = cite_report
        for invalid in cite_report.invalid:
            result.warnings.append(f"!  UNVERIFIED CITATION: {invalid}, chunk not in retrieved set")

    def reset_session(self) -> None:
        self.session.reset()
