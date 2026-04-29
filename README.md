# Modular RAG knowledge base

A modular, production-grade Python RAG system that ingests Markdown files, supports multi-turn querying and editing, and treats the source documents as the single source of truth: every factual claim in every answer must be entailed by a retrieved chunk, otherwise the response is flagged.

## Architecture diagram

```
                       MD files in example_docs/
                                 |
                      [ingest] markdown_loader
                                 |
                      [chunk]   structural | fixed | semantic
                                 |
                      [extract links] LinkGraph (wikilinks + MD links)
                                 |
                      [embed]   sentence-transformers (local) or OpenAI
                                 |
                +----------------+----------------+
                v                                 v
        ChromaDB vector store          conflicts.json (contradiction store)
                |
                |
   query --> [hybrid retrieval]: vector top-20 + BM25 top-20 -> RRF top-10
                |
                v
        [rerank]: cross-encoder/ms-marco-MiniLM-L-6-v2  -> top-K
                |
                v
        [graph expand]: pull wikilink neighbors with score * 0.7
                |
                v
        [generate]: Claude Sonnet 4.6 (or MockGenerator if no key)
                       with strict system prompt
                |
                v
        [guardrails]:
            Layer 1 strict system prompt
            Layer 2 NLI groundedness scorer (cross-encoder/nli-deberta-v3-small)
            Layer 3 citation verifier (every [source: f.md, chunk N] checked)
            Layer 4 user-facing warnings
                |
                v
            answer + warnings + sources
```

## Module map

```
src/
  config.py                     Pydantic Settings, all values from .env.
  types.py                      Chunk, GroundednessReport, CitationReport, Conflict, QueryResult.
  ingestion/
    base.py                     Abstract Loader and Chunker.
    markdown_loader.py          Frontmatter-aware MD parser, strips leading HTML comments.
    chunker.py                  StructuralChunker (default), FixedSizeChunker, SemanticChunker.
    link_graph.py               Parses [[wikilinks]] and [text](file.md), persistent adjacency map.
    watcher.py                  watchdog-backed directory watcher with debounce.
  embedding/
    base.py                     Abstract Embedder.
    local_embed.py              sentence-transformers all-MiniLM-L6-v2 (no API needed).
    openai_embed.py             OpenAI text-embedding-3-small (requires OPENAI_API_KEY).
  retrieval/
    base.py                     Abstract Retriever and VectorStore.
    vector_store.py             Persistent ChromaDB wrapper.
    bm25_retriever.py           rank-bm25 keyword retriever.
    hybrid.py                   Reciprocal Rank Fusion of vector + BM25 (k=60).
    graph_expander.py           Pulls wikilink-linked chunks into the context window.
  reranking/
    base.py                     Abstract Reranker.
    cross_encoder.py            cross-encoder/ms-marco-MiniLM reranker, NoopReranker.
    score_filter.py             Threshold-based filter.
  generation/
    base.py                     Abstract Generator.
    claude_gen.py               ClaudeGenerator (Anthropic SDK), MockGenerator (offline).
    grounded_gen.py             Wraps any Generator with the strict system prompt.
  guardrails/
    base.py                     Abstract GroundednessScorer, CitationVerifier, ContradictionDetector.
    nli_scorer.py               Per-sentence groundedness with cross-encoder NLI.
    citation_check.py           Verifies every [source: f.md, chunk N] is in the retrieved set.
    contradiction.py            Numeric + NLI contradiction detector, ConflictStore.
    fallback.py                 Nearest-topic fallback for NOT_IN_CONTEXT.
  memory/
    session.py                  In-process conversation buffer (last N turns).
    history_store.py            SQLite store for full query history.
  editing/
    base.py                     Abstract Editor.
    md_editor.py                Surgical section edits, find-and-replace.
    diff_preview.py             Unified diff renderer.
    sync.py                     Append edits to data/edits.log.
  pipeline/
    ingest_pipeline.py          load -> chunk -> embed -> store + contradiction check.
    query_pipeline.py           memory -> retrieve -> graph_expand -> rerank -> generate -> guardrail.
    edit_pipeline.py            preview -> write -> reindex.
  cli/main.py                   Typer CLI: ingest, query, edit, audit, status, sources, watch, reindex, export, serve.
  ui/web.py                     Streamlit web UI: chat, sources, conflicts, files, audit, history.
kb/                             Thin package so `python -m kb` works.
tests/                          10 test files matching the spec.
example_docs/                   5 demo markdown files including an intentional contradiction.
```

## Quickstart

```bash
git clone <REPO_URL> rag-kb && cd rag-kb
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m kb ingest example_docs/
python -m kb query "How long do session tokens last?"
streamlit run src/ui/web.py
```

The first ingest takes a minute because sentence-transformers downloads the embedding and NLI models (about 100 MB combined). Subsequent runs use the local cache.

## Configuration

All values live in `.env` (copy from `.env.example`). Defaults are tuned to run with no API keys.

| Key | Default | Effect |
|---|---|---|
| `ANTHROPIC_API_KEY` | unset | If unset, the pipeline runs end-to-end with `MockGenerator`. Mock answers are deterministic and cite real chunks but begin with `[MOCK MODE]`. |
| `OPENAI_API_KEY` | unset | Only consulted when `EMBEDDING_BACKEND=openai`. |
| `EMBEDDING_BACKEND` | `local` | `local` uses `all-MiniLM-L6-v2`. `openai` uses `text-embedding-3-small` (1536 dim, requires key). |
| `LLM_MODEL` | `claude-sonnet-4-6` | Anthropic model name. |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | Persistent ChromaDB directory. |
| `CHUNK_STRATEGY` | `structural` | `fixed` (512 tokens, 64 overlap), `structural` (split on H1/H2/H3), or `semantic` (sentence cohesion). |
| `TOP_K` | `5` | Chunks shown to the LLM after rerank. |
| `GROUNDEDNESS_THRESHOLD` | `0.75` | Minimum sentence-level entailment before `GROUNDEDNESS` warnings fire. |
| `RERANK_ENABLED` | `true` | Disable to skip the cross-encoder pass. |
| `QUERY_EXPAND` | `false` | Reserved for LLM-driven query expansion (off by default to avoid spend). |
| `CONVERSATION_TURNS` | `5` | Last N turns shown to the LLM as conversation history. |
| `SESSION_IDLE_TIMEOUT` | `1800` | Seconds before a session resets. |
| `WATCH_DIR` | unset | When set, `kb watch` is auto-started by some integrations. |

### Why these defaults

The defaults trade quality for zero-cost-out-of-the-box runs. `local` embeddings are 384 dim and roughly 80 ms per chunk on CPU. NLI scoring adds another 30 to 50 ms per response sentence. With no API keys configured the system still demonstrates every guardrail because `MockGenerator` is wired through the same pipeline as Claude. Switch to Anthropic by editing `.env` and restarting; nothing else changes.

## Anti-hallucination architecture

Four independent layers, all four must clear before a response is shown without warnings.

```
                response candidate
                       |
   +-------------------+-------------------+
   |                                       |
Layer 1: strict system prompt        Layer 3: citation verifier
(injected in every Claude call,       (every "[source: file.md, chunk N]"
forces NOT_IN_CONTEXT on misses)       must be in the retrieved set)
   |                                       |
   |                                       |
Layer 2: NLI groundedness scorer     Layer 4: user-facing warnings
(per sentence: best premise ->        (warnings printed BEFORE the answer)
 cross-encoder NLI, aggregate)
   |
   v
final score, ungrounded sentence indices, citation valid/invalid lists
```

Layer 2 is the most expensive layer. We tighten it by extracting the single best matching sentence inside the best matching chunk, since long premises drown the entailment signal in the cross-encoder. This is the difference between groundedness 0.33 (premise=full chunk) and 0.96 (premise=best sentence) for the same response.

Layer 1 wording is fixed, see `src/generation/claude_gen.py:STRICT_SYSTEM_PROMPT`. Modifying it is treated as a regression because it is what forces Claude to emit `NOT_IN_CONTEXT` when sources do not cover the question.

## Multi-turn memory

Each session keeps the last N turns (default 5) as `{role, content, retrieved_chunk_ids}` records in `SessionMemory`. Prior turns are inlined into the prompt under a `[CONVERSATION HISTORY]` block, above `[CONTEXT]`. Rule 6 of the strict system prompt makes Claude treat history as informational only, never as a grounding source.

When a follow-up like "and how do I extend that?" arrives, the pipeline does not rewrite the query; instead it retrieves against the new query AND injects history into the prompt. Claude resolves the referent. The mock generator approximates this by concatenating the prior user query into its keyword set when it spots a follow-up marker.

Sessions reset on `kb query --new-session`, on closing the Streamlit tab (a fresh `session_id` is generated when the tab reopens), or after `SESSION_IDLE_TIMEOUT` seconds of inactivity. Full transcripts are persisted to SQLite via `HistoryStore`.

## Contradiction detection

Detection runs at ingest time. Every new or edited chunk is compared to existing chunks using a two-stage filter, then conflicting pairs are recorded to `data/conflicts.json`.

Stage 1: chunk-level cosine similarity between the new content and every existing chunk from a different source file. We use a low threshold (0.4) here because chunk-level similarity is noisy when one chunk discusses sessions and the other discusses session timeouts. Stage 1 is a coarse filter, not a precision filter.

Stage 2: sentence-level NLI. Each candidate pair runs sentence-by-sentence through `cross-encoder/nli-deberta-v3-small`. A pair is flagged when either:
- a numeric quantity with a shared unit conflicts (60 minutes vs 90 minutes), or
- the cross-encoder predicts contradiction with probability >= 0.85 AND the two sentences share at least three non-stopword content words.

The numeric-conflict path is what catches the auth.md / config.md fixture. Pure NLI on documentation paragraphs is too noisy without that constraint.

### Worked example: auth.md vs config.md

`example_docs/auth.md` says:

> Session tokens are valid for 60 minutes from the moment they are issued.

`example_docs/config.md` says:

> Session tokens last 90 minutes. The runtime config flag session.timeout_minutes controls this and defaults to 90.

Ingesting both files writes one entry to `data/conflicts.json`:

```json
{
  "id": "conflict_a7b8cb67",
  "claim_a": {"text": "...", "source": "config.md", "chunk": 1},
  "claim_b": {"text": "...", "source": "auth.md", "chunk": 1},
  "detected_at": "2026-04-29T13:51:34Z",
  "resolved": false
}
```

When a query retrieves chunks from either side of the conflict, the pipeline prepends a warning before the answer:

```
!  CONFLICT DETECTED: config.md (chunk 1) and auth.md (chunk 1) make
   contradictory claims. Showing both, verify which is authoritative.
```

`kb audit` lists every unresolved conflict; the Conflicts panel in the Streamlit UI lets you mark a conflict resolved.

## Wikilink graph expansion

At ingest time the pipeline parses two link formats:

- `[[other.md]]` and `[[other.md#heading]]` (Obsidian-style)
- `[text](other.md)` and `[text](other.md#heading)` (standard MD)

Each chunk records its outbound link targets. The `LinkGraph` builds a `chunk_id -> [linked_chunk_ids]` adjacency map and persists it to `data/link_graph.json` next to ChromaDB.

```
auth.md (chunk 0)            config.md (chunk 0)
  "see [[config.md]]"   ----> "Configuration reference"
            |
            |
            v
       graph_expander.expand(retrieved)
       picks neighbors not already in the top-K
       neighbor_score = parent_score * 0.7
```

### Worked example

Query: "Authentication overview"

1. Hybrid retrieval picks `auth.md` chunk 0 (the H1 intro), which contains `[[config.md]]`.
2. `GraphExpander` looks up `auth.md::0::*` in the link graph, finds neighbors in `config.md`.
3. `config.md` chunks are appended to the context with `extras.linked_from` set so the prompt formatter can render `[source: config.md, chunk 0, linked from: auth.md]`.

This is what makes a question scoped to one file pull in the policy context from a sibling file. You can confirm with `python -m kb sources "Authentication overview"`.

## CLI reference

`python -m kb --help` shows the full menu. Real outputs from this build:

### `kb ingest <path>`

```
$ python -m kb ingest example_docs/
                         Ingest results
+------------------------------+--------+-----------+----------+
| File                         | Chunks | Conflicts | Duration |
+------------------------------+--------+-----------+----------+
| example_docs/architecture.md |      9 |         0 | 5.72s    |
| example_docs/glossary.md     |      5 |         0 | 0.08s    |
| example_docs/config.md       |      4 |         0 | 2.00s    |
| example_docs/deploy.md       |      4 |         0 | 0.92s    |
| example_docs/auth.md         |      4 |         1 | 1.18s    |
+------------------------------+--------+-----------+----------+
Ingested 5 file(s), 1 new conflict(s) detected.
```

### `kb query "<question>"`

```
$ python -m kb query "How long do session tokens last?"
[MOCK MODE] ANTHROPIC_API_KEY not set. Pipeline runs end-to-end with
deterministic mock generator.

!  GROUNDEDNESS: 0.50, response contains unsupported claims (sentences 1)
!  CONFLICT DETECTED: config.md (chunk 1) and auth.md (chunk 1) make
   contradictory claims. Showing both, verify which is authoritative.

+-------------------------- Answer ----------------------------+
| [MOCK MODE] Synthesized from retrieved chunks:               |
| Session tokens last 90 minutes. [source: config.md, chunk 1] |
| Session tokens are valid for 60 minutes from the moment ...  |
+--------------------------------------------------------------+
```

### `kb query "<...>" --file <path>` (full-file mode)

Bypasses chunking and sends the whole file as the context. Citations are constrained to the named file.

### `kb query "<...>" --new-session`

Resets the conversation buffer.

### `kb query "<...>" --raw`

Skips Layer 2 and Layer 3. Use when you trust the answer and want raw output.

### `kb edit <file> --section "<heading>" --content "<text>"`

Shows a unified diff, asks for confirmation, then applies the change and reindexes only that file. Use `--yes` to skip the prompt.

### `kb edit <file> --find "<text>" --replace "<text>"`

Surgical find-and-replace, same diff/confirm/reindex flow.

### `kb audit`

Lists every unresolved contradiction with both claims side-by-side.

### `kb status`

Prints the current model, embedding backend, chunk strategy, indexed chunk and file counts, and any unresolved conflicts.

### `kb sources "<question>"`

Runs retrieval and graph expansion only. No generation. Useful for debugging retrieval quality.

### `kb watch <dir>`

Starts a watchdog observer; reindexes on save, removes chunks on delete, handles renames.

### `kb reindex`

Drops the entire index and re-ingests every known file.

### `kb export --format markdown|json [--since YYYY-MM-DD] [--output path]`

Writes the SQLite history to a portable file.

### `kb serve`

Launches `streamlit run src/ui/web.py` on `localhost:8501`.

## Web UI tour

`streamlit run src/ui/web.py`. Six tabs across the top:

- **Chat**: Standard chat layout. Each assistant turn shows the warnings inline above the answer. The expandable "Sources" block lists the retrieved chunks with their relevance scores and a snippet of content.
- **Sources**: Mirror of the last retrieval, useful when you want to inspect the raw chunks without scrolling through the chat.
- **Conflicts**: Lists every entry from `data/conflicts.json` with both claims displayed and a "Mark resolved" button per conflict.
- **Files**: Shows every indexed file and chunk count. Includes a file uploader that ingests an MD file directly into the index.
- **Audit**: Two metrics (resolved / unresolved) and a button to dump the conflicts JSON.
- **History**: Browse past queries from the SQLite store.

The sidebar holds:
- A mock-mode banner when `ANTHROPIC_API_KEY` is unset.
- A "Full file mode" toggle plus a file dropdown.
- A "Reset conversation" button.
- A read-only summary of the current settings.

## Module swap guide

To swap the embedding backend to Cohere, implement the `Embedder` interface and register it in `src/embedding/openai_embed.py:get_embedder`:

```python
# src/embedding/cohere_embed.py
from src.embedding.base import Embedder

class CohereEmbedder(Embedder):
    def __init__(self, api_key: str, model: str = "embed-english-v3.0"):
        import cohere
        self.client = cohere.Client(api_key)
        self.model = model
        self._dim = 1024

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self.client.embed(texts=texts, model=self.model, input_type="search_document")
        return resp.embeddings
```

Then register:

```python
# src/embedding/openai_embed.py
def get_embedder(backend: str, openai_key=None, cohere_key=None):
    if backend == "cohere":
        return CohereEmbedder(api_key=cohere_key)
    if backend == "openai":
        return OpenAIEmbedder(api_key=openai_key)
    return LocalEmbedder()
```

Update `Settings` to read `COHERE_API_KEY` and accept `cohere` as a valid backend. No retrieval, generation, or guardrail code changes; ChromaDB stores whatever vector dimension the embedder reports.

The same pattern works for any of the abstract base classes:
- `src/generation/base.py:Generator` for a different LLM provider.
- `src/reranking/base.py:Reranker` for a different reranker model.
- `src/guardrails/base.py:GroundednessScorer` for a custom NLI service.

## Testing

```
$ pytest -v
tests/test_citation_check.py::test_invalid_citation_caught PASSED        [  8%]
tests/test_citation_check.py::test_all_valid_citations_pass PASSED       [ 16%]
tests/test_contradiction.py::test_contradiction_detected_and_stored PASSED [ 25%]
tests/test_conversation_memory.py::test_followup_uses_prior_turn PASSED  [ 33%]
tests/test_edit_sync.py::test_edit_replaces_chunks_in_index PASSED       [ 41%]
tests/test_export.py::test_export_markdown_and_json PASSED               [ 50%]
tests/test_graph_expansion.py::test_graph_expansion_pulls_linked_files PASSED [ 58%]
tests/test_guardrails.py::test_groundedness_flags_fabricated_claim PASSED [ 66%]
tests/test_guardrails.py::test_groundedness_passes_verbatim PASSED       [ 75%]
tests/test_hybrid_retrieval.py::test_hybrid_beats_bm25_only PASSED       [ 83%]
tests/test_not_in_context.py::test_not_in_context_returns_suggestion PASSED [ 91%]
tests/test_watcher.py::test_watcher_triggers_reindex PASSED              [100%]

12 passed in 23.19s
```

The spec called for 10 tests; one of them (`test_guardrails.py`) holds two assertions split across two tests, so the file count is 10 and the test count is 12.

What each test proves:
- `test_guardrails`: a fabricated claim drives groundedness below 0.5 and is flagged; a verbatim claim scores above 0.7.
- `test_citation_check`: a citation pointing to a chunk not in the retrieved set is reported as invalid.
- `test_hybrid_retrieval`: hybrid retrieval includes at least as many relevant files in the top 5 as BM25 alone, and at least two relevant files.
- `test_graph_expansion`: graph expansion adds at least one chunk from a wikilinked file that the base retrieval did not pick.
- `test_contradiction`: ingesting `60 minutes` and `90 minutes` claims about the same topic produces a `Conflict` record.
- `test_conversation_memory`: a follow-up "And how do I extend that?" routes back to `auth.md` after a prior turn about session tokens.
- `test_not_in_context`: a query about an absent topic returns `NOT_IN_CONTEXT` and a nearest-topic suggestion.
- `test_edit_sync`: editing a section drops the old chunk from the index and replaces it with the new one.
- `test_watcher`: writing a new MD file to a watched directory fires the watcher and the new content shows up in the index.
- `test_export`: query history exports to both markdown and JSON with all fields preserved.

## Troubleshooting

1. **`python --version` reports < 3.11.** Pydantic v2 + ChromaDB 0.5 needs 3.11 or later. Install via `brew install python@3.12` or `apt install python3.12`.
2. **`kb` command not found.** This repo expects `python -m kb` rather than installing the package. If you prefer `kb`, add `pip install -e .` and the entry point will appear; we did not author a `setup.py` because the spec used the `python -m` form throughout.
3. **`Failed to send telemetry event ClientStartEvent`.** Harmless ChromaDB telemetry warning. Already silenced via `ANONYMIZED_TELEMETRY=False`; older logs may still show it.
4. **Streamlit shows a blank conflicts panel.** The conflicts file is keyed by source name. If you ingested files using a different relative path (e.g. `./example_docs/auth.md` vs `example_docs/auth.md`), conflict detection still works but the audit display might miss them. Run `python -m kb reindex` to rewrite paths consistently.
5. **First query after `kb ingest` is slow.** First call lazily loads the cross-encoder reranker and the NLI groundedness model (about 90 MB combined). Subsequent calls reuse the in-process cache.

## License

MIT, see `LICENSE`.
