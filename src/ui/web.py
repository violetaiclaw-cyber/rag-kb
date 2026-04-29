from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.config import get_settings
from src.guardrails.contradiction import ConflictStore
from src.memory.history_store import HistoryStore
from src.memory.session import SessionMemory
from src.pipeline.edit_pipeline import EditPipeline
from src.pipeline.ingest_pipeline import IngestPipeline
from src.pipeline.query_pipeline import QueryPipeline
from src.retrieval.vector_store import ChromaVectorStore

st.set_page_config(page_title="Modular RAG knowledge base", layout="wide")


@st.cache_resource
def get_pipeline_resources():
    settings = get_settings()
    session = SessionMemory(max_turns=settings.conversation_turns, idle_timeout=settings.session_idle_timeout)
    pipeline = QueryPipeline(settings, session=session)
    ingest = IngestPipeline(settings)
    edit = EditPipeline(settings)
    history = HistoryStore(settings.history_db)
    return settings, pipeline, ingest, edit, history


settings, pipeline, ingest_pipeline, edit_pipeline, history = get_pipeline_resources()

if "session_id" not in st.session_state:
    import uuid as _uuid

    st.session_state.session_id = _uuid.uuid4().hex[:12]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Chat"

with st.sidebar:
    st.title("kb")
    st.caption("Modular RAG knowledge base")
    st.markdown("---")
    if not settings.anthropic_api_key:
        st.warning("MOCK MODE: ANTHROPIC_API_KEY not set. Pipeline still runs end-to-end.")
    full_file_mode = st.toggle("Full file mode", value=False, help="Bypass chunking; send a whole file to the LLM.")
    full_file_choice: str = ""
    if full_file_mode:
        all_files = sorted({c.source_file for c in pipeline.store.all_chunks()})
        full_file_choice = st.selectbox("File", options=all_files) if all_files else ""
    if st.button("Reset conversation"):
        st.session_state.messages = []
        pipeline.reset_session()
    st.markdown("---")
    st.caption("Settings")
    st.write(f"Model: `{settings.llm_model}`")
    st.write(f"Embedding: `{settings.embedding_backend}`")
    st.write(f"Chunk strategy: `{settings.chunk_strategy}`")
    st.write(f"Top K: `{settings.top_k}`")
    st.write(f"Reranker: `{settings.rerank_enabled}`")
    st.write(f"Threshold: `{settings.groundedness_threshold}`")

tab_chat, tab_sources, tab_conflicts, tab_files, tab_audit, tab_history = st.tabs(
    ["Chat", "Sources", "Conflicts", "Files", "Audit", "History"]
)

with tab_chat:
    st.subheader("Chat")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            for w in msg.get("warnings", []):
                st.warning(w)
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s['file']}** chunk {s['chunk']} (score {s['score']:.3f})")
                        st.code(s.get("preview", "")[:500])
    user_input = st.chat_input("Ask a question")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        full_file = Path(full_file_choice) if (full_file_mode and full_file_choice) else None
        result = pipeline.query(user_input, full_file=full_file)
        sources = [
            {
                "file": Path(c.source_file).name,
                "chunk": c.chunk_index,
                "score": c.score,
                "preview": c.content,
            }
            for c in result.chunks
        ]
        msg = {
            "role": "assistant",
            "content": result.answer,
            "warnings": result.warnings,
            "sources": sources,
        }
        st.session_state.messages.append(msg)
        history.add(st.session_state.session_id, result)
        with st.chat_message("assistant"):
            for w in result.warnings:
                st.warning(w)
            st.markdown(result.answer)
            if result.groundedness is not None:
                st.caption(f"Groundedness: {result.groundedness.score:.3f}")
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.markdown(f"**{s['file']}** chunk {s['chunk']} (score {s['score']:.3f})")
                        st.code(s.get("preview", "")[:500])

with tab_sources:
    st.subheader("Last retrieval")
    if st.session_state.messages and st.session_state.messages[-1].get("sources"):
        for s in st.session_state.messages[-1]["sources"]:
            st.markdown(f"### {s['file']} chunk {s['chunk']}")
            st.caption(f"Score: {s['score']:.3f}")
            st.code(s.get("preview", "")[:800])
    else:
        st.info("Ask a question in the Chat tab to populate this panel.")

with tab_conflicts:
    st.subheader("Unresolved contradictions")
    cstore = ConflictStore(settings.conflicts_file)
    if not cstore.conflicts:
        st.success("No contradictions detected.")
    for c in cstore.conflicts:
        with st.expander(f"{c.id} {'(resolved)' if c.resolved else ''}"):
            st.markdown(f"**A: {c.claim_a['source']} chunk {c.claim_a['chunk']}**")
            st.code(c.claim_a["text"])
            st.markdown(f"**B: {c.claim_b['source']} chunk {c.claim_b['chunk']}**")
            st.code(c.claim_b["text"])
            st.caption(f"Detected at {c.detected_at}")
            if not c.resolved and st.button(f"Mark resolved: {c.id}", key=f"resolve-{c.id}"):
                cstore.mark_resolved(c.id)
                st.experimental_rerun()

with tab_files:
    st.subheader("Indexed files")
    store = ChromaVectorStore(settings.chroma_persist_dir)
    chunks = store.all_chunks()
    files = sorted({c.source_file for c in chunks})
    for f in files:
        cnt = sum(1 for c in chunks if c.source_file == f)
        st.markdown(f"- **{Path(f).name}** ({cnt} chunks) `{f}`")
    st.markdown("---")
    st.caption("Upload a markdown file to ingest it.")
    uploaded = st.file_uploader("Add a markdown file", type=["md"])
    if uploaded is not None:
        target_dir = Path("data/uploaded")
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / uploaded.name
        target.write_bytes(uploaded.read())
        result = ingest_pipeline.ingest_file(target)
        st.success(f"Ingested {target.name}: {result['chunks']} chunks, {result['conflicts']} new conflict(s)")

with tab_audit:
    st.subheader("Audit")
    cstore = ConflictStore(settings.conflicts_file)
    st.metric("Unresolved", sum(1 for c in cstore.conflicts if not c.resolved))
    st.metric("Resolved", sum(1 for c in cstore.conflicts if c.resolved))
    if st.button("Export conflicts JSON"):
        st.code(json.dumps([c.__dict__ for c in cstore.conflicts], indent=2))

with tab_history:
    st.subheader("Past queries")
    rows = history.fetch_all()
    for r in reversed(rows[-50:]):
        with st.expander(f"{r['timestamp']}: {r['query'][:80]}"):
            st.markdown(f"**Q:** {r['query']}")
            st.markdown(f"**A:** {r['answer']}")
            if r.get("groundedness") is not None:
                st.caption(f"Groundedness: {r['groundedness']:.3f}")
            if r.get("sources"):
                try:
                    srcs = json.loads(r["sources"])
                    for s in srcs:
                        st.caption(f"- {s.get('file')} chunk {s.get('chunk')} (score {s.get('score', 0):.3f})")
                except Exception:
                    pass
