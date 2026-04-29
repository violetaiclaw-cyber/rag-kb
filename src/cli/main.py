from __future__ import annotations

import glob as _glob
import json as _json
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import get_settings
from src.memory.history_store import HistoryStore
from src.memory.session import SessionMemory
from src.pipeline.edit_pipeline import EditPipeline
from src.pipeline.ingest_pipeline import IngestPipeline
from src.pipeline.query_pipeline import QueryPipeline

app = typer.Typer(help="kb: Modular RAG knowledge base CLI", no_args_is_help=True)
console = Console()

SESSION_FILE = Path.home() / ".cache" / "kb_session.json"


def _session_id() -> str:
    SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    if SESSION_FILE.exists():
        try:
            data = _json.loads(SESSION_FILE.read_text())
            ts = float(data.get("timestamp", 0))
            sid = data.get("id")
            if sid and time.time() - ts < 1800:
                data["timestamp"] = time.time()
                SESSION_FILE.write_text(_json.dumps(data))
                return sid
        except Exception:
            pass
    sid = uuid.uuid4().hex[:12]
    SESSION_FILE.write_text(_json.dumps({"id": sid, "timestamp": time.time()}))
    return sid


def _save_buffer(session_id: str, session: SessionMemory) -> None:
    path = Path.home() / ".cache" / f"kb_buf_{session_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json.dumps(session.history()))


def _load_buffer(session_id: str, session: SessionMemory) -> None:
    path = Path.home() / ".cache" / f"kb_buf_{session_id}.json"
    if not path.exists():
        return
    try:
        history = _json.loads(path.read_text())
        for turn in history:
            session.add_turn(turn["role"], turn["content"])
    except Exception:
        pass


def _print_warnings(warnings: list[str]) -> None:
    if not warnings:
        return
    for w in warnings:
        console.print(f"[yellow]{w}[/yellow]")
    console.print()


@app.command()
def ingest(path: str = typer.Argument(..., help="MD file or glob pattern")) -> None:
    """Ingest one or many MD files into the index."""
    settings = get_settings()
    pipeline = IngestPipeline(settings)
    paths: list[Path] = []
    if any(c in path for c in "*?["):
        paths = [Path(p) for p in _glob.glob(path, recursive=True)]
    else:
        p = Path(path)
        if p.is_dir():
            paths = list(p.rglob("*.md"))
        elif p.exists():
            paths = [p]
        else:
            console.print(f"[red]No files found at: {path}[/red]")
            raise typer.Exit(1)

    if not paths:
        console.print(f"[red]No files matched: {path}[/red]")
        raise typer.Exit(1)

    table = Table("File", "Chunks", "Conflicts", "Duration", title="Ingest results")
    total_conflicts = 0
    for p in paths:
        result = pipeline.ingest_file(p)
        total_conflicts += result["conflicts"]
        table.add_row(
            str(p),
            str(result["chunks"]),
            str(result["conflicts"]),
            f"{result['duration']:.2f}s",
        )
    console.print(table)
    console.print(f"[green]Ingested {len(paths)} file(s), {total_conflicts} new conflict(s) detected.[/green]")


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to ask"),
    file: Optional[str] = typer.Option(None, "--file", help="Full-file mode: bypass chunking, ingest entire file."),
    new_session: bool = typer.Option(False, "--new-session", help="Reset conversation memory"),
    raw: bool = typer.Option(False, "--raw", help="Skip guardrail layers (power user)"),
    filter_tags: Optional[str] = typer.Option(None, "--filter", help="Metadata filter, e.g. tags=security"),
) -> None:
    """Query the knowledge base, with multi-turn memory + guardrails."""
    settings = get_settings()
    sid = uuid.uuid4().hex[:12] if new_session else _session_id()
    session = SessionMemory(max_turns=settings.conversation_turns, idle_timeout=settings.session_idle_timeout)
    if not new_session:
        _load_buffer(sid, session)
    pipeline = QueryPipeline(settings, session=session)
    history = HistoryStore(settings.history_db)

    filters: Optional[dict] = None
    if filter_tags:
        if "=" in filter_tags:
            k, v = filter_tags.split("=", 1)
            filters = {k.strip(): v.strip()}

    full_file_path = Path(file) if file else None
    result = pipeline.query(question, filters=filters, skip_guardrails=raw, full_file=full_file_path)

    if result.mock_mode:
        console.print("[bold cyan][MOCK MODE] ANTHROPIC_API_KEY not set. Pipeline runs end-to-end with deterministic mock generator.[/bold cyan]\n")

    _print_warnings(result.warnings)

    if result.not_in_context and result.nearest_topic:
        console.print(Panel(result.answer, title="Suggestion", border_style="yellow"))
    else:
        console.print(Panel(result.answer, title="Answer", border_style="green"))

    if result.chunks:
        sources_table = Table("Source", "Chunk", "Score", "Heading", title="Sources used")
        for c in result.chunks:
            sources_table.add_row(
                Path(c.source_file).name,
                str(c.chunk_index),
                f"{c.score:.3f}",
                " > ".join(c.heading_path) if c.heading_path else "",
            )
        console.print(sources_table)

    if result.groundedness is not None:
        console.print(f"[dim]Groundedness: {result.groundedness.score:.3f} (threshold {result.groundedness.threshold:.2f})[/dim]")

    history.add(sid, result)
    _save_buffer(sid, session)
    history.close()


@app.command()
def edit(
    file: str = typer.Argument(...),
    section: Optional[str] = typer.Option(None, "--section"),
    content: Optional[str] = typer.Option(None, "--content"),
    find: Optional[str] = typer.Option(None, "--find"),
    replace: Optional[str] = typer.Option(None, "--replace"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
) -> None:
    """Edit a markdown source file. Diff preview shown before any write."""
    pipeline = EditPipeline()
    file_path = Path(file)
    if section is not None and content is not None:
        diff = pipeline.preview_section(file_path, section, content)
        console.print(Panel(diff or "(no changes)", title="Proposed change", border_style="cyan"))
        if not yes:
            confirm = typer.confirm("Apply this change?")
            if not confirm:
                console.print("[yellow]Aborted.[/yellow]")
                return
        result = pipeline.apply_section(file_path, section, content)
    elif find is not None and replace is not None:
        diff = pipeline.preview_replace(file_path, find, replace)
        console.print(Panel(diff or "(no changes)", title="Proposed change", border_style="cyan"))
        if not yes:
            confirm = typer.confirm("Apply this change?")
            if not confirm:
                console.print("[yellow]Aborted.[/yellow]")
                return
        result = pipeline.apply_replace(file_path, find, replace)
    else:
        console.print("[red]Provide --section + --content OR --find + --replace[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Applied. Reindexed {result['ingest']['chunks']} chunks.[/green]")


@app.command()
def audit() -> None:
    """List all unresolved contradictions in the index."""
    settings = get_settings()
    from src.guardrails.contradiction import ConflictStore

    store = ConflictStore(settings.conflicts_file)
    if not store.conflicts:
        console.print("[green]No contradictions detected.[/green]")
        return
    table = Table("ID", "A: source/chunk", "B: source/chunk", "Resolved", title="Contradiction audit")
    for c in store.conflicts:
        table.add_row(
            c.id,
            f"{c.claim_a['source']} / {c.claim_a['chunk']}",
            f"{c.claim_b['source']} / {c.claim_b['chunk']}",
            "yes" if c.resolved else "no",
        )
    console.print(table)
    for c in store.conflicts:
        console.print(Panel(
            f"A ({c.claim_a['source']} chunk {c.claim_a['chunk']}):\n{c.claim_a['text']}\n\n"
            f"B ({c.claim_b['source']} chunk {c.claim_b['chunk']}):\n{c.claim_b['text']}",
            title=c.id, border_style="yellow",
        ))


@app.command()
def status() -> None:
    """Show files indexed, chunk count, conflicts, and current model."""
    settings = get_settings()
    from src.retrieval.vector_store import ChromaVectorStore
    from src.guardrails.contradiction import ConflictStore

    store = ChromaVectorStore(settings.chroma_persist_dir)
    chunks = store.all_chunks()
    files = sorted({c.source_file for c in chunks})
    cs = ConflictStore(settings.conflicts_file)

    table = Table("Setting", "Value", title="Knowledge base status")
    table.add_row("LLM model", settings.llm_model)
    table.add_row("LLM mode", "live" if settings.anthropic_api_key else "MOCK")
    table.add_row("Embedding backend", settings.embedding_backend)
    table.add_row("Chunk strategy", settings.chunk_strategy)
    table.add_row("Reranker", "enabled" if settings.rerank_enabled else "disabled")
    table.add_row("Indexed chunks", str(len(chunks)))
    table.add_row("Indexed files", str(len(files)))
    table.add_row("Unresolved conflicts", str(sum(1 for c in cs.conflicts if not c.resolved)))
    console.print(table)
    if files:
        files_table = Table("File", "Chunks", title="Indexed files")
        for f in files:
            files_table.add_row(f, str(sum(1 for c in chunks if c.source_file == f)))
        console.print(files_table)


@app.command()
def sources(question: str) -> None:
    """Show retrieved chunks for a query without generating an answer."""
    pipeline = QueryPipeline()
    if pipeline.store.count() == 0:
        console.print("[red]No chunks indexed.[/red]")
        return
    retrieved = pipeline.hybrid.retrieve(question, top_k=pipeline.settings.top_k * 4)
    reranked = pipeline.reranker.rerank(question, retrieved, top_k=pipeline.settings.top_k)
    expanded = pipeline.expander.expand(reranked)
    table = Table("File", "Chunk", "Score", "Linked from", "Preview", title=f"Sources for: {question}")
    for c in expanded:
        table.add_row(
            Path(c.source_file).name,
            str(c.chunk_index),
            f"{c.score:.3f}",
            Path(c.extras.get("linked_from_file", "")).name if c.extras.get("linked_from") else "",
            c.content[:80].replace("\n", " "),
        )
    console.print(table)


@app.command()
def watch(directory: str) -> None:
    """Start a file-system watcher. Reindexes MD files on change."""
    from src.ingestion.watcher import DirectoryWatcher

    pipeline = IngestPipeline()
    bm25 = None
    try:
        bm25 = pipeline.embedder  # noqa: keep import path warm
    except Exception:
        pass

    def on_change(kind: str, path_str: str) -> None:
        if kind == "deleted":
            pipeline.remove_file(Path(path_str))
            console.print(f"[red][-][/red] Removed {Path(path_str).name} from index")
            return
        if kind == "moved":
            old, new = path_str.split("->", 1)
            pipeline.remove_file(Path(old))
            res = pipeline.ingest_file(Path(new))
            console.print(f"[blue][~][/blue] Renamed {Path(old).name} -> {Path(new).name}, {res['chunks']} chunks")
            return
        try:
            res = pipeline.ingest_file(Path(path_str))
            console.print(
                f"[green][+][/green] Reindexed {Path(path_str).name}, {res['chunks']} chunks updated ({res['duration']:.1f}s)"
            )
        except Exception as e:
            console.print(f"[red]Failed to reindex {path_str}: {e}[/red]")

    directory_path = Path(directory)
    if not directory_path.is_dir():
        console.print(f"[red]Not a directory: {directory}[/red]")
        raise typer.Exit(1)

    watcher = DirectoryWatcher(directory_path, on_change)
    console.print(f"[cyan]Watching {directory_path} (Ctrl+C to stop)[/cyan]")
    watcher.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        watcher.stop()
        console.print("\n[yellow]Watcher stopped.[/yellow]")


@app.command()
def reindex() -> None:
    """Force a full reindex by clearing then re-ingesting every known file."""
    settings = get_settings()
    pipeline = IngestPipeline(settings)
    files = sorted({c.source_file for c in pipeline.store.all_chunks()})
    pipeline.store.reset()
    pipeline.link_graph.edges = {}
    pipeline.link_graph.file_to_chunks = {}
    pipeline.link_graph.save()
    pipeline.conflict_store.conflicts = []
    pipeline.conflict_store.save()
    console.print(f"[cyan]Reindexing {len(files)} file(s)...[/cyan]")
    for f in files:
        if Path(f).exists():
            pipeline.ingest_file(Path(f))
    console.print("[green]Reindex complete.[/green]")


@app.command()
def export(
    format: str = typer.Option("markdown", "--format", help="markdown | json"),
    since: Optional[str] = typer.Option(None, "--since", help="ISO date filter (e.g. 2026-04-01)"),
    output: Optional[str] = typer.Option(None, "--output", help="Output file path"),
) -> None:
    """Export query history to markdown or JSON."""
    settings = get_settings()
    history = HistoryStore(settings.history_db)
    rows = history.fetch_all(since=since)
    history.close()
    if format == "json":
        out_path = Path(output) if output else Path(f"history_export.json")
        out_path.write_text(_json.dumps(rows, indent=2))
        console.print(f"[green]Exported {len(rows)} rows to {out_path}[/green]")
        return
    out_path = Path(output) if output else Path("history_export.md")
    lines = ["# Query history export", ""]
    for r in rows:
        lines.append(f"## {r['timestamp']}")
        lines.append(f"**Q:** {r['query']}")
        lines.append("")
        lines.append(f"**A:** {r['answer']}")
        if r.get("sources"):
            try:
                srcs = _json.loads(r["sources"])
                lines.append("")
                lines.append("Sources:")
                for s in srcs:
                    lines.append(f"- {s.get('file')}, chunk {s.get('chunk')}, score {s.get('score'):.3f}")
            except Exception:
                pass
        if r.get("groundedness") is not None:
            lines.append(f"\nGroundedness: {r['groundedness']:.3f}")
        lines.append("\n---\n")
    out_path.write_text("\n".join(lines))
    console.print(f"[green]Exported {len(rows)} rows to {out_path}[/green]")


@app.command()
def serve() -> None:
    """Launch the Streamlit web UI on http://localhost:8501."""
    import subprocess

    subprocess.run([sys.executable, "-m", "streamlit", "run", "src/ui/web.py"])


if __name__ == "__main__":
    app()
