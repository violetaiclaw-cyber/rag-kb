"""Test fixtures: isolated data directory per test session."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def _isolated_data_dir():
    tmp = tempfile.mkdtemp(prefix="kb_tests_")
    os.environ["CHROMA_PERSIST_DIR"] = str(Path(tmp) / "chroma")
    os.environ["HISTORY_DB"] = str(Path(tmp) / "history.sqlite")
    os.environ["CONFLICTS_FILE"] = str(Path(tmp) / "conflicts.json")
    os.environ["LINK_GRAPH_FILE"] = str(Path(tmp) / "link_graph.json")
    os.environ["EDITS_LOG"] = str(Path(tmp) / "edits.log")
    os.environ["ANTHROPIC_API_KEY"] = ""
    from src.config import reset_settings

    reset_settings()
    yield tmp
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def clean_pipeline():
    from src.pipeline.ingest_pipeline import IngestPipeline
    from src.config import get_settings

    settings = get_settings()
    pipeline = IngestPipeline(settings)
    pipeline.store.reset()
    pipeline.link_graph.edges = {}
    pipeline.link_graph.file_to_chunks = {}
    pipeline.link_graph.save()
    pipeline.conflict_store.conflicts = []
    pipeline.conflict_store.save()
    return pipeline


@pytest.fixture
def example_docs_dir():
    return ROOT / "example_docs"
