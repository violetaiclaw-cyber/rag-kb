from pathlib import Path
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None

    embedding_backend: Literal["local", "openai"] = "local"
    llm_model: str = "claude-sonnet-4-6"

    chroma_persist_dir: Path = Path("./data/chroma")
    chunk_strategy: Literal["fixed", "structural", "semantic"] = "structural"
    top_k: int = 5
    groundedness_threshold: float = 0.75
    rerank_enabled: bool = True
    query_expand: bool = False

    conversation_turns: int = 5
    session_idle_timeout: int = 1800

    watch_dir: Optional[str] = None
    history_db: Path = Path("./data/history.sqlite")
    conflicts_file: Path = Path("./data/conflicts.json")
    link_graph_file: Path = Path("./data/link_graph.json")
    edits_log: Path = Path("./data/edits.log")


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        for path in (
            _settings.chroma_persist_dir,
            _settings.history_db.parent,
            _settings.conflicts_file.parent,
        ):
            Path(path).mkdir(parents=True, exist_ok=True)
    return _settings


def reset_settings() -> None:
    global _settings
    _settings = None
