from __future__ import annotations

from src.embedding.base import Embedder


class OpenAIEmbedder(Embedder):
    """OpenAI text-embedding-3-small. Requires OPENAI_API_KEY."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "openai package not installed. Run `pip install openai` to use OpenAIEmbedder."
            ) from e
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self._dim = 1536

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]


def get_embedder(backend: str, openai_key: str | None = None) -> Embedder:
    if backend == "openai":
        if not openai_key:
            raise RuntimeError("EMBEDDING_BACKEND=openai requires OPENAI_API_KEY")
        return OpenAIEmbedder(api_key=openai_key)
    from src.embedding.local_embed import LocalEmbedder

    return LocalEmbedder()
