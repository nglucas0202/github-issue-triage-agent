import requests

from app.config import EmbeddingConfig
from app.rag.embeddings import EmbeddingProvider


JINA_API_URL = "https://api.jina.ai/v1/embeddings"


"""Embedding provider using Jina AI."""
class JinaEmbeddingProvider(EmbeddingProvider):

    def __init__(self, config: EmbeddingConfig):
        if not config.api_key:
            raise ValueError(
                "JINA_API_KEY is not configured."
            )
        if not config.model:
            raise ValueError("JINA_MODEL is not configured.")

        print("Creating Jina Embedding Provider")
        self.api_key = config.api_key
        self.model = config.model

    def _embed(
        self,
        texts: list[str],
        task: str,
    ) -> list[list[float]]:
        if not texts:
            return []

        # Same endpoint for embedding and query, just different task.
        response = requests.post(
            JINA_API_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "task": task,
                "input": texts,
            },
            timeout=30,
        )

        response.raise_for_status()

        data = response.json()

        return [
            item["embedding"]
            for item in data["data"]
        ]

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return self._embed(
            texts,
            task="retrieval.passage",
        )

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        embeddings = self._embed(
            [text],
            task="retrieval.query",
        )

        return embeddings[0]