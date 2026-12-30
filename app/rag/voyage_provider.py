import time
import voyageai
from voyageai.error import RateLimitError

from app.config import EmbeddingConfig
from app.rag.embeddings import EmbeddingProvider


"""Embedding provider using Voyage AI."""
class VoyageEmbeddingProvider(EmbeddingProvider):

    def __init__(self, config: EmbeddingConfig):
        if not config.api_key:
            raise ValueError("VOYAGE_API_KEY is not configured.")

        if not config.model:
            raise ValueError("VOYAGE_MODEL is not configured.")

        print("Creating Voyage Embedding Provider")
        self.client = voyageai.Client(
            api_key=config.api_key,
        )
        self.model = config.model


    def _embed_with_retry(
        self,
        texts: list[str],
        input_type: str,
    ) -> list[list[float]]:
        if not texts:
            return []
        
        max_retries = 3

        for attempt in range(max_retries + 1):
            try:
                response = self.client.embed(
                    texts,
                    model=self.model,
                    input_type=input_type,
                )

                return response.embeddings

            except RateLimitError:
                if attempt == max_retries:
                    raise

                wait_time = 20 * (2 ** attempt)
                time.sleep(wait_time)

        raise RuntimeError("Embedding request failed after retries.")   


    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return self._embed_with_retry(
            texts=texts,
            input_type="document",
    )

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        embeddings = self._embed_with_retry(
            texts=[text],
            input_type="query",
        )

        return embeddings[0]