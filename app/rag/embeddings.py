from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Common interface for embedding providers."""

    # We sepearate the documents and query tasks as some embedding models
    # use different instructions or task settings for queries versus documents.

    @abstractmethod
    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings for documents."""
        pass

    @abstractmethod
    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for a search query."""
        pass