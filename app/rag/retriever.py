from app.rag.embedding_factory import create_embedding_provider
from app.rag.vector_store import create_vector_store


"""Retrieve relevant documentation using vector similarity."""
class Retriever:

    def __init__(self):
        self.embedding_provider = create_embedding_provider()
        self.vector_store = create_vector_store()

    def retrieve(
        self,
        query: str,
        repository: str | None = None,
        n_results: int = 5,
    ) -> dict:
        """Retrieve relevant documentation chunks."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        query_embedding = self.embedding_provider.embed_query(query)

        return self.vector_store.search(
            query_embedding=query_embedding,
            n_results=n_results,
            repository=repository,
        )