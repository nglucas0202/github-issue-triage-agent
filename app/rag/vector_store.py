import re
import chromadb

from app.rag.chunker import DocumentChunk
from app.config import get_embedding_config


"""Build a ChromaDB collection name from provider and model."""
def build_collection_name(provider: str, model: str) -> str:

    name = f"github_docs_{provider}_{model}".lower()

    name = re.sub(r"[^a-z0-9]+", "_", name)

    return name.strip("_")


"""Vector storage and similarity search using ChromaDB."""
class ChromaVectorStore:

    def __init__(
        self,
        persist_directory: str = "data/chroma",
        collection_name: str = "github_documentation",
    ):
        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Store document chunks and their embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError(
                "The number of chunks must match the number of embeddings."
            )

        if not chunks:
            return

        ids = [
            f"{chunk.repository}:{chunk.file_path}:{chunk.chunk_index}"
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=[chunk.content for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "repository": chunk.repository,
                    "file_path": chunk.file_path,
                    "chunk_index": chunk.chunk_index,
                }
                for chunk in chunks
            ],
        )


    """ This is the example return from search, assuming single query embedding.
    {
        "ids": [
            [
                "owner/repo:docs/auth.md:0",
                "owner/repo:docs/auth.md:1"
            ]
        ],
        "documents": [
            [
                "JWT authentication uses access tokens.",
                "Refresh tokens allow users to renew sessions."
            ]
        ],
        "metadatas": [
            [
                {
                    "repository": "owner/repo",
                    "file_path": "docs/auth.md",
                    "chunk_index": 0
                },
                {
                    "repository": "owner/repo",
                    "file_path": "docs/auth.md",
                    "chunk_index": 1
                }
            ]
        ],
        "distances": [
            [
                0.0,
                0.15
            ]
        ]
    }
    """

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        repository: str | None = None,
    ) -> dict:
        """Retrieve the most similar document chunks."""

        if n_results <= 0:
            raise ValueError("n_results must be positive.")

        if self.collection.count() == 0:
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, self.collection.count()),
            include=["documents", "metadatas", "distances"],
            where={"repository": repository} if repository else None,
        )


    """Delete all indexed chunks belonging to a repository."""
    def delete_repository(self, repository: str) -> None:

        self.collection.delete(
            where={"repository": repository}
        )



"""Create a vector store for the configured embedding model."""
def create_vector_store(
    persist_directory: str = "data/chroma",
) -> ChromaVectorStore:

    config = get_embedding_config()

    collection_name = build_collection_name(
        provider=config.provider,
        model=config.model,
    )

    return ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
