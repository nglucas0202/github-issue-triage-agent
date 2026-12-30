import logging

from app.rag.document_loader import load_repository_documents
from app.rag.chunker import chunk_documents
from app.rag.embedding_factory import create_embedding_provider
from app.rag.vector_store import create_vector_store

logger = logging.getLogger(__name__)

EMBEDDING_BATCH_SIZE = 16
VECTOR_STORE_BATCH_SIZE = 100


"""Load, chunk, embed, and store repository documentation."""
def ingest_repository(owner: str, repo: str) -> int:

    repository = f"{owner}/{repo}"
    logger.info("Starting ingestion for %s", repository)

    # 1. Load documentation
    documents = load_repository_documents(owner, repo)


    # 2. Prepare vector store and remove previous index
    vector_store = create_vector_store()

    if not documents:
        vector_store.delete_repository(repository)
        logger.warning("No documentation found for %s", repository)
        return 0

    # 3. Split documents into chunks
    chunks = chunk_documents(documents)

    if not chunks:
        vector_store.delete_repository(repository)
        logger.warning("No document chunks generated for %s", repository)
        return 0

    # 4. Generate embeddings and store in batches
    embedding_provider = create_embedding_provider()
    all_embeddings = []
    embedding_batches = 0

    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch_chunks = chunks[start:start + EMBEDDING_BATCH_SIZE]
        batch_texts = [chunk.content for chunk in batch_chunks]

        embeddings = embedding_provider.embed_documents(batch_texts)
        if len(embeddings) != len(batch_chunks):
            raise ValueError("The number of embeddings must match the number of input chunks.")

        all_embeddings.extend(embeddings)
        embedding_batches += 1

        logger.info(
            "Generated embedding batch: %d/%d chunks",
            min(start + len(batch_chunks), len(chunks)),
            len(chunks),
        )

    # 5. Replace the existing repository index
    vector_store.delete_repository(repository)
    storage_batches = 0

    for start in range(0, len(chunks), VECTOR_STORE_BATCH_SIZE):
        batch_chunks = chunks[start:start + VECTOR_STORE_BATCH_SIZE]
        batch_embeddings = all_embeddings[
            start:start + VECTOR_STORE_BATCH_SIZE
        ]

        vector_store.add_chunks(batch_chunks, batch_embeddings)
        storage_batches += 1

        logger.info(
            "Stored vector batch: %d/%d chunks",
            min(start + len(batch_chunks), len(chunks)),
            len(chunks),
        )

    # Final log message on injection summary
    logger.info(
        "Ingestion completed for %s: "
        "%d documents, %d chunks, "
        "%d embedding batches, %d storage batches",
        repository,
        len(documents),
        len(chunks),
        embedding_batches,
        storage_batches,
    )
    return len(chunks)