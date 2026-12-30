from app.config import get_embedding_config
from app.rag.embedding_factory import create_embedding_provider


sample_documents = [
    "The repository uses JWT tokens for API authentication.",
    "The application connects to PostgreSQL using SQLAlchemy.",
]

sample_query = "How does the application authenticate API requests?"


for provider_name in ["voyage", "jina"]:
    print(f"\nTesting {provider_name}...")

    config = get_embedding_config(provider_name)

    # Temporarily select this provider through the environment.
    import os
    os.environ["EMBEDDING_PROVIDER"] = provider_name

    provider = create_embedding_provider()

    document_vectors = provider.embed_documents(sample_documents)
    query_vector = provider.embed_query(sample_query)

    print(f"Document vectors: {len(document_vectors)}")
    print(f"Embedding dimensions: {len(document_vectors[0])}")
    print(f"Query dimensions: {len(query_vector)}")
    print(f"All dimensions match: {len(document_vectors[0]) == len(query_vector)}")