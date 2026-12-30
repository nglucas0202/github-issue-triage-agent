from app.config import get_embedding_config
from app.rag.embeddings import EmbeddingProvider
from app.rag.voyage_provider import VoyageEmbeddingProvider
from app.rag.jina_provider import JinaEmbeddingProvider


"""Create an embedding provider based on configuration."""
def create_embedding_provider() -> EmbeddingProvider:

    config = get_embedding_config()

    if config.provider == "voyage":
        return VoyageEmbeddingProvider(config)

    if config.provider == "jina":
        return JinaEmbeddingProvider(config)

    raise ValueError(
        f"Unsupported embedding provider: {config.provider}"
    )