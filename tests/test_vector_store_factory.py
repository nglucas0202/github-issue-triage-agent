from unittest.mock import patch

from app.config import EmbeddingConfig
from app.rag.vector_store import create_vector_store


@patch("app.rag.vector_store.ChromaVectorStore")
@patch("app.rag.vector_store.get_embedding_config")
def test_create_voyage_vector_store(
    mock_get_config,
    mock_vector_store,
):
    mock_get_config.return_value = EmbeddingConfig(
        provider="voyage",
        api_key="test-key",
        model="voyage-4-lite",
    )

    create_vector_store()

    mock_vector_store.assert_called_once_with(
        persist_directory="data/chroma",
        collection_name="github_docs_voyage_voyage_4_lite",
    )


@patch("app.rag.vector_store.ChromaVectorStore")
@patch("app.rag.vector_store.get_embedding_config")
def test_create_jina_vector_store(
    mock_get_config,
    mock_vector_store,
):
    mock_get_config.return_value = EmbeddingConfig(
        provider="jina",
        api_key="test-key",
        model="jina-embeddings-v5-text-small",
    )

    create_vector_store()

    mock_vector_store.assert_called_once_with(
        persist_directory="data/chroma",
        collection_name="github_docs_jina_jina_embeddings_v5_text_small",
    )