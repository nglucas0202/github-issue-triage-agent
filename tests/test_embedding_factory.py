from unittest.mock import patch

import pytest

from app.config import EmbeddingConfig
from app.rag.embedding_factory import create_embedding_provider


@patch("app.rag.embedding_factory.VoyageEmbeddingProvider")
@patch("app.rag.embedding_factory.get_embedding_config")
def test_create_voyage_provider(
    mock_get_config,
    mock_voyage_provider,
):
    config = EmbeddingConfig(
        provider="voyage",
        api_key="test-api-key",
        model="voyage-4-lite",
    )

    mock_get_config.return_value = config

    result = create_embedding_provider()

    mock_voyage_provider.assert_called_once_with(config)
    assert result == mock_voyage_provider.return_value


@patch("app.rag.embedding_factory.JinaEmbeddingProvider")
@patch("app.rag.embedding_factory.get_embedding_config")
def test_create_jina_embedding_provider(
    mock_get_config,
    mock_jina_provider,
):
    mock_get_config.return_value = EmbeddingConfig(
        provider="jina",
        api_key="test-api-key",
        model="jina-embeddings-v5-text-small",
    )

    create_embedding_provider()

    mock_jina_provider.assert_called_once_with(
        mock_get_config.return_value
    )

"""
@patch("app.rag.embedding_factory.get_embedding_config")
def test_create_jina_provider_not_implemented(mock_get_config):
    mock_get_config.return_value = EmbeddingConfig(
        provider="jina",
        api_key="test-api-key",
        model="jina-embeddings-v5-text-small",
    )

    with pytest.raises(
        NotImplementedError,
        match="Jina embedding provider is not implemented yet",
    ):
        create_embedding_provider()
"""            