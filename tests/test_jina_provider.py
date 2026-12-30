import pytest
import requests
from unittest.mock import Mock, patch

from app.config import EmbeddingConfig
from app.rag.jina_provider import (
    JINA_API_URL,
    JinaEmbeddingProvider,
)


@pytest.fixture
def embedding_config():
    return EmbeddingConfig(
        provider="jina",
        api_key="test-api-key",
        model="jina-embeddings-v5-text-small",
    )


@patch("app.rag.jina_provider.requests.post")
def test_embed_documents(mock_post, embedding_config):
    mock_response = Mock()
    mock_response.json.return_value = {
        "data": [
            {"embedding": [0.1, 0.2, 0.3]},
            {"embedding": [0.4, 0.5, 0.6]},
        ]
    }
    mock_post.return_value = mock_response

    provider = JinaEmbeddingProvider(embedding_config)

    result = provider.embed_documents(["First document", "Second document"])

    assert result == [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    mock_post.assert_called_once_with(
        JINA_API_URL,
        headers={
            "Authorization": "Bearer test-api-key",
            "Content-Type": "application/json",
        },
        json={
            "model": "jina-embeddings-v5-text-small",
            "task": "retrieval.passage",
            "input": ["First document", "Second document"],
        },
        timeout=30,
    )


@patch("app.rag.jina_provider.requests.post")
def test_embed_query(mock_post, embedding_config):
    mock_response = Mock()
    mock_response.json.return_value = {
        "data": [
            {"embedding": [0.7, 0.8, 0.9]}
        ]
    }
    mock_post.return_value = mock_response

    provider = JinaEmbeddingProvider(embedding_config)

    result = provider.embed_query("How does authentication work?")

    assert result == [0.7, 0.8, 0.9]

    mock_post.assert_called_once_with(
        JINA_API_URL,
        headers={
            "Authorization": "Bearer test-api-key",
            "Content-Type": "application/json",
        },
        json={
            "model": "jina-embeddings-v5-text-small",
            "task": "retrieval.query",
            "input": ["How does authentication work?"],
        },
        timeout=30,
    )


@patch("app.rag.jina_provider.requests.post")
def test_embed_documents_empty_input(mock_post, embedding_config):
    provider = JinaEmbeddingProvider(embedding_config)

    result = provider.embed_documents([])

    assert result == []
    mock_post.assert_not_called()


def test_missing_api_key():
    config = EmbeddingConfig(
        provider="jina",
        api_key="",
        model="jina-embeddings-v5-text-small",
    )

    with pytest.raises(ValueError, match="JINA_API_KEY is not configured"):
        JinaEmbeddingProvider(config)


@patch("app.rag.jina_provider.requests.post")
def test_api_error_propagates(mock_post, embedding_config):
    mock_response = Mock()
    mock_response.raise_for_status.side_effect = requests.HTTPError(
        "401 Unauthorized"
    )
    mock_post.return_value = mock_response

    provider = JinaEmbeddingProvider(embedding_config)

    with pytest.raises(requests.HTTPError, match="401 Unauthorized"):
        provider.embed_documents(["Test document"])