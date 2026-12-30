from unittest.mock import Mock, patch
import voyageai
import pytest

from app.config import EmbeddingConfig
from app.rag.voyage_provider import VoyageEmbeddingProvider


@pytest.fixture
def voyage_config():
    return EmbeddingConfig(
        provider="voyage",
        api_key="test-api-key",
        model="voyage-4-lite",
    )


@patch("app.rag.voyage_provider.voyageai.Client")
def test_embed_documents(mock_client_class, voyage_config):
    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_client.embed.return_value.embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    provider = VoyageEmbeddingProvider(voyage_config)

    result = provider.embed_documents(
        ["First document", "Second document"]
    )

    assert result == [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    mock_client.embed.assert_called_once_with(
        ["First document", "Second document"],
        model="voyage-4-lite",
        input_type="document",
    )


@patch("app.rag.voyage_provider.voyageai.Client")
def test_embed_query(mock_client_class, voyage_config):
    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_client.embed.return_value.embeddings = [
        [0.1, 0.2, 0.3],
    ]

    provider = VoyageEmbeddingProvider(voyage_config)

    result = provider.embed_query("How does authentication work?")

    assert result == [0.1, 0.2, 0.3]

    mock_client.embed.assert_called_once_with(
        ["How does authentication work?"],
        model="voyage-4-lite",
        input_type="query",
    )


@patch("app.rag.voyage_provider.voyageai.Client")
def test_embed_documents_empty_list(
    mock_client_class,
    voyage_config,
):
    provider = VoyageEmbeddingProvider(voyage_config)

    assert provider.embed_documents([]) == []

    mock_client_class.return_value.embed.assert_not_called()


def test_missing_api_key():
    config = EmbeddingConfig(
        provider="voyage",
        api_key="",
        model="voyage-4-lite",
    )

    with pytest.raises(
        ValueError,
        match="VOYAGE_API_KEY is not configured",
    ):
        VoyageEmbeddingProvider(config)


@patch("app.rag.voyage_provider.time.sleep")
@patch("app.rag.voyage_provider.voyageai.Client")
def test_embed_documents_retries_after_rate_limit(
    mock_client_class,
    mock_sleep,
    voyage_config,
):
    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_client.embed.side_effect = [
        voyageai.error.RateLimitError(
            message="Rate limit exceeded",
            http_status=429,
        ),
        Mock(embeddings=[[0.1, 0.2, 0.3]]),
    ]

    provider = VoyageEmbeddingProvider(voyage_config)

    result = provider.embed_documents(["Test document"])

    assert result == [[0.1, 0.2, 0.3]]
    assert mock_client.embed.call_count == 2
    mock_sleep.assert_called_once_with(20)


@patch("app.rag.voyage_provider.time.sleep")
@patch("app.rag.voyage_provider.voyageai.Client")
def test_embed_documents_fails_after_max_retries(
    mock_client_class,
    mock_sleep,
    voyage_config,
):
    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_client.embed.side_effect = voyageai.error.RateLimitError(
        message="Rate limit exceeded",
        http_status=429,
    )

    provider = VoyageEmbeddingProvider(voyage_config)

    with pytest.raises(voyageai.error.RateLimitError):
        provider.embed_documents(["Test document"])

    assert mock_client.embed.call_count == 4
    assert mock_sleep.call_count == 3


@patch("app.rag.voyage_provider.time.sleep")
@patch("app.rag.voyage_provider.voyageai.Client")
def test_embed_query_retries_after_rate_limit(
    mock_client_class,
    mock_sleep,
    voyage_config,
):
    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_client.embed.side_effect = [
        voyageai.error.RateLimitError(
            message="Rate limit exceeded",
            http_status=429,
        ),
        Mock(embeddings=[[0.1, 0.2, 0.3]]),
    ]

    provider = VoyageEmbeddingProvider(voyage_config)

    result = provider.embed_query("How does authentication work?")

    assert result == [0.1, 0.2, 0.3]
    assert mock_client.embed.call_count == 2
    mock_sleep.assert_called_once_with(20)    