from unittest.mock import patch

import pytest

from app.rag.retriever import Retriever


@patch("app.rag.retriever.create_vector_store")
@patch("app.rag.retriever.create_embedding_provider")
def test_retrieve(mock_embedding_factory, mock_vector_store_factory):
    mock_embedding_provider = mock_embedding_factory.return_value
    mock_embedding_provider.embed_query.return_value = [0.1, 0.2, 0.3]

    mock_vector_store = mock_vector_store_factory.return_value
    expected_results = {
        "documents": [["Relevant documentation"]],
        "metadatas": [[{"repository": "owner/repo"}]],
        "distances": [[0.15]],
    }
    mock_vector_store.search.return_value = expected_results

    retriever = Retriever()

    results = retriever.retrieve(
        query="How does authentication work?",
        repository="owner/repo",
        n_results=3,
    )

    assert results == expected_results

    mock_embedding_provider.embed_query.assert_called_once_with(
        "How does authentication work?"
    )

    mock_vector_store.search.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        n_results=3,
        repository="owner/repo",
    )


@patch("app.rag.retriever.create_vector_store")
@patch("app.rag.retriever.create_embedding_provider")
def test_retrieve_rejects_empty_query(
    mock_embedding_factory,
    mock_vector_store_factory,
):
    retriever = Retriever()

    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.retrieve("   ")

    mock_embedding_factory.return_value.embed_query.assert_not_called()
    mock_vector_store_factory.return_value.search.assert_not_called()