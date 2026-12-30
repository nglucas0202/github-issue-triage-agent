import pytest

from unittest.mock import patch

from app.rag.document_loader import Document
from app.rag.chunker import DocumentChunk
from app.rag.ingestion import ingest_repository, EMBEDDING_BATCH_SIZE, VECTOR_STORE_BATCH_SIZE


@patch("app.rag.ingestion.create_vector_store")
@patch("app.rag.ingestion.create_embedding_provider")
@patch("app.rag.ingestion.chunk_documents")
@patch("app.rag.ingestion.load_repository_documents")
def test_ingest_repository(
    mock_load,
    mock_chunk,
    mock_embedding_factory,
    mock_vector_store_factory,
):
    documents = [
        Document(
            content="Repository documentation",
            repository="owner/repo",
            file_path="README.md",
        )
    ]

    chunks = [
        DocumentChunk(
            content="Repository documentation",
            repository="owner/repo",
            file_path="README.md",
            chunk_index=0,
        )
    ]

    embeddings = [[0.1, 0.2, 0.3]]

    mock_load.return_value = documents
    mock_chunk.return_value = chunks

    mock_embedding_provider = mock_embedding_factory.return_value
    mock_embedding_provider.embed_documents.return_value = embeddings

    mock_vector_store = mock_vector_store_factory.return_value

    result = ingest_repository("owner", "repo")

    assert result == 1
    mock_load.assert_called_once_with("owner", "repo")
    mock_chunk.assert_called_once_with(documents)
    mock_embedding_provider.embed_documents.assert_called_once_with(
        ["Repository documentation"]
    )
    mock_vector_store.add_chunks.assert_called_once_with(chunks, embeddings)


@patch("app.rag.ingestion.load_repository_documents")
def test_ingest_repository_without_documents(mock_load):
    mock_load.return_value = []

    result = ingest_repository("owner", "repo")

    assert result == 0


@patch("app.rag.ingestion.create_vector_store")
@patch("app.rag.ingestion.create_embedding_provider")
@patch("app.rag.ingestion.chunk_documents")
@patch("app.rag.ingestion.load_repository_documents")
def test_ingest_repository_batches(
    mock_load,
    mock_chunk,
    mock_embedding_factory,
    mock_vector_store_factory,
):
    documents = [
        Document(
            content="Repository documentation",
            repository="owner/repo",
            file_path="README.md",
        )
    ]

    chunks = [
        DocumentChunk(
            content=f"Chunk {i}",
            repository="owner/repo",
            file_path="README.md",
            chunk_index=i,
        )
        for i in range(EMBEDDING_BATCH_SIZE * 2 + 5)
    ]

    mock_load.return_value = documents
    mock_chunk.return_value = chunks

    mock_embedding_factory.return_value.embed_documents.side_effect = (
        lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    )

    mock_vector_store = mock_vector_store_factory.return_value

    result = ingest_repository("owner", "repo")

    assert result == len(chunks)

    assert mock_embedding_factory.return_value.embed_documents.call_count == 3
    assert mock_vector_store.add_chunks.call_count == 1

    #stored_batch_sizes = [
    #    len(call.args[0])
    #    for call in mock_vector_store.add_chunks.call_args_list
    #]
    #assert stored_batch_sizes == [16, 16, 5]

    stored_batch_sizes = len(mock_vector_store.add_chunks.call_args_list[0].args[0])
    assert stored_batch_sizes == 16+16+5


@patch("app.rag.ingestion.create_vector_store")
@patch("app.rag.ingestion.load_repository_documents")
def test_ingest_repository_without_documents_clears_existing_index(
    mock_load,
    mock_vector_store_factory,
):
    mock_load.return_value = []

    mock_vector_store = mock_vector_store_factory.return_value

    # Simulate an existing repository index.
    mock_vector_store.collection.count.return_value = 3

    result = ingest_repository("owner", "repo")

    assert result == 0
    mock_vector_store.delete_repository.assert_called_once_with("owner/repo")


@patch("app.rag.ingestion.create_vector_store")
@patch("app.rag.ingestion.create_embedding_provider")
@patch("app.rag.ingestion.chunk_documents")
@patch("app.rag.ingestion.load_repository_documents")
def test_ingest_repository_embedding_failure(
    mock_load,
    mock_chunk,
    mock_embedding_factory,
    mock_vector_store_factory,
):
    documents = [
        Document(
            content="Repository documentation",
            repository="owner/repo",
            file_path="README.md",
        )
    ]

    chunks = [
        DocumentChunk(
            content="Repository documentation",
            repository="owner/repo",
            file_path="README.md",
            chunk_index=0,
        )
    ]

    mock_load.return_value = documents
    mock_chunk.return_value = chunks

    mock_embedding_factory.return_value.embed_documents.side_effect = (
        RuntimeError("Embedding API unavailable")
    )

    mock_vector_store = mock_vector_store_factory.return_value

    with pytest.raises(RuntimeError, match="Embedding API unavailable"):
        ingest_repository("owner", "repo")

    mock_vector_store.delete_repository.assert_not_called()
    mock_vector_store.add_chunks.assert_not_called()


@patch("app.rag.ingestion.create_vector_store")
@patch("app.rag.ingestion.create_embedding_provider")
@patch("app.rag.ingestion.chunk_documents")
@patch("app.rag.ingestion.load_repository_documents")
def test_ingest_repository_deletes_old_index_after_embedding(
    mock_load,
    mock_chunk,
    mock_embedding_factory,
    mock_vector_store_factory,
):
    documents = [
        Document(
            content="Repository documentation",
            repository="owner/repo",
            file_path="README.md",
        )
    ]

    chunks = [
        DocumentChunk(
            content=f"Chunk {i}",
            repository="owner/repo",
            file_path="README.md",
            chunk_index=i,
        )
        for i in range(EMBEDDING_BATCH_SIZE * 2 + 5)
    ]

    mock_load.return_value = documents
    mock_chunk.return_value = chunks

    mock_embedding_factory.return_value.embed_documents.side_effect = (
        lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    )

    mock_vector_store = mock_vector_store_factory.return_value

    events = []

    mock_embedding_factory.return_value.embed_documents.side_effect = (
        lambda texts: (
            events.append("embed"),
            [[0.1, 0.2, 0.3] for _ in texts],
        )[1]
    )

    mock_vector_store.delete_repository.side_effect = (
        lambda repository: events.append("delete")
    )

    mock_vector_store.add_chunks.side_effect = (
        lambda chunks, embeddings: events.append("store")
    )

    result = ingest_repository("owner", "repo")
    assert result == EMBEDDING_BATCH_SIZE * 2 + 5
    assert events == ["embed", "embed", "embed", "delete", "store"]


@patch("app.rag.ingestion.create_vector_store")
@patch("app.rag.ingestion.create_embedding_provider")
@patch("app.rag.ingestion.chunk_documents")
@patch("app.rag.ingestion.load_repository_documents")
def test_ingest_repository_uses_separate_storage_batches(
    mock_load,
    mock_chunk,
    mock_embedding_factory,
    mock_vector_store_factory,
):
    documents = [
        Document(
            content="Repository documentation",
            repository="owner/repo",
            file_path="README.md",
        )
    ]

    chunks = [
        DocumentChunk(
            content=f"Chunk {i}",
            repository="owner/repo",
            file_path="README.md",
            chunk_index=i,
        )
        for i in range(VECTOR_STORE_BATCH_SIZE * 2 + 5)
    ]

    mock_load.return_value = documents
    mock_chunk.return_value = chunks

    mock_embedding_factory.return_value.embed_documents.side_effect = (
        lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    )

    mock_vector_store = mock_vector_store_factory.return_value

    result = ingest_repository("owner", "repo")

    assert result == len(chunks)

    stored_batch_sizes = [
        len(call.args[0])
        for call in mock_vector_store.add_chunks.call_args_list
    ]

    assert stored_batch_sizes == [100, 100, 5]

    assert (
        mock_embedding_factory.return_value.embed_documents.call_count
        == 13
    )


@patch("app.rag.ingestion.create_vector_store")
@patch("app.rag.ingestion.create_embedding_provider")
@patch("app.rag.ingestion.chunk_documents")
@patch("app.rag.ingestion.load_repository_documents")
def test_ingest_repository_embedding_count_mismatch(
    mock_load,
    mock_chunk,
    mock_embedding_factory,
    mock_vector_store_factory,
):
    documents = [
        Document(
            content="Repository documentation",
            repository="owner/repo",
            file_path="README.md",
        )
    ]

    chunks = [
        DocumentChunk(
            content="Chunk 1",
            repository="owner/repo",
            file_path="README.md",
            chunk_index=0,
        ),
        DocumentChunk(
            content="Chunk 2",
            repository="owner/repo",
            file_path="README.md",
            chunk_index=1,
        ),
    ]

    mock_load.return_value = documents
    mock_chunk.return_value = chunks

    # Two inputs, but only one embedding returned.
    mock_embedding_factory.return_value.embed_documents.return_value = [
        [0.1, 0.2, 0.3]
    ]

    mock_vector_store = mock_vector_store_factory.return_value

    with pytest.raises(
        ValueError,
        match="number of embeddings must match",
    ):
        ingest_repository("owner", "repo")

    mock_vector_store.delete_repository.assert_not_called()
    mock_vector_store.add_chunks.assert_not_called()


@patch("app.rag.ingestion.logger")
@patch("app.rag.ingestion.create_vector_store")
@patch("app.rag.ingestion.create_embedding_provider")
@patch("app.rag.ingestion.chunk_documents")
@patch("app.rag.ingestion.load_repository_documents")
def test_ingest_repository_logs_summary(
    mock_load,
    mock_chunk,
    mock_embedding_factory,
    mock_vector_store_factory,
    mock_logger,
):
    documents = [
        Document(
            content="Repository documentation",
            repository="owner/repo",
            file_path="README.md",
        )
    ]

    chunks = [
        DocumentChunk(
            content=f"Chunk {i}",
            repository="owner/repo",
            file_path="README.md",
            chunk_index=i,
        )
        for i in range(3)
    ]

    mock_load.return_value = documents
    mock_chunk.return_value = chunks

    mock_embedding_factory.return_value.embed_documents.side_effect = (
        lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    )

    result = ingest_repository("owner", "repo")

    assert result == 3

    summary_call = mock_logger.info.call_args_list[-1]

    assert "Ingestion completed for %s" in summary_call.args[0]
    assert summary_call.args[1:] == ("owner/repo", 1, 3, 1, 1)    