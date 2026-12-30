import pytest

from app.rag.chunker import DocumentChunk
from app.rag.vector_store import ChromaVectorStore, build_collection_name


@pytest.fixture
def vector_store(tmp_path):
    return ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="test_collection",
    )


@pytest.fixture
def sample_chunks():
    return [
        DocumentChunk(
            content="JWT authentication uses access tokens.",
            repository="owner/repo",
            file_path="docs/auth.md",
            chunk_index=0,
        ),
        DocumentChunk(
            content="Refresh tokens allow users to renew sessions.",
            repository="owner/repo",
            file_path="docs/auth.md",
            chunk_index=1,
        ),
    ]


@pytest.fixture
def sample_embeddings():
    return [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]


def test_add_chunks(vector_store, sample_chunks, sample_embeddings):
    vector_store.add_chunks(sample_chunks, sample_embeddings)

    assert vector_store.collection.count() == 2


def test_search_returns_matching_chunks(
    vector_store,
    sample_chunks,
    sample_embeddings,
):
    vector_store.add_chunks(sample_chunks, sample_embeddings)

    results = vector_store.search(
        query_embedding=[0.1, 0.2, 0.3],
        n_results=2,
    )

    assert len(results["ids"][0]) == 2
    assert results["documents"][0][0] == sample_chunks[0].content
    assert results["metadatas"][0][0]["repository"] == "owner/repo"


def test_add_chunks_empty_input(vector_store):
    vector_store.add_chunks([], [])

    assert vector_store.collection.count() == 0


def test_add_chunks_mismatched_counts(
    vector_store,
    sample_chunks,
):
    with pytest.raises(ValueError, match="number of chunks"):
        vector_store.add_chunks(
            sample_chunks,
            [[0.1, 0.2, 0.3]],
        )


def test_search_empty_collection(vector_store):
    results = vector_store.search(
        query_embedding=[0.1, 0.2, 0.3],
    )

    assert results["ids"] == [[]]
    assert results["documents"] == [[]]
    assert results["metadatas"] == [[]]


def test_search_invalid_n_results(vector_store):
    with pytest.raises(ValueError, match="n_results must be positive"):
        vector_store.search(
            query_embedding=[0.1, 0.2, 0.3],
            n_results=0,
        )


def test_persistent_storage(tmp_path, sample_chunks, sample_embeddings):
    persist_directory = str(tmp_path / "persistent_chroma")

    first_store = ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name="persistent_test",
    )

    first_store.add_chunks(sample_chunks, sample_embeddings)

    second_store = ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name="persistent_test",
    )

    assert second_store.collection.count() == 2


def test_build_voyage_collection_name():
    result = build_collection_name(
        "voyage",
        "voyage-4-lite",
    )

    assert result == "github_docs_voyage_voyage_4_lite"


def test_build_jina_collection_name():
    result = build_collection_name(
        "jina",
        "jina-embeddings-v5-text-small",
    )

    assert result == (
        "github_docs_jina_jina_embeddings_v5_text_small"
    )


def test_delete_repository(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path),
        collection_name="test_delete_repository",
    )

    chunks = [
        DocumentChunk(
            content="Document A",
            repository="owner/repo-a",
            file_path="README.md",
            chunk_index=0,
        ),
        DocumentChunk(
            content="Document B",
            repository="owner/repo-b",
            file_path="README.md",
            chunk_index=0,
        ),
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    store.add_chunks(chunks, embeddings)

    assert store.collection.count() == 2

    store.delete_repository("owner/repo-a")

    assert store.collection.count() == 1

    results = store.search(
        query_embedding=[0.4, 0.5, 0.6],
        n_results=5,
    )

    assert results["documents"][0] == ["Document B"]


def test_search_filters_by_repository(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path),
        collection_name="test_repository_filter",
    )

    chunks = [
        DocumentChunk(
            content="Python documentation",
            repository="owner/repo-a",
            file_path="README.md",
            chunk_index=0,
        ),
        DocumentChunk(
            content="Java documentation",
            repository="owner/repo-b",
            file_path="README.md",
            chunk_index=0,
        ),
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.9, 0.8, 0.7],
    ]

    store.add_chunks(chunks, embeddings)

    results = store.search(
        query_embedding=[0.1, 0.2, 0.3],
        n_results=5,
        repository="owner/repo-b",
    )

    assert results["documents"][0] == ["Java documentation"]
    assert results["metadatas"][0][0]["repository"] == "owner/repo-b"    


def test_search_without_repository_filter(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path),
        collection_name="test_global_search",
    )

    chunks = [
        DocumentChunk(
            content="Python documentation",
            repository="owner/repo-a",
            file_path="README.md",
            chunk_index=0,
        ),
        DocumentChunk(
            content="Java documentation",
            repository="owner/repo-b",
            file_path="README.md",
            chunk_index=0,
        ),
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.9, 0.8, 0.7],
    ]

    store.add_chunks(chunks, embeddings)

    results = store.search(
        query_embedding=[0.1, 0.2, 0.3],
        n_results=5,
    )

    assert len(results["documents"][0]) == 2    