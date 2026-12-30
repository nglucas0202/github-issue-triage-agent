import tiktoken

from app.rag.chunker import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    chunk_documents,
)
from app.rag.document_loader import Document


encoding = tiktoken.get_encoding("cl100k_base")


def create_document(content: str) -> Document:
    return Document(
        content=content,
        repository="owner/repo",
        file_path="docs/guide.md",
    )


def test_short_document_produces_one_chunk():
    document = create_document("Short documentation.")

    chunks = chunk_documents([document])

    assert len(chunks) == 1
    assert chunks[0].content == document.content
    assert chunks[0].chunk_index == 0


def test_long_document_produces_multiple_chunks():
    content = "authentication " * 1000
    document = create_document(content)

    chunks = chunk_documents([document])

    assert len(chunks) > 1


def test_chunk_size_does_not_exceed_limit():
    content = "authentication " * 1000
    document = create_document(content)

    chunks = chunk_documents([document])

    for chunk in chunks:
        token_count = len(encoding.encode(chunk.content))
        assert token_count <= CHUNK_SIZE


def test_consecutive_chunks_have_expected_overlap():
    content = "authentication " * 1000
    document = create_document(content)

    chunks = chunk_documents([document])

    first_tokens = encoding.encode(chunks[0].content)
    second_tokens = encoding.encode(chunks[1].content)

    expected_overlap = first_tokens[-CHUNK_OVERLAP:]

    assert second_tokens[:CHUNK_OVERLAP] == expected_overlap


def test_chunk_metadata_is_preserved():
    document = create_document("authentication " * 1000)

    chunks = chunk_documents([document])

    for index, chunk in enumerate(chunks):
        assert chunk.repository == "owner/repo"
        assert chunk.file_path == "docs/guide.md"
        assert chunk.chunk_index == index