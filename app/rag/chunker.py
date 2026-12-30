from dataclasses import dataclass

import tiktoken

from app.rag.document_loader import Document

# Each chunk is 500 tokens, with 75 tokens overlap between chunk.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 75


@dataclass
class DocumentChunk:
    """A chunk of a source document used for RAG."""
    content: str
    repository: str
    file_path: str
    chunk_index: int


"""Split documents into token-based chunks with overlap."""
def chunk_documents(documents: list[Document]) -> list[DocumentChunk]:

    encoding = tiktoken.get_encoding("cl100k_base")

    chunks = []

    for document in documents:
        tokens = encoding.encode(document.content)

        start = 0
        chunk_index = 0

        while start < len(tokens):
            end = min(start + CHUNK_SIZE, len(tokens))

            # Select exactly the token ranges we want.
            chunk_tokens = tokens[start:end]
            # Decode each range back into text, that can then send to embedding.
            chunk_content = encoding.decode(chunk_tokens)

            chunks.append(
                DocumentChunk(
                    content=chunk_content,
                    repository=document.repository,
                    file_path=document.file_path,
                    chunk_index=chunk_index,
                )
            )

            chunk_index += 1
            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks