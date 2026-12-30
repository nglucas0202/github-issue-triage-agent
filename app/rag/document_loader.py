import logging

from app.integrations.github import (
    get_repository_file_content,
    get_repository_markdown_files,
)

from dataclasses import dataclass

"""A source document used by the RAG pipeline."""
@dataclass
class Document:
    content: str
    repository: str
    file_path: str


logger = logging.getLogger(__name__)

#============================================== document ingestion ==========================================

"""Load README.md and Markdown files under docs/."""
def load_repository_documents(owner: str, repo: str) -> list[Document]:
    
    repository = f"{owner}/{repo}"

    logger.info("Loading documentation from %s", repository)

    file_paths = get_repository_markdown_files(owner, repo)

    documents = []

    for file_path in file_paths:
        content = get_repository_file_content(owner, repo, file_path)

        # Removes whitespace from both ends before checking.
        if not content.strip():
            logger.warning(
                "Skipping empty documentation file: %s",
                file_path,
            )
            continue

        document = Document(
            content=content,
            repository=repository,
            file_path=file_path,
        )

        documents.append(document)

    logger.info(
        "Loaded %d documentation files from %s",
        len(documents),
        repository,
    )

    return documents