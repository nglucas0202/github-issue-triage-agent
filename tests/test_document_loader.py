from unittest.mock import patch

from app.rag.document_loader import (
    Document,
    load_repository_documents,
)


@patch("app.rag.document_loader.get_repository_file_content")
@patch("app.rag.document_loader.get_repository_markdown_files")
def test_load_repository_documents(mock_get_files, mock_get_content):
    mock_get_files.return_value = [
        "README.md",
        "docs/architecture.md",
    ]

    # The first call return "# Project README", second call return "# Architecture".
    mock_get_content.side_effect = [
        "# Project README",
        "# Architecture",
    ]

    documents = load_repository_documents(
        "microsoft",
        "vscode",
    )

    assert len(documents) == 2

    assert documents[0] == Document(
        content="# Project README",
        repository="microsoft/vscode",
        file_path="README.md",
    )

    assert documents[1] == Document(
        content="# Architecture",
        repository="microsoft/vscode",
        file_path="docs/architecture.md",
    )

    mock_get_files.assert_called_once_with(
        "microsoft",
        "vscode",
    )

    assert mock_get_content.call_count == 2


@patch("app.rag.document_loader.get_repository_file_content")
@patch("app.rag.document_loader.get_repository_markdown_files")
def test_load_repository_documents_skips_empty_files(mock_get_files, mock_get_content):

    mock_get_files.return_value = [
        "README.md",
        "docs/architecture.md",
        "docs/empty.md",
    ]

    mock_get_content.side_effect = [
        "# Project README",
        "   \n  ",
        "",
    ]

    documents = load_repository_documents(
        "microsoft",
        "vscode",
    )

    assert len(documents) == 1

    assert documents[0].file_path == "README.md"
    assert documents[0].content == "# Project README"

    assert mock_get_content.call_count == 3    