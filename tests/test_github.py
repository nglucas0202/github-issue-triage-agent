import pytest
import requests
import base64
from unittest.mock import Mock, patch
from app.integrations.github import parse_issue_url, get_issue, get_repository_readme,\
                                    get_issue_comments, get_repository_default_branch, get_repository_markdown_files,\
                                    get_repository_file_content, _get_github_headers


def test_parse_valid_issue_url():
    url = "https://github.com/microsoft/vscode/issues/123"

    owner, repo, issue_number = parse_issue_url(url)

    assert owner == "microsoft"
    assert repo == "vscode"
    assert issue_number == 123


def test_parse_issue_url_with_trailing_slash():
    url = "https://github.com/microsoft/vscode/issues/123/"

    owner, repo, issue_number = parse_issue_url(url)

    assert owner == "microsoft"
    assert repo == "vscode"
    assert issue_number == 123


def test_reject_invalid_github_url():
    url = "https://example.com/issues/123"

    with pytest.raises(ValueError):
        parse_issue_url(url)


def test_reject_invalid_issue_path():
    url = "https://github.com/microsoft/vscode/pull/123"

    with pytest.raises(ValueError):
        parse_issue_url(url)


@patch("app.integrations.github.requests.get")
def test_get_issue(mock_get):
    # Simulate a GitHub API response.
    mock_response = Mock()

    mock_response.json.return_value = {
        "number": 123,
        "title": "Application crashes on startup",
        "body": "The application crashes when I launch it.",
        "state": "open",
        "html_url": "https://github.com/example/project/issues/123",
        "user": {"login": "testuser"},
        "labels": [{"name": "bug"}, {"name": "high-priority"}],
        "assignees": [{"login": "developer1"}],
        "created_at": "2026-12-14T10:00:00Z",
        "updated_at": "2026-12-14T11:00:00Z",
        "comments": 2,
    }

    mock_get.return_value = mock_response

    # Call our actual function.
    issue = get_issue(
        "https://github.com/example/project/issues/123"
    )

    # Verify the returned data.
    assert issue["number"] == 123
    assert issue["title"] == "Application crashes on startup"
    assert issue["author"] == "testuser"
    assert issue["state"] == "open"
    assert issue["labels"] == ["bug", "high-priority"]
    assert issue["assignees"] == ["developer1"]
    assert issue["comments_count"] == 2

    # Verify that our application called the expected endpoint.
    mock_get.assert_called_once()



@patch("app.integrations.github.requests.get")
def test_get_issue_not_found(mock_get):
    mock_response = Mock()

    mock_response.raise_for_status.side_effect = (
        requests.HTTPError("404 Client Error")
    )

    mock_get.return_value = mock_response

    with pytest.raises(requests.HTTPError):
        get_issue(
            "https://github.com/example/project/issues/999999"
        )


@patch("app.integrations.github.requests.get")
def test_get_issue_timeout(mock_get):
    mock_get.side_effect = requests.Timeout("Request timed out")

    with pytest.raises(requests.Timeout):
        get_issue(
            "https://github.com/example/project/issues/123"
        )


@patch("app.integrations.github._get_github_headers")
@patch("app.integrations.github.requests.get")
def test_get_repository_readme(mock_get, mock_headers):
    readme_content = "# Test Repository\n\nThis is a test README."

    # convert into bytes
    bytes_content = readme_content.encode("utf-8")
    # encoded into Base64
    base64_content = base64.b64encode(bytes_content)
    # convert into string
    encoded_content = base64_content.decode("utf-8")

    mock_response = Mock()
    mock_response.json.return_value = {
        "content": encoded_content
    }

    mock_get.return_value = mock_response

    mock_headers.return_value = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    result = get_repository_readme("owner", "repo")

    assert result == readme_content

    mock_get.assert_called_once_with(
        "https://api.github.com/repos/owner/repo/readme",
        headers=mock_headers.return_value,
        timeout=15,
    )


@patch("app.integrations.github.requests.get")
def test_get_issue_comments(mock_get):
    mock_response = Mock()
    mock_response.json.return_value = [
        {
            "user": {"login": "alice"},
            "body": "I can reproduce this issue.",
            "created_at": "2025-01-01T12:00:00Z",
            "html_url": "https://github.com/example/project/issues/123#issuecomment-1",
        },
        {
            "user": {"login": "bob"},
            "body": "I submitted a fix.",
            "created_at": "2025-01-02T12:00:00Z",
            "html_url": "https://github.com/example/project/issues/123#issuecomment-2",
        },
    ]
    mock_get.return_value = mock_response

    result = get_issue_comments("example", "project", 123)

    assert len(result) == 2
    assert result[0]["author"] == "alice"
    assert result[0]["body"] == "I can reproduce this issue."
    assert result[1]["author"] == "bob"
    assert result[1]["body"] == "I submitted a fix."

    mock_get.assert_called_once()


@patch("app.integrations.github.requests.get")
def test_get_issue_comments_empty(mock_get):
    mock_response = Mock()
    mock_response.json.return_value = []
    mock_get.return_value = mock_response

    result = get_issue_comments("example", "project", 123)

    assert result == []
    mock_get.assert_called_once()


@patch("app.integrations.github.requests.get")
def test_get_issue_comments_http_error(mock_get):
    mock_response = Mock()
    mock_response.raise_for_status.side_effect = requests.HTTPError(
        "404 Client Error"
    )
    mock_get.return_value = mock_response

    with pytest.raises(requests.HTTPError):
        get_issue_comments("example", "project", 123)

    mock_get.assert_called_once()


""" v0.4.0 """
@patch("app.integrations.github._get_github_headers")
@patch("app.integrations.github.requests.get")
def test_get_repository_default_branch(mock_get, mock_headers):
    mock_response = Mock()
    mock_response.json.return_value = {
        "default_branch": "main"
    }

    mock_get.return_value = mock_response

    mock_headers.return_value = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    branch = get_repository_default_branch(
        "microsoft",
        "vscode",
    )

    assert branch == "main"

    mock_get.assert_called_once_with(
        "https://api.github.com/repos/microsoft/vscode",
        headers=mock_headers.return_value,
        timeout=15,
    )


@patch("app.integrations.github._get_github_headers")
@patch("app.integrations.github.get_repository_default_branch")
@patch("app.integrations.github.requests.get")
def test_get_repository_markdown_files(mock_get, mock_branch, mock_headers):
    mock_branch.return_value = "main"

    mock_response = Mock()
    mock_response.json.return_value = {
        "tree": [
            {"path": "README.md", "type": "blob"},
            {"path": "docs/architecture.md", "type": "blob"},
            {"path": "docs/guides/setup.md", "type": "blob"},
            {"path": "docs/API.MD", "type": "blob"},
            {"path": "app/main.py", "type": "blob"},
            {"path": "CONTRIBUTING.md", "type": "blob"},
            {"path": "docs/images", "type": "tree"},
            {"path": "docs/notes.txt", "type": "blob"},
            {"path": "docs/guides/setup.md", "type": "blob"},
            {"path": "docs/en/guides/setup.md", "type": "blob"},
            {"path": "docs/de/guides/setup.md", "type": "blob"},
            {"path": "docs/ja/index.md", "type": "blob"},
        ]
    }

    mock_get.return_value = mock_response

    mock_headers.return_value = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    files = get_repository_markdown_files(
        "microsoft",
        "vscode",
    )

    assert files == [
        "README.md",
        "docs/architecture.md",
        "docs/guides/setup.md",
        "docs/API.MD",
        "docs/guides/setup.md",
        "docs/en/guides/setup.md",
    ]

    mock_branch.assert_called_once_with("microsoft", "vscode")

    mock_get.assert_called_once_with(
        "https://api.github.com/repos/microsoft/vscode/git/trees/main",
        headers=mock_headers.return_value,
        params={"recursive": "1"},
        timeout=15,
    )




@patch("app.integrations.github._get_github_headers")
@patch("app.integrations.github.requests.get")
def test_get_repository_file_content(mock_get, mock_headers):
    original_content = "# Architecture\n\nThis is a test document."
    encoded_content = base64.b64encode(
        original_content.encode("utf-8")
    ).decode("utf-8")

    mock_response = Mock()
    mock_response.json.return_value = {
        "encoding": "base64",
        "content": encoded_content,
    }

    mock_get.return_value = mock_response

    mock_headers.return_value = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    content = get_repository_file_content(
        "microsoft",
        "vscode",
        "docs/architecture.md",
    )

    assert content == original_content

    mock_get.assert_called_once_with(
        "https://api.github.com/repos/microsoft/vscode/contents/docs/architecture.md",
        headers=mock_headers.return_value,
        timeout=30,
    )


@patch("app.integrations.github.requests.get")
def test_get_repository_file_content_unsupported_encoding(mock_get):
    mock_response = Mock()
    mock_response.json.return_value = {
        "encoding": "none",
        "content": "",
    }

    mock_get.return_value = mock_response

    with pytest.raises(
        ValueError,
        match="Unsupported file encoding",
    ):
        get_repository_file_content(
            "microsoft",
            "vscode",
            "docs/architecture.md",
        )


@patch.dict("os.environ", {"GITHUB_TOKEN": "test-token"})
def test_get_github_headers_with_token():
    headers = _get_github_headers()

    assert headers["Authorization"] == "Bearer test-token"
    assert headers["Accept"] == "application/vnd.github+json"


@patch.dict("os.environ", {}, clear=True)
def test_get_github_headers_without_token():
    headers = _get_github_headers()

    assert "Authorization" not in headers
    assert headers["Accept"] == "application/vnd.github+json"