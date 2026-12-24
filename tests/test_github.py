import pytest
import requests
import base64
from unittest.mock import Mock, patch
from app.integrations.github import parse_issue_url, get_issue, get_repository_readme, get_issue_comments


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



@patch("app.integrations.github.requests.get")
def test_get_repository_readme(mock_get):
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

    result = get_repository_readme("owner", "repo")

    assert result == readme_content

    mock_get.assert_called_once_with(
        "https://api.github.com/repos/owner/repo/readme",
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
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