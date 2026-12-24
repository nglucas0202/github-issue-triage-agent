from unittest.mock import Mock, patch

import pytest

from app.agent.tools import execute_tool


def test_execute_get_issue():
    expected_issue = {
        "number": 123,
        "title": "Application crashes on startup",
        "state": "open",
    }
    test_issue_url = "https://github.com/example/project/issues/123"

    mock_get_issue = Mock(return_value=expected_issue)

    with patch.dict(
        "app.agent.tools.TOOL_FUNCTIONS",
        {"get_issue": mock_get_issue},
    ):
        
        result = execute_tool(
            "get_issue",
            {
                "issue_url": test_issue_url
            },
        )

        assert result == expected_issue

        mock_get_issue.assert_called_once_with(test_issue_url)


def test_execute_unknown_tool():
    with pytest.raises(ValueError, match="Unknown tool"):
        execute_tool("delete_repository", {})


def test_execute_get_issue_missing_url():
    with pytest.raises(ValueError, match="valid issue_url"):
        execute_tool("get_issue", {})


def test_execute_get_issue_invalid_url_type():
    with pytest.raises(ValueError, match="valid issue_url"):
        execute_tool("get_issue", {"issue_url": 123})


def test_execute_get_issue_unexpected_argument():
    with pytest.raises(ValueError, match="Unexpected arguments"):
        execute_tool(
            "get_issue",
            {
                "issue_url": "https://github.com/example/project/issues/123",
                "extra": "unexpected",
            },
        )


def test_execute_get_repository_readme():
    expected_readme = "# Test Repository\n\nExample documentation."
        
    test_owner = "test-owner"
    test_repo = "test-repo"

    mock_repository_readme = Mock(return_value=expected_readme)

    with patch.dict(
        "app.agent.tools.TOOL_FUNCTIONS",
        {"get_repository_readme": mock_repository_readme},
    ):
        
        result = execute_tool(
            "get_repository_readme",
            {
                "owner": test_owner,
                "repo": test_repo
            },
        )

        assert result == expected_readme

        mock_repository_readme.assert_called_once_with(test_owner, test_repo)


def test_execute_get_repository_readme_missing_owner():
    with pytest.raises(ValueError, match="A valid repository owner is required."):
        execute_tool("get_repository_readme", { "repo": "test_repo"})


def test_execute_get_repository_readme_missing_repo():
    with pytest.raises(ValueError, match="A valid repository name is required."):
        execute_tool("get_repository_readme", { "owner": "test_owner"})


def test_execute_get_repository_readme_unexpected_argument():
    with pytest.raises(ValueError, match="Unexpected arguments"):
        execute_tool(
            "get_repository_readme",
            {
                "owner": "test_owner",
                "repo": "test_repo",
                "extra": "unexpected",
            },
        )


def test_execute_get_issue_comments():
    expected_comments = [
        {
            "author": "alice",
            "body": "I can reproduce this issue.",
            "created_at": "2025-01-01T12:00:00Z",
            "url": "https://github.com/example/project/issues/123#issuecomment-1",
        }
    ]
        
    test_owner = "example"
    test_repo = "project"
    issue_number = 123

    mock_issue_comments = Mock(return_value=expected_comments)

    with patch.dict(
        "app.agent.tools.TOOL_FUNCTIONS",
        {"get_issue_comments": mock_issue_comments},
    ):

        result = execute_tool(
            "get_issue_comments",
            {
                "owner": test_owner,
                "repo": test_repo,
                "issue_number": issue_number,
            },
        )

    assert len(result) == 1
    assert result[0]["author"] == "alice"
    assert result[0]["body"] == "I can reproduce this issue."


def test_execute_get_issue_comments_missing_owner():
    with pytest.raises(ValueError, match="valid repository owner"):
        execute_tool(
            "get_issue_comments",
            {
                "owner": "",
                "repo": "project",
                "issue_number": 123,
            },
        )    


def test_execute_get_issue_comments_invalid_issue_number():
    with pytest.raises(ValueError, match="valid issue number"):
        execute_tool(
            "get_issue_comments",
            {
                "owner": "example",
                "repo": "project",
                "issue_number": True,
            },
        )


def test_execute_get_issue_comments_unexpected_arguments():
    with pytest.raises(ValueError, match="Unexpected arguments"):
        execute_tool(
            "get_issue_comments",
            {
                "owner": "example",
                "repo": "project",
                "issue_number": 123,
                "extra": "unexpected",
            },
        )