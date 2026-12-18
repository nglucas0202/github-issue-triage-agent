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
