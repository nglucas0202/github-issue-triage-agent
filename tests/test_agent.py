from unittest.mock import Mock, patch
import pytest
from app.agent.triage import IssueTriageAgent
from app.llm.base import LLMProvider
import requests
import json

@patch("app.agent.triage.execute_tool")
def test_agent_analyze_issue(mock_execute_tool):

    test_issue_url = "https://github.com/example/project/issues/123"

    # Simulate the result returned by the GitHub tool.
    mock_execute_tool.return_value = {
        "number": 123,
        "title": "Application crashes on startup",
        "body": "The application crashes when I launch it.",
        "state": "open",
        "url": test_issue_url,
        "author": "testuser",
        "labels": ["bug", "high-priority"],
    }

    # Simulate the LLM requesting get_issue().
    tool_call = Mock()
    tool_call.id = "call_123"
    tool_call.function.name = "get_issue"
    tool_call.function.arguments = (
        '{"issue_url": "' + test_issue_url + '"}'
    )

    first_response = Mock()
    first_response.tool_calls = [tool_call]
    first_response.model_dump.return_value = {
        "role": "assistant",
        "content": None,
        "tool_calls": [],
    }

    # Simulate the LLM's final analysis.
    second_response = Mock()
    second_response.tool_calls = None
    second_response.content = (
        "The issue describes an application startup crash. "
        "More information is needed to identify the root cause."
    )
    second_response.model_dump.return_value = {
        "role": "assistant",
        "content": second_response.content,
    }

    # Simulate the LLM provider.
    mock_llm_provider = Mock(spec=LLMProvider)
    mock_llm_provider.chat.side_effect = [
        first_response,
        second_response,
    ]

    agent = IssueTriageAgent(mock_llm_provider)

    analysis = agent.analyze_issue(test_issue_url)

    # Verify the final analysis.
    assert "startup crash" in analysis

    # Verify the tool was executed with the correct arguments.
    mock_execute_tool.assert_called_once_with(
        "get_issue",
        {"issue_url": test_issue_url},
    )

    # Verify the LLM was called twice.
    assert mock_llm_provider.chat.call_count == 2

    # Verify the second LLM request includes the tool result with the associated id
    second_call_messages = (
        # Use kwargs for the name argument
        mock_llm_provider.chat.call_args_list[1].kwargs["messages"]
    )

    # The second LLM call should include the previous tool result
    # The last message [-1] is the second_response (see triage.py, message is a mutable object) 
    tool_message = second_call_messages[-2]

    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_123"


@patch("app.agent.triage.execute_tool")
def test_agent_max_tool_rounds(mock_execute_tool):

    mock_execute_tool.return_value = {
        "number": 123,
        "title": "Test issue",
    }

    # Simulate the LLM requesting a tool every time.
    tool_call = Mock()
    tool_call.id = "call_123"
    tool_call.function.name = "get_issue"
    tool_call.function.arguments = (
        '{"issue_url": "https://github.com/example/project/issues/123"}'
    )

    tool_response = Mock()
    tool_response.tool_calls = [tool_call]
    tool_response.model_dump.return_value = {
        "role": "assistant",
        "content": None,
        "tool_calls": [],
    }

    mock_llm_provider = Mock(spec=LLMProvider)

    mock_llm_provider.chat.return_value = tool_response

    agent = IssueTriageAgent(mock_llm_provider)

    with pytest.raises(RuntimeError, match="maximum"):
        agent.analyze_issue(
            "https://github.com/example/project/issues/123"
        )

    assert mock_llm_provider.chat.call_count == 5
    assert mock_execute_tool.call_count == 5

    """
    call_messages = (
        mock_llm_provider.chat.call_args_list[mock_llm_provider.chat.call_count-1].kwargs["messages"]
    )
    print()
    for i in range(len(call_messages)):
        print(call_messages[i])
    print()
    """

@patch("app.agent.triage.execute_tool")
def test_agent_handles_tool_error(mock_execute_tool):

    # Raises the ValueError exception on every call
    mock_execute_tool.side_effect = ValueError(
        "The provided GitHub URL is invalid."
    )

    # Simulate the LLM requesting get_issue().
    tool_call = Mock()
    tool_call.id = "call_error"
    tool_call.function.name = "get_issue"
    tool_call.function.arguments = (
        '{"issue_url": "https://github.com/example/project/issues/123"}'
    )

    first_response = Mock()
    first_response.tool_calls = [tool_call]
    first_response.model_dump.return_value = {
        "role": "assistant",
        "content": None,
        "tool_calls": [],
    }

    # Simulate the LLM responding after receiving the error.
    second_response = Mock()
    second_response.tool_calls = None
    second_response.content = (
        "I could not retrieve the issue because the GitHub URL is invalid."
    )
    second_response.model_dump.return_value = {
        "role": "assistant",
        "content": second_response.content,
    }

    mock_llm_provider = Mock(spec=LLMProvider)
    mock_llm_provider.chat.side_effect = [
        first_response,
        second_response,
    ]

    agent = IssueTriageAgent(mock_llm_provider)

    analysis = agent.analyze_issue(
        "https://github.com/example/project/issues/123"
    )

    # Verify the agent returns the LLM's response.
    assert "URL is invalid" in analysis

    # Verify the tool was attempted.
    mock_execute_tool.assert_called_once()

    # Verify the error was sent back as a tool message.
    second_call_messages = (
        mock_llm_provider.chat.call_args_list[1].kwargs["messages"]
    )

    error_message = second_call_messages[-2]

    assert error_message["role"] == "tool"
    assert error_message["tool_call_id"] == "call_error"
    error_content = json.loads(error_message["content"])

    assert error_content["error"]["type"] == "ValueError"
    assert "GitHub URL is invalid" in error_content["error"]["message"]    


@patch("app.agent.triage.execute_tool")
def test_agent_handles_github_api_error(mock_execute_tool):

    mock_execute_tool.side_effect = requests.HTTPError(
        "404 Client Error: Not Found"
    )

    # Simulate the LLM requesting get_issue().
    tool_call = Mock()
    tool_call.id = "call_github_error"
    tool_call.function.name = "get_issue"
    tool_call.function.arguments = (
        '{"issue_url": "https://github.com/example/project/issues/123"}'
    )

    first_response = Mock()
    first_response.tool_calls = [tool_call]
    first_response.model_dump.return_value = {
        "role": "assistant",
        "content": None,
        "tool_calls": [],
    }

    # Simulate the LLM responding after receiving the error.
    second_response = Mock()
    second_response.tool_calls = None
    second_response.content = (
        "The requested GitHub issue could not be found."
    )
    second_response.model_dump.return_value = {
        "role": "assistant",
        "content": second_response.content,
    }

    mock_llm_provider = Mock(spec=LLMProvider)
    mock_llm_provider.chat.side_effect = [
        first_response,
        second_response,
    ]

    agent = IssueTriageAgent(mock_llm_provider)

    analysis = agent.analyze_issue(
        "https://github.com/example/project/issues/123"
    )

    assert "could not be found" in analysis

    # Verify the error was sent back to the LLM.
    second_call_messages = (
        mock_llm_provider.chat.call_args_list[1].kwargs["messages"]
    )

    error_message = second_call_messages[-2]

    assert error_message["role"] == "tool"
    assert error_message["tool_call_id"] == "call_github_error"
    error_content = json.loads(error_message["content"])

    assert error_content["error"]["type"] == "HTTPError"
    assert "404 Client Error" in error_content["error"]["message"]    


def test_agent_includes_tool_error_instruction():

    # Simulate a final LLM response without requesting tools.
    final_response = Mock()
    final_response.tool_calls = None
    final_response.content = "Issue analysis completed."
    final_response.model_dump.return_value = {
        "role": "assistant",
        "content": "Issue analysis completed.",
    }

    mock_llm_provider = Mock(spec=LLMProvider)
    mock_llm_provider.chat.return_value = final_response

    agent = IssueTriageAgent(mock_llm_provider)

    agent.analyze_issue(
        "https://github.com/example/project/issues/123"
    )

    # Inspect the system prompt sent to the LLM.
    messages = mock_llm_provider.chat.call_args.kwargs["messages"]

    system_prompt = messages[0]["content"]

    assert "do not repeat the same" in system_prompt
    assert "same arguments" in system_prompt