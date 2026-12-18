from app.agent.tools import GITHUB_TOOLS, execute_tool
from app.llm.base import LLMProvider
import json
import requests

MAX_TOOL_CALL_ROUNDS = 5

class IssueTriageAgent:
    """Coordinates GitHub issue retrieval and LLM-based triage."""

    # using dependency injection to allow the agent to be independent from the LLM provider(s)
    def __init__(self, llm_provider: LLMProvider):
        self.llm_provider = llm_provider


    # analyze a GitHub issue using LLM tool calling
    def analyze_issue(self, issue_url: str) -> str:
        
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a software engineering assistant helping developers triage GitHub issues. "
                    "Use the available tools to retrieve issue information before analyzing it. "
                    "If a tool returns an error, do not repeat the same request with the same arguments. "
                    "Explain the error and continue with the information available. "
                    "Clearly distinguish evidence from hypotheses."
                ),
            },
            {
                "role": "user",
                "content": f"Analyze this GitHub issue: {issue_url}",
            },
        ]

        for _ in range(MAX_TOOL_CALL_ROUNDS):
            response = self.llm_provider.chat(
                messages=messages,
                tools=GITHUB_TOOLS,
            )

            # Add the assistant's response to conversation history.
            messages.append(response.model_dump())

            # Check whether the model requested any tools.
            if not response.tool_calls:
                return response.content or ""

            # Execute each requested tool.
            for tool_call in response.tool_calls:
                tool_name = tool_call.function.name
                tool_arguments = json.loads(
                    tool_call.function.arguments
                )

                try:
                    tool_result = execute_tool(tool_name, tool_arguments)

                except (ValueError, requests.RequestException) as error:
                    tool_result = {
                        "error": {
                            "type": type(error).__name__,
                            "message": str(error),
                        }
                    }

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_result),
                    }
                )

        raise RuntimeError(
            f"Agent exceeded the maximum of {MAX_TOOL_CALL_ROUNDS} tool-calling rounds."
        )