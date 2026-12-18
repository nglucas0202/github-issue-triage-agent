from app.integrations.github import get_issue

TOOL_FUNCTIONS = {
    "get_issue": get_issue,
}

GITHUB_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_issue",
            "description": (
                "Retrieve a GitHub issue using its issue URL. "
                "Returns the issue title, description, state, "
                "author, labels, and other metadata."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "issue_url": {
                        "type": "string",
                        "description": (
                            "The full URL of the GitHub issue."
                        ),
                    }
                },
                "required": ["issue_url"],
                "additionalProperties": False,
            },
        },
    }
]


# check for registered tool and validate exact argument(s)
def execute_tool(name: str, arguments: dict) -> dict:
    
    function = TOOL_FUNCTIONS.get(name)

    if function is None:
        raise ValueError(f"Unknown tool: {name}")

    if name == "get_issue":
        issue_url = arguments.get("issue_url")

        if not isinstance(issue_url, str) or not issue_url.strip():
            raise ValueError("A valid issue_url is required.")

        if set(arguments) != {"issue_url"}:
            raise ValueError("Unexpected arguments for get_issue.")

        # execute a registered tool with the provided arguments
        return function(issue_url)

    raise ValueError(f"Tool execution not implemented: {name}")
