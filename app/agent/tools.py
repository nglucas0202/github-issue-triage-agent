from app.integrations.github import get_repository_readme, get_issue, get_issue_comments

TOOL_FUNCTIONS = {
    "get_issue": get_issue,
    "get_repository_readme": get_repository_readme,
    "get_issue_comments": get_issue_comments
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
    },
    {
        "type": "function",
        "function": {
            "name": "get_repository_readme",
            "description": (
                "Retrieve the README documentation from a GitHub repository. "
                "Use this tool to understand the repository's purpose, "
                "architecture, setup instructions, and documented behavior."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {
                        "type": "string",
                        "description": (
                            "The owner of the GitHub repository."
                        ),
                    },
                    "repo": {
                        "type": "string",
                        "description": "The GitHub repository name."
                    }                    
                },
                "required": ["owner", "repo"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_issue_comments",
            "description": (
                "Retrieve all comments associated with a GitHub issue. "
                "Returns each comment's author, body, creation timestamp, "
                "and URL. Use this to find maintainer responses, "
                "workarounds, and information about issue resolution."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {
                        "type": "string",
                        "description": "GitHub repository owner.",
                    },
                    "repo": {
                        "type": "string",
                        "description": "GitHub repository name.",
                    },
                    "issue_number": {
                        "type": "integer",
                        "description": "GitHub issue number.",
                    },
                },
                "required": ["owner", "repo", "issue_number"],
                "additionalProperties": False,
            },
        },
    },    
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

    if name == "get_repository_readme":
        owner = arguments.get("owner")
        repo = arguments.get("repo")

        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("A valid repository owner is required.")

        if not isinstance(repo, str) or not repo.strip():
            raise ValueError("A valid repository name is required.")

        if set(arguments) != {"owner", "repo"}:
            raise ValueError("Unexpected arguments for get_repository_readme.")

        return function(owner, repo)

    if name == "get_issue_comments":
        owner = arguments.get("owner")
        repo = arguments.get("repo")
        issue_number = arguments.get("issue_number")

        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("A valid repository owner is required.")

        if not isinstance(repo, str) or not repo.strip():
            raise ValueError("A valid repository name is required.")

        if (
            not isinstance(issue_number, int)
            or isinstance(issue_number, bool)   # Python treats booleans as a subclass of integers.
            or issue_number <= 0
        ):
            raise ValueError("A valid issue number is required.")

        if set(arguments) != {"owner", "repo", "issue_number"}:
            raise ValueError(
                "Unexpected arguments for get_issue_comments."
            )

        return function(owner, repo, issue_number)
    
    raise ValueError(f"Tool execution not implemented: {name}")
