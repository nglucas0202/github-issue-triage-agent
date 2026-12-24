
import re
from urllib.parse import urlparse

import requests
import base64
import logging

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"


def parse_issue_url(issue_url: str) -> tuple[str, str, int]:
    """Extract the owner, repository, and issue number from a GitHub URL."""

    parsed = urlparse(issue_url)

    if parsed.hostname not in {"github.com", "www.github.com"}:
        raise ValueError("Please provide a valid GitHub URL.")

    match = re.fullmatch(
        r"/([^/]+)/([^/]+)/issues/(\d+)/?",
        parsed.path
    )

    if not match:
        raise ValueError(
            "Expected a URL like https://github.com/owner/repo/issues/123"
        )

    owner, repo, issue_number = match.groups()

    return owner, repo, int(issue_number)


"""Retrieve an issue from the GitHub REST API."""
def get_issue(issue_url: str) -> dict:
    
    owner, repo, issue_number = parse_issue_url(issue_url)

    endpoint = (
        f"{GITHUB_API_BASE}/repos/"
        f"{owner}/{repo}/issues/{issue_number}"
    )

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    logger.debug("Requesting GitHub issue: %s/%s/issues/%d", owner, repo, issue_number)

    response = requests.get(
        endpoint,
        headers=headers,
        timeout=15
    )

    # TODO: Add more specific handling for GitHub API rate limits, authentication failures, and server errors.

    response.raise_for_status()

    logger.info("Successfully retrieved GitHub issue: %s/%s/issues/%d", owner, repo, issue_number)

    data = response.json()

    # GitHub's issues endpoint also returns pull requests.
    if "pull_request" in data:
        raise ValueError("The provided URL points to a pull request, not an issue.")

    return {
        "number": data["number"],
        "title": data["title"],
        "body": data["body"],
        "state": data["state"],
        "url": data["html_url"],
        "author": data["user"]["login"],
        "labels": [label["name"] for label in data["labels"]],
        "assignees": [user["login"] for user in data["assignees"]],
        "created_at": data["created_at"],
        "updated_at": data["updated_at"],
        "comments_count": data["comments"],
    }


"""Retrieve and decode a repository's README."""
def get_repository_readme(owner: str, repo: str) -> str:
    
    endpoint = (
        f"{GITHUB_API_BASE}/repos/"
        f"{owner}/{repo}/readme"
    )

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    logger.debug("Requesting repository README: %s/%s", owner, repo)

    response = requests.get(
        endpoint,
        headers=headers,
        timeout=15
    )

    logger.info("Successfully retrieved repository README: %s/%s", owner, repo)

    response.raise_for_status()

    data = response.json()

    # decode Base64 string into bytes, then decode bytes into readable text
    content = base64.b64decode(data["content"]).decode("utf-8")

    return content


"""Retrieve comments for a GitHub issue."""
def get_issue_comments(owner: str, repo: str, issue_number: int) -> list[dict]:
    endpoint = (
        f"{GITHUB_API_BASE}/repos/"
        f"{owner}/{repo}/issues/{issue_number}/comments"
    )

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    logger.debug(
        "Requesting GitHub issue comments: %s/%s/issues/%d",
        owner,
        repo,
        issue_number,
    )

    response = requests.get(
        endpoint,
        headers=headers,
        timeout=15,
    )

    response.raise_for_status()

    logger.info(
        "Successfully retrieved GitHub issue comments: %s/%s/issues/%d",
        owner,
        repo,
        issue_number,
    )

    data = response.json()

    return [
        {
            "author": comment["user"]["login"],
            "body": comment["body"],
            "created_at": comment["created_at"],
            "url": comment["html_url"],
        }
        for comment in data
    ]    