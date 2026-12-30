
import re
import os
from urllib.parse import urlparse
from app.config import get_excluded_doc_languages

import requests
import base64
import logging

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"


def _get_github_headers() -> dict:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    github_token = os.getenv("GITHUB_TOKEN")

    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    return headers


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
        "repository": f"{owner}/{repo}",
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

    headers = _get_github_headers()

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


"""Retrieve a repository's default branch."""
def get_repository_default_branch(owner: str, repo: str) -> str:

    endpoint = f"{GITHUB_API_BASE}/repos/{owner}/{repo}"

    headers = _get_github_headers()

    logger.debug(
        "Requesting repository metadata: %s/%s",
        owner,
        repo,
    )

    response = requests.get(
        endpoint,
        headers=headers,
        timeout=15,
    )
    response.raise_for_status()

    data = response.json()
    default_branch = data["default_branch"]

    logger.info(
        "Retrieved default branch for %s/%s: %s",
        owner,
        repo,
        default_branch,
    )

    return default_branch


"""Retrieve README.md and Markdown files under docs/."""
def get_repository_markdown_files(owner: str, repo: str) -> list[str]:

    default_branch = get_repository_default_branch(owner, repo)

    endpoint = (
        f"{GITHUB_API_BASE}/repos/"
        f"{owner}/{repo}/git/trees/{default_branch}"
    )

    headers = _get_github_headers()

    logger.debug(
        "Requesting repository file tree: %s/%s (%s)",
        owner,
        repo,
        default_branch,
    )

    response = requests.get(
        endpoint,
        headers=headers,
        params={"recursive": "1"},
        timeout=15,
    )
    response.raise_for_status()

    data = response.json()

    # fail the call if return truncated tree
    if data.get("truncated", False):
        raise RuntimeError(
            f"Repository tree is truncated for {owner}/{repo}. "
            "Cannot safely discover all documentation files."
        )

    markdown_files = []
    excluded_languages = get_excluded_doc_languages()

    for item in data["tree"]:
        if item["type"] != "blob":
            continue

        path = item["path"]

        is_root_readme = path.lower() == "readme.md"

        is_docs_markdown = (
            path.startswith("docs/")
            and path.lower().endswith(".md")
            and not any(
                path.startswith(f"docs/{language}/")
                for language in excluded_languages
            )
        )

        if is_root_readme or is_docs_markdown:
            markdown_files.append(path)

    logger.info(
        "Found %d documentation files in %s/%s",
        len(markdown_files),
        owner,
        repo,
    )

    return markdown_files


"""Retrieve and decode a repository file."""
def get_repository_file_content(owner: str, repo: str, path: str) -> str:

    endpoint = (
        f"{GITHUB_API_BASE}/repos/"
        f"{owner}/{repo}/contents/{path}"
    )

    headers = _get_github_headers()

    logger.debug(
        "Requesting repository file: %s/%s/%s",
        owner,
        repo,
        path,
    )

    response = requests.get(
        endpoint,
        headers=headers,
        timeout=30,
    )
    response.raise_for_status()

    data = response.json()

    if data.get("encoding") != "base64":
        raise ValueError(
            f"Unsupported file encoding for {path}: "
            f"{data.get('encoding')}"
        )

    content = base64.b64decode(data["content"]).decode("utf-8")

    logger.info(
        "Successfully retrieved repository file: %s/%s/%s",
        owner,
        repo,
        path,
    )

    return content