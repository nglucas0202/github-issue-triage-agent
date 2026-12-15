import requests
from app.integrations.github import get_issue


def main():
    print("GitHub Issue Triage Agent")
    print("-------------------------")

    issue_url = input("Enter a public GitHub issue URL: ")

    try:
        issue = get_issue(issue_url)

        print("\nIssue Information")
        print("-----------------")
        print(f"Title: {issue['title']}")
        print(f"Number: #{issue['number']}")
        print(f"Author: {issue['author']}")
        print(f"State: {issue['state']}")
        print(f"Labels: {issue['labels']}")
        print(f"Comments: {issue['comments_count']}")
        print(f"\nDescription:\n{issue['body']}")

    except (ValueError, requests.RequestException) as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
