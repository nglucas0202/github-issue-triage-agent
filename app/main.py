import requests
from app.agent.triage import IssueTriageAgent
from app.llm.factory import create_llm_provider
from app.rag.retriever import Retriever
from app.logging_config import setup_logging

def main():
    # initialize logging
    setup_logging()

    print("GitHub Issue Triage Agent")
    print("-------------------------")

    issue_url = input("Enter a public GitHub issue URL: ")

    try:
        llm_provider = create_llm_provider()

        retriever = Retriever()
        agent = IssueTriageAgent(llm_provider, retriever)

        print("\nAnalyzing GitHub issue...")
        analysis = agent.analyze_issue(issue_url)

        print("\nIssue Triage Analysis")
        print("---------------------")
        print(analysis)

    except (ValueError, requests.RequestException, RuntimeError) as error:
        print(f"\nError: {error}")


if __name__ == "__main__":
    main()
