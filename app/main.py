import requests
import argparse
from app.agent.triage import IssueTriageAgent
from app.llm.factory import create_llm_provider
from app.rag.retriever import Retriever
from app.logging_config import setup_logging

def main():
    parser = argparse.ArgumentParser(
        description="GitHub Issue Triage Agent"
    )

    parser.add_argument(
        "--no-rag",
        action="store_true",
        help="Disable RAG documentation retrieval.",
    )

    args = parser.parse_args()

    # initialize logging
    setup_logging()

    print("GitHub Issue Triage Agent")
    print("-------------------------")
    print(f"RAG: {'Disabled' if args.no_rag else 'Enabled'}")

    issue_url = input("Enter a public GitHub issue URL: ")

    try:
        llm_provider = create_llm_provider()

        retriever = None if args.no_rag else Retriever()
        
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
