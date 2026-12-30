import argparse
import logging

from app.rag.ingestion import ingest_repository


def main():
    parser = argparse.ArgumentParser(
        description="Ingest GitHub repository documentation into ChromaDB."
    )

    parser.add_argument(
        "owner",
        help="GitHub repository owner",
    )

    parser.add_argument(
        "repo",
        help="GitHub repository name",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    chunk_count = ingest_repository(args.owner, args.repo)

    print(
        f"Successfully ingested {chunk_count} documentation chunks "
        f"from {args.owner}/{args.repo}."
    )


if __name__ == "__main__":
    main()