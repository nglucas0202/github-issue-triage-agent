import logging

from app.rag.retriever import Retriever


def main():
    logging.basicConfig(level=logging.INFO)

    retriever = Retriever()

    repository = "pydantic/pydantic"

    queries = [
        "How do I define a model with required and optional fields in Pydantic?",
        "How does Pydantic handle serialization of nested models?",
        "How can I customize validation errors?",
    ]

    for query in queries:
        results = retriever.retrieve(
            query=query,
            repository=repository,
            n_results=3,
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        print(f"\n{'=' * 80}")
        print(f"Repository: {repository}")
        print(f"Query: {query}")
        print(f"Retrieved {len(documents)} chunks\n")

        for index, (document, metadata, distance) in enumerate(
            zip(documents, metadatas, distances),
            start=1,
        ):
            print(f"--- Result {index} ---")
            print(f"File: {metadata['file_path']}")
            print(f"Chunk: {metadata['chunk_index']}")
            print(f"Cosine distance: {distance:.4f}")
            print(document)
            print()


if __name__ == "__main__":
    main()