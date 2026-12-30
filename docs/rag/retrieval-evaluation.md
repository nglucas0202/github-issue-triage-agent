# RAG Retrieval Evaluation

## 1. Overview

This document records an initial qualitative evaluation of the Retrieval-Augmented Generation (RAG) pipeline. The goal is to verify that the system can retrieve relevant repository documentation in response to natural-language technical questions.

The evaluation focuses on the document ingestion, embedding, vector storage, and similarity search components. LLM integration and end-to-end answer quality are outside the scope of this evaluation.

## 2. Test Configuration

### Repository

- **Repository:** `pydantic/pydantic`
- **Documentation source:** Root `README.md` and Markdown files under `docs/`
- **Documents ingested:** 92
- **Chunks generated:** 473

### RAG Configuration

| Component | Configuration |
|---|---|
| Embedding provider | Voyage AI |
| Embedding model | `voyage-4-lite` |
| Vector database | ChromaDB |
| Chunking strategy | Token-based |
| Chunk size | 500 tokens |
| Chunk overlap | 75 tokens |
| Retrieval method | Cosine similarity |
| Number of retrieved chunks | 3 |

Each documentation chunk was embedded using Voyage AI and stored in ChromaDB with repository and source-file metadata.

At query time, the same embedding provider generates a query embedding. ChromaDB then retrieves the three most relevant chunks from the specified repository.

## 3. Retrieval Test Results

Three natural-language queries were used to evaluate retrieval relevance across different areas of the Pydantic documentation.

### Test 1: Required and Optional Fields

**Query:**

> How do I define a model with required and optional fields in Pydantic?

| Rank | Retrieved document | Chunk | Cosine distance |
|---|---|---:|---:|
| 1 | `docs/migration.md` | 16 | 0.4187 |
| 2 | `docs/examples/dynamic_models.md` | 2 | 0.4743 |
| 3 | `docs/concepts/models.md` | 2 | 0.4817 |

**Relevance assessment:**

- **Result 1:** Highly relevant. Contains a section explaining required, optional, and nullable fields, with corresponding examples.
- **Result 2:** Related. Explains how to dynamically make model fields optional.
- **Result 3:** Relevant. Provides model definitions illustrating required fields and fields with default values.

**Observation:** The retriever identified documentation directly addressing the distinction between required and optional fields, along with related examples.

### Test 2: Nested Model Serialization

**Query:**

> How does Pydantic handle serialization of nested models?

| Rank | Retrieved document | Chunk | Cosine distance |
|---|---|---:|---:|
| 1 | `docs/concepts/models.md` | 7 | 0.3258 |
| 2 | `docs/examples/cyclic_references.md` | 1 | 0.3505 |
| 3 | `docs/concepts/serialization.md` | 14 | 0.3572 |

**Relevance assessment:**

- **Result 1:** Highly relevant. Contains an example of nested models and demonstrates how `model_dump()` recursively serializes nested objects.
- **Result 2:** Related. Discusses serialization behavior involving cyclic references and associated error handling.
- **Result 3:** Relevant. Covers advanced serialization behavior, including `serialize_as_any`.

**Observation:** All three retrieved chunks relate to nested-model serialization. The top result provides a direct example of the requested behavior.

### Test 3: Customizing Validation Errors

**Query:**

> How can I customize validation errors?

| Rank | Retrieved document | Chunk | Cosine distance |
|---|---|---:|---:|
| 1 | `docs/errors/errors.md` | 3 | 0.3756 |
| 2 | `docs/errors/errors.md` | 4 | 0.4012 |
| 3 | `docs/concepts/validators.md` | 9 | 0.4453 |

**Relevance assessment:**

- **Result 1:** Highly relevant. Contains the dedicated "Customize error messages" section, including an example of replacing default validation messages with custom messages.
- **Result 2:** Highly relevant. Continues the same documentation section and demonstrates additional error customization, including formatting error locations.
- **Result 3:** Related. Explains how to raise custom validation errors using `PydanticCustomError` inside validators.

**Observation:** The retriever successfully found the dedicated error-customization documentation. The first two results are adjacent chunks from the same file, which is reasonable because the relevant explanation spans multiple chunks.

## 4. Overall Findings

The initial retrieval evaluation produced encouraging results.

Key observations:

1. **Semantic retrieval:** The retriever found relevant documentation even when the query did not exactly match the wording used in the source documents.
2. **Relevant source selection:** The top-ranked result for each query directly addressed the main question.
3. **Contextual relevance:** Additional results often provided related examples or more specialized explanations.
4. **Chunk-level retrieval:** Splitting documentation into overlapping chunks allowed the system to retrieve focused sections instead of entire documentation files.
5. **Repository filtering:** Retrieval was restricted to the specified repository using metadata filtering.

The cosine distances also provide a useful ranking signal: lower distances indicate greater similarity between the query and retrieved chunks. However, distance values should not be interpreted as universal relevance scores or compared directly across unrelated queries.

## 5. Limitations and Future Improvements

This evaluation is an initial qualitative assessment rather than a comprehensive retrieval benchmark.

Current limitations include:

- Only three manually selected queries were evaluated.
- Relevance was assessed manually rather than using an automated evaluation metric.
- The evaluation does not measure whether an LLM can generate accurate answers from the retrieved context.
- Multiple adjacent chunks from the same document may occupy the top-k results.
- Chunking parameters and embedding-provider performance have not been systematically compared.

Potential future improvements:

- Expand the evaluation dataset with more technical questions and expected source documents.
- Evaluate retrieval precision and recall against manually identified relevant sources.
- Explore methods to reduce redundant adjacent chunks in the retrieved results.
- Compare embedding providers and chunking configurations.
- Evaluate end-to-end answer quality after integrating retrieval with the LLM.

## 6. Conclusion

The initial evaluation demonstrates that the RAG pipeline can ingest repository documentation, generate embeddings, store document chunks in ChromaDB, and retrieve relevant content using natural-language queries.

The results provide a working foundation for the next development stage: integrating retrieved documentation into the existing GitHub Issue Triage Agent so that the LLM can use repository-specific documentation as supporting evidence when analyzing issues.