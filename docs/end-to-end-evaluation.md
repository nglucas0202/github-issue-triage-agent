# End-to-End RAG Evaluation

## 1. Evaluation Objective

Evaluate how Retrieval-Augmented Generation (RAG) affects the quality of GitHub issue analysis by comparing the agent's output with repository documentation retrieval enabled and disabled.

The evaluation focuses on:
- Accuracy and consistency of root-cause analysis.
- Use of issue descriptions, maintainer comments, and repository documentation as evidence.
- Whether proposed solutions are grounded in available evidence.
- Whether RAG provides additional context that improves the analysis.

## 2. Evaluation Setup

Both configurations were tested using the same GitHub issue, LLM provider, model, and generation settings.

| Setting | Configuration |
|---|---|
| Repository | `pydantic/pydantic` |
| GitHub Issue | [#10964](https://github.com/pydantic/pydantic/issues/10964) |
| LLM Provider | NVIDIA |
| Model | `z-ai/glm-5.3-flash` |
| Reasoning Effort | Low |
| Temperature | 0.5 |
| Maximum Tokens | 4096 |

Two configurations were compared:

- **RAG enabled:** Retrieved the top 5 relevant documentation chunks from the repository's vector database and provided them alongside the issue information. The agent could also retrieve issue comments and the README.
- **RAG disabled:** Used the existing GitHub tools to retrieve the issue, README, and comments without semantic documentation retrieval.

Both configurations used the same system prompt, including instructions to distinguish confirmed findings from hypotheses and ground proposed solutions in available evidence.

## 3. Issue #10964: Unexpected UserWarning During JSON Serialization

### Issue Overview

The issue reports that serializing a Pydantic V2 model using `model_dump_json()` emits a `UserWarning` indicating that a `date` value was expected but a `str` was received.

The behavior involves a field annotated with `Annotated[date | None, PlainValidator(...)]`. The issue reports a regression across Pydantic and pydantic-core versions.

### RAG-Enabled Analysis

The RAG-enabled agent:

- Correctly identified the reported serialization warning and the relevant version regression.
- Identified the maintainer's assessment that the issue was likely caused by pydantic-core.
- Used maintainer comments and subsequent reproduction reports to establish that the issue persisted across later versions.
- Retrieved `docs/concepts/serialization.md`, which explains that plain serializers can bypass normal type validation during serialization.
- Correctly acknowledged that the retrieved documentation was relevant background but did not directly explain the reported bug.
- Explicitly stated that no confirmed fix or workaround was available in the issue discussion.

The proposed analysis included possible investigation directions involving the serialization schema, while distinguishing these hypotheses from confirmed findings. It also mentioned possible interim mitigations but acknowledged that they were unverified.

### RAG-Disabled Analysis

The non-RAG agent:

- Correctly identified the reported warning and version regression.
- Reached the same general conclusion that pydantic-core was the likely source, based on maintainer comments.
- Used the issue discussion to identify related issue #10402 and later reproduction reports.
- Correctly stated that no verified fix or workaround was available.
- Suggested possible approaches involving `WrapValidator` or explicit serializer configuration, but explicitly identified them as speculative and unsupported by the available evidence.

Without RAG, the analysis relied primarily on the issue discussion and README rather than detailed repository documentation.

### Comparison

| Evaluation Area | RAG Enabled | RAG Disabled |
|---|---|---|
| Issue understanding | Correct | Correct |
| Root-cause direction | Identified pydantic-core as the likely source | Identified pydantic-core as the likely source |
| Maintainer evidence | Incorporated maintainer comments and later reproductions | Incorporated maintainer comments and later reproductions |
| Repository documentation | Retrieved and referenced relevant serialization documentation | No semantic documentation retrieval |
| Proposed solutions | Distinguished unverified mitigations from confirmed fixes | Distinguished speculative approaches from verified fixes |
| Evidence attribution | Included documentation file paths | Primarily referenced issue discussion and README |
| Overall conclusion | Medium confidence | Medium confidence |

Both configurations produced broadly consistent conclusions. Neither established the exact internal cause or identified a confirmed fix.

The main difference was that RAG provided additional repository-specific context. In particular, it connected the issue to documented serialization behavior and identified the relevant documentation source. However, that additional context did not establish a substantially different root-cause diagnosis for this particular issue.

## 4. Overall Findings

This evaluation demonstrates that the RAG pipeline can provide relevant repository documentation as additional context during issue analysis.

The RAG-enabled run improved the breadth and traceability of the evidence by incorporating documentation that was not directly present in the issue discussion. It also provided useful background for understanding the serialization behavior involved.

However, both configurations reached similar diagnostic conclusions because the issue description and maintainer discussion already contained much of the information needed for this case.

The results therefore demonstrate successful integration of RAG into the issue-triage workflow, but do not yet establish a measurable improvement in diagnostic accuracy or solution quality.

## 5. Limitations and Future Work

This evaluation has several limitations:

- Only one GitHub issue was evaluated.
- The comparison was qualitative rather than based on a formal scoring rubric.
- LLM generation is stochastic, and the experiment used a temperature of 0.5. Repeated runs may produce different results.
- The issue discussion already contained substantial diagnostic information, potentially limiting the additional value of repository documentation.
- No independent ground-truth assessment of root-cause accuracy or proposed solutions was performed.

Future evaluation should include additional issues, particularly cases where resolving the issue requires understanding repository-specific implementation details that are not fully explained in the issue discussion.

Further investigation should assess whether RAG improves root-cause identification, evidence quality, and the relevance of proposed solutions across a broader set of issues.