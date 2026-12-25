# GitHub Issue Triage Agent

An LLM-powered agent that retrieves GitHub issues and repository context to help developers understand reported problems through automated issue analysis.

The project explores practical LLM application development, including API integration, provider abstraction, function calling, tool execution, multi-step agent orchestration, and containerization.

## Current Features

- **GitHub Issue Retrieval:** Retrieve issue details from public GitHub repositories using the GitHub REST API.
- **Repository Context Retrieval:** Retrieve repository README files to provide additional context for issue analysis.
- **Issue Comment Retrieval:** Retrieve discussion comments to incorporate additional evidence and resolution details.
- **LLM Provider Architecture:** Provider-independent interface and factory for supporting multiple LLM services.
- **NVIDIA GLM Integration:** Generate responses using NVIDIA's hosted GLM-5.3-Flash model through its OpenAI-compatible API.
- **Configuration Management:** Load provider settings and API credentials through environment variables.
- **LLM Tool Calling:** Allow the LLM to request GitHub API operations through function calling, with application-side tool execution.
- **Agent Orchestration:** Manage multi-step LLM interactions, tool execution, conversation history, and final issue analysis.
- **Evidence-Based Analysis:** Structure issue analysis around summaries, potential root causes, supporting evidence, proposed solutions, and confidence levels.
- **Execution Limits:** Restrict tool-calling rounds to prevent uncontrolled execution.
- **Tool Validation and Error Handling:** Validate tool names and arguments, handle execution and API errors, and return structured error information to the LLM.
- **Structured Logging:** Record execution IDs, agent activity, and tool calls to the console and rotating log files.
- **Docker Support:** Build and run the application in a container.
- **Unit Testing:** Use pytest to test GitHub integration, configuration, LLM provider behavior, tool execution, and agent orchestration.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| LLM Integration | NVIDIA GLM-5.3-Flash, OpenAI-compatible SDK |
| API Integration | GitHub REST API |
| HTTP Client | Requests |
| Configuration | python-dotenv |
| Testing | pytest, unittest.mock |
| Logging | Python logging, RotatingFileHandler |
| Containerization | Docker |
| Version Control | Git, GitHub |

## Project Structure

```text
github-issue-triage-agent/
├── app/
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── tools.py
│   │   └── triage.py
│   ├── integrations/
│   │   └── github.py
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── factory.py
│   │   └── nvidia_provider.py
│   ├── config.py
│   ├── logging_config.py
│   ├── logging_context.py
│   └── main.py
├── scripts/
│   └── check_nvidia_connection.py
├── tests/
│   ├── test_agent.py
│   ├── test_config.py
│   ├── test_github.py
│   ├── test_nvidia_provider.py
│   └── test_tools.py
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python 3.13+
- Git
- An NVIDIA API key with access to hosted inference for GLM-5.3-Flash

### 1. Clone the repository

```bash
git clone https://github.com/nglucas0202/github-issue-triage-agent.git
cd github-issue-triage-agent
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and configure your NVIDIA API credentials.

```powershell
Copy-Item .env.example .env
```

Example configuration:

```dotenv
LLM_PROVIDER=nvidia

NVIDIA_API_KEY=your_nvidia_api_key
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=z-ai/glm-5.3-flash
```

Never commit your `.env` file or expose API credentials.

### 5. Run the tests

```powershell
python -m pytest -v
```

To manually verify NVIDIA inference connectivity:

```powershell
python scripts/check_nvidia_connection.py
```

This manual check requires a valid NVIDIA API key and an available hosted inference endpoint.

### 6. Run the application

```powershell
python -m app.main
```

Enter a public GitHub issue URL when prompted.

## Running with Docker

Docker packages the application and its Python dependencies into a container, providing a consistent runtime environment.

### 1. Build the Docker image

```bash
docker build -t github-issue-triage-agent:v0.3.0 .
```

### 2. Run automated tests inside the container

```bash
docker run --rm \
  --env-file .env.example \
  -e NVIDIA_API_KEY=test-key-for-tests \
  --entrypoint pytest \
  github-issue-triage-agent:v0.3.0 \
  -v
```

The test suite uses mocked external services. The dummy API key satisfies configuration validation without requiring a real NVIDIA credential.

### 3. Run the application

```bash
docker run --rm -it \
  --env-file .env \
  -v "$(pwd)/logs:/app/logs" \
  github-issue-triage-agent:v0.3.0
```

Enter a public GitHub issue URL when prompted.

### 4. Persist application logs

The volume mount:

```bash
-v "$(pwd)/logs:/app/logs"
```

maps the host's `logs/` directory to the container's `/app/logs/` directory.

This allows application logs to remain accessible in the project workspace after the container exits.

**Note:** Keep `.env` out of version control. Never bake API credentials into the Docker image.

## Development Status

- [x] Python project structure and environment setup
- [x] GitHub REST API integration
- [x] Repository README retrieval
- [x] GitHub issue comments retrieval
- [x] GitHub integration unit tests
- [x] LLM provider abstraction and factory
- [x] Environment-based configuration
- [x] NVIDIA GLM-5.3-Flash integration
- [x] LLM function/tool calling
- [x] Tool registration, argument validation, and execution
- [x] Tool-calling execution limits
- [x] Multi-step agent orchestration
- [x] Evidence-based issue analysis
- [x] Error handling and recovery
- [x] Structured logging and execution tracking
- [x] Docker containerization and testing
- [ ] Retrieval-Augmented Generation (RAG)
  - [ ] Document ingestion and chunking
  - [ ] Embedding generation and vector search
  - [ ] Context retrieval and grounding
- [ ] Model Context Protocol (MCP)
  - [ ] MCP server implementation
  - [ ] Expose GitHub operations as MCP tools
  - [ ] Integrate MCP tools with the agent
- [ ] CI/CD and container registry
  - [ ] GitHub Actions
  - [ ] Google Cloud Build integration
  - [ ] Google Artifact Registry    
- [ ] Google Cloud Run  
- [ ] Related issue search
- [ ] Expanded evidence retrieval and diagnosis

---

*This project is an ongoing exploration of building practical LLM-powered developer tools and agent workflows.*
