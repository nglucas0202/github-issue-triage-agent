# GitHub Issue Triage Agent

An LLM-powered agent that retrieves GitHub issues and helps developers understand reported problems through automated issue analysis.

The project explores practical LLM application development, including API integration, provider abstraction, function calling, tool execution, and multi-step agent orchestration.

## Current Features

- **GitHub Issue Retrieval:** Retrieve issue details from public GitHub repositories using the GitHub REST API.
- **LLM Provider Architecture:** Provider-independent interface and factory for supporting multiple LLM services.
- **NVIDIA GLM Integration:** Generate responses using NVIDIA's hosted GLM-5.3-Flash model through its OpenAI-compatible API.
- **Configuration Management:** Load provider settings and API credentials through environment variables.
- **LLM Tool Calling:** Allow the LLM to request GitHub API operations through function calling, with application-side tool execution.
- **Agent Orchestration:** Manage multi-step LLM interactions, tool execution, conversation history, and final issue analysis.
- **Execution Limits:** Restrict tool-calling rounds to prevent uncontrolled execution.
- **Tool Validation and Error Handling:** Validate tool names and arguments, handle execution and API errors, and return structured error information to the LLM.
- **Unit Testing:** Use pytest to test GitHub integration, configuration, LLM provider behavior, tool execution, and agent orchestration.

## Planned Features
- **Repository Context Retrieval:** Retrieve repository documentation, including README files, to provide additional project context.
- **Related Issue Search:** Find potentially related or duplicate issues to support troubleshooting.
- **Evidence-Based Diagnosis:** Connect findings from GitHub issues and repository context to potential explanations and troubleshooting suggestions.
- **Structured Triage Reports:** Generate consistent, actionable summaries with supporting evidence, likely causes, and recommended next steps.
- **Containerization:** Package the application using Docker.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| LLM Integration | NVIDIA GLM-5.3-Flash, OpenAI-compatible SDK |
| API Integration | GitHub REST API |
| HTTP Client | Requests |
| Configuration | python-dotenv |
| Testing | pytest, unittest.mock |
| Version Control | Git, GitHub |
| Containerization | Docker (planned) |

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
│   └── main.py
├── scripts/
│   └── check_nvidia_connection.py
├── tests/
│   ├── test_agent.py
│   ├── test_config.py
│   ├── test_github.py
│   ├── test_nvidia_provider.py
│   └── test_tools.py
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python 3.10+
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

## Development Status

The project is being developed incrementally, starting with the core integrations and testing infrastructure before implementing the agent workflow.

- [x] Python project structure and environment setup
- [x] GitHub REST API integration
- [x] GitHub integration unit tests
- [x] LLM provider abstraction and factory
- [x] Environment-based configuration
- [x] NVIDIA GLM-5.3-Flash integration
- [x] LLM function/tool calling
- [x] Tool registration, argument validation, and execution
- [x] Tool-calling execution limits
- [x] Multi-step agent orchestration
- [x] Error handling and recovery
- [ ] Repository README retrieval
- [ ] Related issue search
- [ ] Evidence-backed diagnosis
- [ ] Structured triage reports
- [ ] Docker containerization

---

*This project is an ongoing exploration of building practical LLM-powered developer tools and agent workflows.*
