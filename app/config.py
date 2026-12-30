
import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


#================================== LLM configuraiton ==================================
@dataclass
class LLMConfig:
    provider: str
    api_key: str
    base_url: str
    model: str


def get_llm_config(provider: str | None = None) -> LLMConfig:
    """Load configuration for the selected LLM provider."""

    selected_provider = (
        provider or os.getenv("LLM_PROVIDER", "nvidia")
    ).lower()

    if selected_provider == "nvidia":
        return LLMConfig(
            provider="nvidia",
            api_key=os.getenv("NVIDIA_API_KEY", ""),
            base_url=os.getenv(
                "NVIDIA_BASE_URL",
                "https://integrate.api.nvidia.com/v1"
            ),
            model=os.getenv("NVIDIA_MODEL", ""),
        )

    if selected_provider == "gemini":
        return LLMConfig(
            provider="gemini",
            api_key=os.getenv("GEMINI_API_KEY", ""),
            base_url="",
            model=os.getenv("GEMINI_MODEL", ""),
        )

    if selected_provider == "openai":
        return LLMConfig(
            provider="openai",
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url="https://api.openai.com/v1",
            model=os.getenv("OPENAI_MODEL", ""),
        )

    raise ValueError(
        f"Unsupported LLM provider: {selected_provider}"
    )


#================================= Embedding configuraiton ==================================
@dataclass
class EmbeddingConfig:
    provider: str
    api_key: str
    model: str


def get_embedding_config(
    provider: str | None = None,
) -> EmbeddingConfig:
    """Load configuration for the selected embedding provider."""

    selected_provider = (
        provider or os.getenv("EMBEDDING_PROVIDER", "voyage")
    ).lower()

    if selected_provider == "voyage":
        return EmbeddingConfig(
            provider="voyage",
            api_key=os.getenv("VOYAGE_API_KEY", ""),
            model=os.getenv("VOYAGE_MODEL", "voyage-4-lite"),
        )

    if selected_provider == "jina":
        return EmbeddingConfig(
            provider="jina",
            api_key=os.getenv("JINA_API_KEY", ""),
            model=os.getenv(
                "JINA_MODEL",
                "jina-embeddings-v5-text-small",
            ),
        )

    raise ValueError(
        f"Unsupported embedding provider: {selected_provider}"
    )


#================================= GitHub configuraiton ==================================
def get_excluded_doc_languages() -> list[str]:
    languages = os.getenv(
        "RAG_EXCLUDED_DOC_LANGUAGES",
        "de,es,ja,zh,fr,it,ko,pt",
    )

    return [
        language.strip().lower()
        for language in languages.split(",")
        if language.strip()
    ]