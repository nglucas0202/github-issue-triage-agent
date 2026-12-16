
from app.config import get_llm_config
from app.llm.base import LLMProvider
from app.llm.nvidia_provider import NvidiaProvider


def create_llm_provider(provider: str | None = None) -> LLMProvider:
    """Create an LLM provider based on the selected configuration."""

    config = get_llm_config(provider)

    if config.provider == "nvidia":
        return NvidiaProvider(config)

    raise ValueError(
        f"Provider '{config.provider}' is not implemented yet."
    )
