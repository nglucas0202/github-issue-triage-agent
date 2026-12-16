
import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()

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
