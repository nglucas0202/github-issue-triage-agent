
from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    """Common interface for all LLM providers."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate a text response from the LLM."""
        pass

    @abstractmethod
    # return Any to preserve the structure in the case of tool calling
    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Any:
        """Send a conversation to the LLM, optionally with tools."""
        pass
