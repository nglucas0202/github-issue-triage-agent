
from openai import OpenAI

from app.config import LLMConfig
from app.llm.base import LLMProvider
import logging

logger = logging.getLogger(__name__)


class NvidiaProvider(LLMProvider):
    """NVIDIA NIM provider using the OpenAI-compatible API."""

    def __init__(self, config: LLMConfig):
        if not config.api_key:
            raise ValueError("NVIDIA_API_KEY is not configured.")

        if not config.model:
            raise ValueError("NVIDIA_MODEL is not configured.")

        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=180.0,
        )

        self.model = config.model

    def generate(self, prompt: str) -> str:
        """Generate a text response using NVIDIA NIM."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            max_tokens=1024,
            temperature=0.5,
        )

        return response.choices[0].message.content or ""


    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ):
        """Send a conversation to NVIDIA, optionally with tools."""

        request_params = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 4096,
            "temperature": 0.5,
            "reasoning_effort": "low",
        }

        # TODO: Add provider-level error handling for API timeouts, rate limits, authentication failures, and service outages.

        if tools:
            request_params["tools"] = tools
            # up to the model to decide whether to request a tool or not
            request_params["tool_choice"] = "auto"

        logger.debug(
            "Sending request to NVIDIA LLM | Model: %s | Message count: %d | Tool count: %d",
            self.model,
            len(messages),
            len(tools) if tools else 0,
        )

        response = self.client.chat.completions.create(
            **request_params
        )

        logger.info(
            "Received response from NVIDIA LLM | Model: %s | Finish reason: %s",
            self.model,
            response.choices[0].finish_reason,
        )

        message = response.choices[0].message
        message.finish_reason = response.choices[0].finish_reason

        return message
