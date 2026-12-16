
from openai import OpenAI

from app.config import LLMConfig
from app.llm.base import LLMProvider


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
