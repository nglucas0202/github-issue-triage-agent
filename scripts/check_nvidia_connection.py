
from openai import APIStatusError

from app.llm.factory import create_llm_provider


def test_nvidia_real_connection():
    provider = create_llm_provider("nvidia")

    try:
        response = provider.generate(
            "Which number is larger, 9.11 or 9.8?"
        )
        print("\nNVIDIA response:", response)
        assert len(response) > 0

    except APIStatusError as exc:
        print("\nHTTP status:", exc.status_code)
        print("Request URL:", exc.request.url)
        print("Error message:", exc.message)
        print("Response body:", exc.response.text)
        raise
