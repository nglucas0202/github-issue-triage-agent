
from unittest.mock import Mock, patch

from app.config import get_llm_config
from app.llm.nvidia_provider import NvidiaProvider


def test_nvidia_generate():
    config = get_llm_config("nvidia")

    mock_response = Mock()
    mock_response.choices = [
        Mock(message=Mock(content="9.8 is larger than 9.11."))
    ]

    with patch(
        "app.llm.nvidia_provider.OpenAI"
    ) as mock_openai:

        mock_client = mock_openai.return_value
        mock_client.chat.completions.create.return_value = mock_response

        provider = NvidiaProvider(config)
        result = provider.generate(
            "Which number is larger, 9.11 or 9.8?"
        )

        assert result == "9.8 is larger than 9.11."

        mock_client.chat.completions.create.assert_called_once()



def test_nvidia_chat():
    config = get_llm_config("nvidia")

    mock_message = Mock()
    mock_message.content = None
    mock_message.tool_calls = []

    mock_response = Mock()
    mock_response.choices = [
        Mock(message=mock_message)
    ]

    with patch(
        "app.llm.nvidia_provider.OpenAI"
    ) as mock_openai:

        mock_client = mock_openai.return_value
        mock_client.chat.completions.create.return_value = mock_response

        provider = NvidiaProvider(config)

        messages = [
            {"role": "user", "content": "Analyze issue #123."}
        ]

        result = provider.chat(messages)

        assert result == mock_message

        mock_client.chat.completions.create.assert_called_once_with(
            model=config.model,
            messages=messages,
            max_tokens=4096,
            temperature=0.5,
            reasoning_effort="low",
        )
