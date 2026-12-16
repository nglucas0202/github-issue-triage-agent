from app.config import get_llm_config


def test_nvidia_config():
    config = get_llm_config()

    assert config.provider == "nvidia"
    assert config.model == "z-ai/glm-5.3-flash"
    assert config.base_url == "https://integrate.api.nvidia.com/v1"
    assert config.api_key != ""
