from app.config import get_llm_config, get_excluded_doc_languages
from unittest.mock import patch

def test_nvidia_config():
    config = get_llm_config()

    assert config.provider == "nvidia"
    assert config.model == "z-ai/glm-5.3-flash"
    assert config.base_url == "https://integrate.api.nvidia.com/v1"
    assert config.api_key != ""


def test_get_excluded_doc_languages():
    with patch.dict(
        "os.environ",
        {"RAG_EXCLUDED_DOC_LANGUAGES": "de, es, JA, ,zh"},
    ):
        result = get_excluded_doc_languages()

    assert result == ["de", "es", "ja", "zh"]


def test_get_excluded_doc_languages_default():
    with patch.dict(
        "os.environ",
        {},
        clear=True,
    ):
        result = get_excluded_doc_languages()

    assert result == ["de", "es", "ja", "zh", "fr", "it", "ko", "pt"]