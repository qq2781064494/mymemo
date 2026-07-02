"""配置层测试。"""

import json

from app.core.config import Settings


def test_settings_defaults_and_overrides():
    """确认关键配置别名和默认值可正常读取。"""
    settings = Settings(
        DATABASE_URL="mysql+asyncmy://root:pass@localhost:3306/memo",
        ALEMBIC_DATABASE_URL="mysql+pymysql://root:pass@localhost:3306/memo",
        REDIS_URL="redis://:pass@localhost:6379/0",
        OPENAI_MODEL="deepseek-chat",
        OPENAI_API_KEY="secret",
        OPENAI_BASE_URL="https://api.deepseek.com/v1",
        TEXT_MODEL_LONG_TEXT_SUMMARY_API_KEY="",
        TEXT_MODEL_LONG_TEXT_SUMMARY_BASE_URL="",
        TEXT_MODEL_LONG_TEXT_SUMMARY_MODEL="",
        EMBEDDING_API_KEY="embedding-secret",
    )

    assert settings.llm_provider == "deepseek"
    assert settings.llm_model == "deepseek-chat"
    assert settings.llm_api_key == "secret"
    assert settings.llm_base_url == "https://api.deepseek.com/v1"
    assert settings.text_model_model("extract") == "deepseek-chat"
    assert settings.text_model_model("long_text_summary") == "Qwen3.5-9B-MLX-4bit"
    assert settings.text_model_base_url("long_text_summary") == "http://127.0.0.1:8000/v1"
    assert settings.text_model_api_key("long_text_summary") == "embedding-secret"
    assert settings.MILVUS_HOST == "127.0.0.1"
    assert settings.MILVUS_PORT == 19530


def test_settings_can_read_opencode_json(tmp_path):
    """确认 opencode JSON 存在时，会优先覆盖 LLM 相关配置。"""
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "provider": {
                    "openai": {
                        "options": {
                            "baseURL": "https://ai.tomaivip.com/v1",
                            "apiKey": "json-secret",
                        },
                        "models": {
                            "codex-mini-latest": {"name": "Codex Mini"},
                            "gpt-5.3-codex": {"name": "GPT-5.3 Codex"},
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    settings = Settings(
        DATABASE_URL="mysql+asyncmy://root:pass@localhost:3306/memo",
        ALEMBIC_DATABASE_URL="mysql+pymysql://root:pass@localhost:3306/memo",
        REDIS_URL="redis://:pass@localhost:6379/0",
        OPENAI_API_KEY="env-secret",
        OPENAI_MODEL="deepseek-chat",
        OPENAI_BASE_URL="https://api.deepseek.com/v1",
        OPENCODE_CONFIG_PATH=str(config_path),
        EMBEDDING_API_KEY="embedding-secret",
    )

    assert settings.llm_provider == "openai-compatible"
    assert settings.llm_model == "codex-mini-latest"
    assert settings.llm_api_key == "json-secret"
    assert settings.llm_base_url == "https://ai.tomaivip.com/v1"


def test_settings_can_override_task_specific_model():
    """不同文本任务应允许独立切换模型配置。"""
    settings = Settings(
        DATABASE_URL="mysql+asyncmy://root:pass@localhost:3306/memo",
        ALEMBIC_DATABASE_URL="mysql+pymysql://root:pass@localhost:3306/memo",
        REDIS_URL="redis://:pass@localhost:6379/0",
        OPENAI_API_KEY="env-secret",
        OPENAI_MODEL="deepseek-chat",
        OPENAI_BASE_URL="https://api.deepseek.com/v1",
        EMBEDDING_API_KEY="embedding-secret",
        TEXT_MODEL_EXTRACT_MODEL="extract-special",
        TEXT_MODEL_EXTRACT_BASE_URL="http://127.0.0.1:9001/v1",
        TEXT_MODEL_EXTRACT_API_KEY="extract-key",
    )

    assert settings.text_model_model("extract") == "extract-special"
    assert settings.text_model_base_url("extract") == "http://127.0.0.1:9001/v1"
    assert settings.text_model_api_key("extract") == "extract-key"
    assert settings.text_model_model("persona") == "deepseek-chat"
