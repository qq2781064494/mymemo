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

    # 第一组断言验证旧 OPENAI_* 别名仍能正确映射到当前 llm_* 访问接口。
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
    assert settings.recall_strategy == "hybrid"
    # recall_config_snapshot 是前端/运维展示入口，默认值必须成套可读。
    assert settings.recall_default_limits["memory"] == 3
    assert settings.recall_config_snapshot["strategy"] == "hybrid"
    assert settings.pipeline_config_snapshot["extract_conversation_threshold"] == 1
    assert settings.pipeline_config_snapshot["l2_interval_seconds"] == 600
    assert settings.pipeline_config_snapshot["persona_interval_seconds"] == 21600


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

    # 当 opencode JSON 存在时，应优先吃 JSON 里的 provider/baseURL/apiKey，而不是环境变量。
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

    # task-specific 配置只覆盖 extract，不应污染 persona 等未单独指定的任务。
    assert settings.text_model_model("extract") == "extract-special"
    assert settings.text_model_base_url("extract") == "http://127.0.0.1:9001/v1"
    assert settings.text_model_api_key("extract") == "extract-key"
    assert settings.text_model_model("persona") == "deepseek-chat"


def test_settings_can_override_recall_strategy_and_limits():
    """Recall 策略和预算应像 Tencent 一样可配置。"""
    settings = Settings(
        DATABASE_URL="mysql+asyncmy://root:pass@localhost:3306/memo",
        ALEMBIC_DATABASE_URL="mysql+pymysql://root:pass@localhost:3306/memo",
        REDIS_URL="redis://:pass@localhost:6379/0",
        OPENAI_API_KEY="env-secret",
        OPENAI_MODEL="deepseek-chat",
        OPENAI_BASE_URL="https://api.deepseek.com/v1",
        EMBEDDING_API_KEY="embedding-secret",
        RECALL_STRATEGY="keyword",
        RECALL_VECTOR_TOP_K=7,
        RECALL_LIMIT_MEMORY=5,
        RECALL_TRACE_ENABLED=False,
    )

    # 这里一次性锁住 recall 配置快照，避免后续改默认预算时悄悄影响外部展示。
    assert settings.recall_strategy == "keyword"
    assert settings.recall_default_limits["memory"] == 5
    assert settings.recall_config_snapshot == {
        "strategy": "keyword",
        "keyword_backend": "like_bm25",
        "vector_top_k": 7,
        "limits": settings.recall_default_limits,
            "trace_enabled": False,
            "context_budget_chars": 6000,
            "bm25": {"index_path": settings.bm25_index_path, "top_k": 50},
            "context_layer_budget_ratios": {
                "persona": 0.18,
                "scenario": 0.22,
            "memory": 0.20,
            "summary": 0.18,
            "raw_chunk": 0.12,
            "task_context": 0.10,
        },
    }


def test_settings_can_describe_recall_keyword_backend():
    """关键词召回后端应独立可配置，方便从 LIKE/BM25 升级到正式 FTS。"""
    settings = Settings(
        DATABASE_URL="mysql+asyncmy://root:pass@localhost:3306/memo",
        ALEMBIC_DATABASE_URL="mysql+pymysql://root:pass@localhost:3306/memo",
        REDIS_URL="redis://:pass@localhost:6379/0",
        OPENAI_API_KEY="env-secret",
        OPENAI_MODEL="deepseek-chat",
        OPENAI_BASE_URL="https://api.deepseek.com/v1",
        EMBEDDING_API_KEY="embedding-secret",
        RECALL_KEYWORD_BACKEND="mysql_fulltext",
    )

    # keyword backend 独立暴露后，排障时才能区分“关键词 lane 开了”和“真正用了 FTS”。
    assert settings.recall_keyword_backend == "mysql_fulltext"
    assert settings.recall_config_snapshot["keyword_backend"] == "mysql_fulltext"


def test_settings_exposes_bm25_index_path():
    """BM25 索引路径默认落在 sandbox，也允许显式覆盖。"""
    settings = Settings(
        DATABASE_URL="mysql+asyncmy://root:pass@localhost:3306/memo",
        ALEMBIC_DATABASE_URL="mysql+pymysql://root:pass@localhost:3306/memo",
        REDIS_URL="redis://:pass@localhost:6379/0",
        OPENAI_API_KEY="env-secret",
        OPENAI_MODEL="deepseek-chat",
        OPENAI_BASE_URL="https://api.deepseek.com/v1",
        EMBEDDING_API_KEY="embedding-secret",
        TARGET_FILE_SANDBOX="/tmp/memo-test",
    )
    override = Settings(
        DATABASE_URL="mysql+asyncmy://root:pass@localhost:3306/memo",
        ALEMBIC_DATABASE_URL="mysql+pymysql://root:pass@localhost:3306/memo",
        REDIS_URL="redis://:pass@localhost:6379/0",
        OPENAI_API_KEY="env-secret",
        OPENAI_MODEL="deepseek-chat",
        OPENAI_BASE_URL="https://api.deepseek.com/v1",
        EMBEDDING_API_KEY="embedding-secret",
        BM25_INDEX_PATH="/tmp/custom-bm25.sqlite3",
    )

    assert settings.bm25_index_path == "/tmp/memo-test/keyword_index/memo_bm25.sqlite3"
    assert settings.recall_config_snapshot["bm25"]["top_k"] == 50
    assert override.bm25_index_path == "/tmp/custom-bm25.sqlite3"


def test_settings_can_override_pipeline_and_agent_tuning():
    """流水线频率、demo 工具轮数和长文本摘要预算都应能从 .env 覆盖。"""
    settings = Settings(
        DATABASE_URL="mysql+asyncmy://root:pass@localhost:3306/memo",
        ALEMBIC_DATABASE_URL="mysql+pymysql://root:pass@localhost:3306/memo",
        REDIS_URL="redis://:pass@localhost:6379/0",
        OPENAI_API_KEY="env-secret",
        OPENAI_MODEL="deepseek-chat",
        OPENAI_BASE_URL="https://api.deepseek.com/v1",
        EMBEDDING_API_KEY="embedding-secret",
        PIPELINE_EXTRACT_CONVERSATION_THRESHOLD=2,
        PIPELINE_L2_MEMORY_THRESHOLD=5,
        PIPELINE_L2_INTERVAL_SECONDS=1800,
        PIPELINE_PERSONA_INTERVAL_SECONDS=43200,
        AGENT_TOOL_MAX_ROUNDS=4,
        AGENT_STREAM_IDLE_TIMEOUT_SECONDS=12.5,
        LONG_TEXT_SUMMARY_CONTEXT_UTILIZATION=0.7,
        LONG_TEXT_SUMMARY_MAX_CARRY_RATIO=0.25,
    )

    # 这组断言锁住“行为配置在 Settings 中可见”，避免调度/摘要/agent 超时继续散落硬编码。
    assert settings.pipeline_config_snapshot["extract_conversation_threshold"] == 2
    assert settings.pipeline_config_snapshot["l2_memory_threshold"] == 5
    assert settings.pipeline_config_snapshot["l2_interval_seconds"] == 1800
    assert settings.pipeline_config_snapshot["persona_interval_seconds"] == 43200
    assert settings.AGENT_TOOL_MAX_ROUNDS == 4
    assert settings.AGENT_STREAM_IDLE_TIMEOUT_SECONDS == 12.5
    assert settings.LONG_TEXT_SUMMARY_CONTEXT_UTILIZATION == 0.7
    assert settings.LONG_TEXT_SUMMARY_MAX_CARRY_RATIO == 0.25
