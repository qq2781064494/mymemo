"""统一配置入口：支持 `.env` 和 opencode JSON 两套配置来源。"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """项目配置对象，负责承接 .env 和环境变量。"""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    APP_ENV: str = "local"
    APP_NAME: str = "memo"
    DEBUG: bool = True

    DATABASE_URL: str
    ALEMBIC_DATABASE_URL: str

    REDIS_URL: str
    RQ_QUEUE_NAME: str = "memo"

    OPENAI_MODEL: str = "deepseek-chat"
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.deepseek.com/v1"
    OPENCODE_CONFIG_PATH: str = ""
    OPENCODE_MODEL: str = ""

    TEXT_MODEL_DEFAULT_PROVIDER: str = ""
    TEXT_MODEL_DEFAULT_MODEL: str = ""
    TEXT_MODEL_DEFAULT_BASE_URL: str = ""
    TEXT_MODEL_DEFAULT_API_KEY: str = ""
    TEXT_MODEL_DEFAULT_CONTEXT_WINDOW: int = 0
    TEXT_MODEL_DEFAULT_OUTPUT_WINDOW: int = 0

    TEXT_MODEL_AGENT_CHAT_PROVIDER: str = ""
    TEXT_MODEL_AGENT_CHAT_MODEL: str = ""
    TEXT_MODEL_AGENT_CHAT_BASE_URL: str = ""
    TEXT_MODEL_AGENT_CHAT_API_KEY: str = ""
    TEXT_MODEL_AGENT_CHAT_CONTEXT_WINDOW: int = 0
    TEXT_MODEL_AGENT_CHAT_OUTPUT_WINDOW: int = 0

    TEXT_MODEL_EXTRACT_PROVIDER: str = ""
    TEXT_MODEL_EXTRACT_MODEL: str = ""
    TEXT_MODEL_EXTRACT_BASE_URL: str = ""
    TEXT_MODEL_EXTRACT_API_KEY: str = ""
    TEXT_MODEL_EXTRACT_CONTEXT_WINDOW: int = 0
    TEXT_MODEL_EXTRACT_OUTPUT_WINDOW: int = 0

    TEXT_MODEL_SCENARIO_PROVIDER: str = ""
    TEXT_MODEL_SCENARIO_MODEL: str = ""
    TEXT_MODEL_SCENARIO_BASE_URL: str = ""
    TEXT_MODEL_SCENARIO_API_KEY: str = ""
    TEXT_MODEL_SCENARIO_CONTEXT_WINDOW: int = 0
    TEXT_MODEL_SCENARIO_OUTPUT_WINDOW: int = 0

    TEXT_MODEL_PERSONA_PROVIDER: str = ""
    TEXT_MODEL_PERSONA_MODEL: str = ""
    TEXT_MODEL_PERSONA_BASE_URL: str = ""
    TEXT_MODEL_PERSONA_API_KEY: str = ""
    TEXT_MODEL_PERSONA_CONTEXT_WINDOW: int = 0
    TEXT_MODEL_PERSONA_OUTPUT_WINDOW: int = 0

    TEXT_MODEL_LONG_TEXT_SUMMARY_PROVIDER: str = ""
    TEXT_MODEL_LONG_TEXT_SUMMARY_MODEL: str = ""
    TEXT_MODEL_LONG_TEXT_SUMMARY_BASE_URL: str = ""
    TEXT_MODEL_LONG_TEXT_SUMMARY_API_KEY: str = ""
    TEXT_MODEL_LONG_TEXT_SUMMARY_CONTEXT_WINDOW: int = 0
    TEXT_MODEL_LONG_TEXT_SUMMARY_OUTPUT_WINDOW: int = 0

    EMBEDDING_PROVIDER: str = "mlx"
    EMBEDDING_MODEL: str = "Qwen3-Embedding-0.6B-4bit-DWQ"
    EMBEDDING_BASE_URL: str = "http://127.0.0.1:8000/v1"
    EMBEDDING_API_KEY: str = ""
    EMBEDDING_TIMEOUT_SECONDS: float = 30.0

    TARGET_FILE_SANDBOX: str = "/tmp/memo"

    MILVUS_HOST: str = "127.0.0.1"
    MILVUS_PORT: int = 19530
    MILVUS_COLLECTION_NAME: str = "memo_vector_docs"
    MILVUS_METRIC_TYPE: str = "COSINE"
    MILVUS_INDEX_TYPE: str = "AUTOINDEX"
    MILVUS_CONSISTENCY_LEVEL: str = "Session"
    VECTOR_DEDUPE_MEMORY_THRESHOLD: float = 0.90
    VECTOR_DEDUPE_SCENARIO_THRESHOLD: float = 0.88
    VECTOR_DEDUPE_PERSONA_THRESHOLD: float = 0.92

    @property
    def is_local(self) -> bool:
        return self.APP_ENV == "local"

    @property
    def database_url_async(self) -> str:
        return self.DATABASE_URL

    @property
    def database_url_sync(self) -> str:
        return self.ALEMBIC_DATABASE_URL

    def _candidate_opencode_paths(self) -> list[Path]:
        """给 opencode 配置提供一组常见查找路径。"""
        candidates: list[Path] = []
        if self.OPENCODE_CONFIG_PATH:
            candidates.append(Path(self.OPENCODE_CONFIG_PATH).expanduser())
        candidates.extend(
            [
                Path.cwd() / "config.json",
                Path.cwd() / "opencode.config.json",
                Path.home() / ".config" / "opencode" / "config.json",
                Path.home() / ".opencode" / "config.json",
            ]
        )
        return candidates

    @property
    def opencode_config(self) -> dict[str, Any] | None:
        """读取 opencode 配置文件；没有找到时返回空。"""
        for candidate in self._candidate_opencode_paths():
            if not candidate.exists() or not candidate.is_file():
                continue
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
        return None

    @property
    def _opencode_openai_section(self) -> dict[str, Any] | None:
        """抽取 provider.openai 节点，减少业务层反复判空。"""
        config = self.opencode_config or {}
        provider = config.get("provider") or {}
        openai_section = provider.get("openai")
        return openai_section if isinstance(openai_section, dict) else None

    @property
    def _opencode_model_name(self) -> str | None:
        """优先从显式指定的模型名取值，否则从配置文件里选一个可用模型。"""
        openai_section = self._opencode_openai_section
        if not openai_section:
            return None

        models = openai_section.get("models") or {}
        if not isinstance(models, dict) or not models:
            return None

        preferred_names = [self.OPENCODE_MODEL, self.OPENAI_MODEL, "codex-mini-latest", "gpt-5.3-codex"]
        for name in preferred_names:
            if name and name in models:
                return name
        return next(iter(models.keys()))

    @property
    def llm_provider(self) -> str:
        return self.text_model_provider("agent_chat")

    @property
    def llm_model(self) -> str:
        return self.text_model_model("agent_chat")

    @property
    def llm_api_key(self) -> str:
        return self.text_model_api_key("agent_chat")

    @property
    def llm_base_url(self) -> str:
        return self.text_model_base_url("agent_chat")

    def _fallback_default_provider(self) -> str:
        """推断默认文本模型 provider。"""
        openai_section = self._opencode_openai_section
        if openai_section:
            return "openai-compatible"
        if "deepseek" in self.OPENAI_BASE_URL:
            return "deepseek"
        return "openai-compatible"

    def _default_text_model_config(self) -> dict[str, str]:
        """默认文本模型配置：优先使用显式 TEXT_MODEL_DEFAULT_*，再回退旧配置。"""
        return {
            "provider": self.TEXT_MODEL_DEFAULT_PROVIDER or self._fallback_default_provider(),
            "model": self.TEXT_MODEL_DEFAULT_MODEL or (self._opencode_model_name or self.OPENAI_MODEL),
            "base_url": self.TEXT_MODEL_DEFAULT_BASE_URL or self._fallback_default_base_url(),
            "api_key": self.TEXT_MODEL_DEFAULT_API_KEY or self._fallback_default_api_key(),
        }

    def _fallback_default_api_key(self) -> str:
        """旧配置兼容：从 opencode/openai 配置里取默认 key。"""
        openai_section = self._opencode_openai_section or {}
        options = openai_section.get("options") or {}
        api_key = options.get("apiKey")
        return str(api_key) if api_key else self.OPENAI_API_KEY

    def _fallback_default_base_url(self) -> str:
        """旧配置兼容：从 opencode/openai 配置里取默认 base_url。"""
        openai_section = self._opencode_openai_section or {}
        options = openai_section.get("options") or {}
        base_url = options.get("baseURL")
        return str(base_url) if base_url else self.OPENAI_BASE_URL

    def _task_text_model_override(self, task: str) -> dict[str, str]:
        """读取某个任务的显式覆盖配置。"""
        prefix = f"TEXT_MODEL_{task.upper()}_"
        return {
            "provider": str(getattr(self, f"{prefix}PROVIDER", "") or ""),
            "model": str(getattr(self, f"{prefix}MODEL", "") or ""),
            "base_url": str(getattr(self, f"{prefix}BASE_URL", "") or ""),
            "api_key": str(getattr(self, f"{prefix}API_KEY", "") or ""),
            "context_window": int(getattr(self, f"{prefix}CONTEXT_WINDOW", 0) or 0),
            "output_window": int(getattr(self, f"{prefix}OUTPUT_WINDOW", 0) or 0),
        }

    def _model_limits_from_opencode(self, model_name: str | None) -> dict[str, int]:
        """如果 opencode 配置里带了模型上下文限制，就优先复用它。"""
        if not model_name:
            return {"context_window": 0, "output_window": 0}
        openai_section = self._opencode_openai_section or {}
        models = openai_section.get("models") or {}
        model_info = models.get(model_name) or {}
        limit_info = model_info.get("limit") or {}
        return {
            "context_window": int(limit_info.get("context") or 0),
            "output_window": int(limit_info.get("output") or 0),
        }

    def text_model_config(self, task: str) -> dict[str, str]:
        """按任务返回文本模型路由配置。"""
        default_config = self._default_text_model_config()
        default_limits = {
            "context_window": self.TEXT_MODEL_DEFAULT_CONTEXT_WINDOW,
            "output_window": self.TEXT_MODEL_DEFAULT_OUTPUT_WINDOW,
        }
        if not default_limits["context_window"] or not default_limits["output_window"]:
            opencode_limits = self._model_limits_from_opencode(default_config["model"])
            default_limits["context_window"] = default_limits["context_window"] or opencode_limits["context_window"]
            default_limits["output_window"] = default_limits["output_window"] or opencode_limits["output_window"]
        override = self._task_text_model_override(task)
        config = {
            "provider": override["provider"] or default_config["provider"],
            "model": override["model"] or default_config["model"],
            "base_url": override["base_url"] or default_config["base_url"],
            "api_key": override["api_key"] or default_config["api_key"],
            "context_window": override["context_window"] or default_limits["context_window"],
            "output_window": override["output_window"] or default_limits["output_window"],
        }
        if task == "long_text_summary":
            config["provider"] = override["provider"] or self.TEXT_MODEL_LONG_TEXT_SUMMARY_PROVIDER or "openai-compatible"
            config["model"] = override["model"] or self.TEXT_MODEL_LONG_TEXT_SUMMARY_MODEL or "Qwen3.5-9B-MLX-4bit"
            config["base_url"] = override["base_url"] or self.TEXT_MODEL_LONG_TEXT_SUMMARY_BASE_URL or self.EMBEDDING_BASE_URL
            config["api_key"] = override["api_key"] or self.TEXT_MODEL_LONG_TEXT_SUMMARY_API_KEY or self.EMBEDDING_API_KEY
            summary_limits = self._model_limits_from_opencode(config["model"])
            config["context_window"] = override["context_window"] or self.TEXT_MODEL_LONG_TEXT_SUMMARY_CONTEXT_WINDOW or summary_limits["context_window"]
            config["output_window"] = override["output_window"] or self.TEXT_MODEL_LONG_TEXT_SUMMARY_OUTPUT_WINDOW or summary_limits["output_window"]
        return config

    def text_model_provider(self, task: str) -> str:
        """返回某个任务当前使用的 provider。"""
        return self.text_model_config(task)["provider"]

    def text_model_model(self, task: str) -> str:
        """返回某个任务当前使用的模型名。"""
        return self.text_model_config(task)["model"]

    def text_model_base_url(self, task: str) -> str:
        """返回某个任务当前使用的服务地址。"""
        return self.text_model_config(task)["base_url"]

    def text_model_api_key(self, task: str) -> str:
        """返回某个任务当前使用的鉴权 key。"""
        return self.text_model_config(task)["api_key"]

    @property
    def milvus_uri(self) -> str:
        return f"http://{self.MILVUS_HOST}:{self.MILVUS_PORT}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回单例配置，避免反复解析环境变量。"""
    return Settings()
