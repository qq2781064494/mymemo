"""统一配置入口：支持 `.env` 和 opencode JSON 两套配置来源。"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """项目配置对象，负责承接 .env 和环境变量。"""
    # 这里把所有运行时依赖都集中成一个 Settings，目的是让业务层只关心“拿配置”，
    # 不需要知道值究竟来自 .env、环境变量还是 opencode JSON。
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
    RECALL_STRATEGY: str = "hybrid"
    RECALL_KEYWORD_BACKEND: str = "like_bm25"
    RECALL_VECTOR_TOP_K: int = 20
    RECALL_LIMIT_PERSONA: int = 1
    RECALL_LIMIT_SCENARIO: int = 2
    RECALL_LIMIT_MEMORY: int = 3
    RECALL_LIMIT_SUMMARY: int = 3
    RECALL_LIMIT_RAW_CHUNK: int = 4
    RECALL_TRACE_ENABLED: bool = True
    RECALL_CONTEXT_BUDGET_CHARS: int = 6000
    BM25_INDEX_PATH: str = ""
    BM25_TOP_K: int = 50

    # Pipeline 调度参数：控制 L1/L2/L3 什么时候从后台渐进沉淀。
    # 这些值以前散落在 pipeline.py 里，放到 Settings 后就能直接通过 .env 调参。
    PIPELINE_EXTRACT_CONVERSATION_THRESHOLD: int = 1
    PIPELINE_WARMUP_TURN_LIMIT: int = 4
    PIPELINE_WARMUP_L2_MEMORY_THRESHOLD: int = 1
    PIPELINE_L2_MEMORY_THRESHOLD: int = 3
    PIPELINE_L2_INTERVAL_SECONDS: int = 600
    PIPELINE_PERSONA_SCENARIO_THRESHOLD: int = 1
    PIPELINE_PERSONA_INTERVAL_SECONDS: int = 21600
    PIPELINE_L1_IDLE_TIMEOUT_SECONDS: int = 600
    PIPELINE_IDLE_SCAN_LIMIT: int = 100
    RUNNING_TASK_RECONCILE_ENABLED: bool = True
    RUNNING_TASK_RECONCILE_INTERVAL_SECONDS: int = 60
    RUNNING_TASK_RECONCILE_STALE_SECONDS: int = 60
    RUNNING_TASK_RECONCILE_LIMIT: int = 100

    # Demo agent 行为参数：只影响本地可观察 demo，不改变 memo 内核语义。
    AGENT_TOOL_MAX_ROUNDS: int = 2
    AGENT_FINAL_RESPONSE_TIMEOUT_SECONDS: float = 45.0
    AGENT_STREAM_IDLE_TIMEOUT_SECONDS: float = 20.0

    # 长文本滚动摘要预算参数：上下文窗口仍优先来自模型配置，这里只配置估算策略。
    LONG_TEXT_SUMMARY_CONTEXT_UTILIZATION: float = 0.55
    LONG_TEXT_SUMMARY_CHARS_PER_TOKEN: float = 1.2
    LONG_TEXT_SUMMARY_MIN_INPUT_CHARS: int = 2000
    LONG_TEXT_SUMMARY_MIN_CARRY_CHARS: int = 500
    LONG_TEXT_SUMMARY_MAX_CARRY_RATIO: float = 0.3

    @property
    def is_local(self) -> bool:
        return self.APP_ENV == "local"

    @property
    def database_url_async(self) -> str:
        # 业务主链统一走异步 URL；单独包一层属性，后续替换驱动时调用方不用改名。
        return self.DATABASE_URL

    @property
    def database_url_sync(self) -> str:
        # Alembic 和部分同步检查脚本仍需同步 URL，因此与业务异步连接显式分开。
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
        # 返回的是按优先级排序的候选列表；后续读取逻辑会取第一个可解析的文件。
        return candidates

    @property
    def opencode_config(self) -> dict[str, Any] | None:
        """读取 opencode 配置文件；没有找到时返回空。"""
        for candidate in self._candidate_opencode_paths():
            if not candidate.exists() or not candidate.is_file():
                continue
            try:
                # 配置源允许有多个候选路径；这里取第一个能成功解析的文件，
                # 目的是兼容本地开发、仓库内配置和用户目录配置。
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                # 单个候选文件坏掉时继续尝试下一个路径，避免整个配置系统被一份脏 JSON 卡住。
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

        # preferred_names 体现“显式指定 > 旧 OPENAI_MODEL > 已知默认候选 > 任意可用模型”的回退顺序。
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
            # 只要 opencode 里出现 openai provider，就统一按 openai-compatible 处理协议层。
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
        # 这里统一按命名约定拼字段，避免每新增一个 task 都复制一套 if/else。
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
            # 没有模型名时直接回 0，后续由业务层自己的 fallback 预算接管。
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
            # 默认上下文窗没显式配时，优先复用 opencode 模型自带的 limit 信息，
            # 避免业务层拿到全 0 窗口后无法判断预算。
            opencode_limits = self._model_limits_from_opencode(default_config["model"])
            default_limits["context_window"] = default_limits["context_window"] or opencode_limits["context_window"]
            default_limits["output_window"] = default_limits["output_window"] or opencode_limits["output_window"]
        override = self._task_text_model_override(task)
        # 通常任务级覆盖优先级最高，其次是 TEXT_MODEL_DEFAULT_*，最后才回退旧 OPENAI/opencode 配置。
        config = {
            "provider": override["provider"] or default_config["provider"],
            "model": override["model"] or default_config["model"],
            "base_url": override["base_url"] or default_config["base_url"],
            "api_key": override["api_key"] or default_config["api_key"],
            "context_window": override["context_window"] or default_limits["context_window"],
            "output_window": override["output_window"] or default_limits["output_window"],
        }
        if task == "long_text_summary":
            # 长文本摘要允许单独走更便宜或更擅长长上下文的模型，
            # 因此这里专门保留一套 summary 路由回退链。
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
        # 这些细分 accessor 主要服务老调用方和模板代码，避免大家都手写 dict 下标。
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
    def recall_strategy(self) -> str:
        """返回 recall 策略，兼容 Tencent 的 keyword / embedding / hybrid 思路。"""
        strategy = (self.RECALL_STRATEGY or "hybrid").strip().lower()
        return strategy if strategy in {"keyword", "embedding", "hybrid"} else "hybrid"

    @property
    def recall_keyword_backend(self) -> str:
        """返回关键词召回后端类型。

        `like_bm25` 是当前默认实现：SQL LIKE 先取候选，再用本地轻量 BM25
        重排。后续接 MySQL FULLTEXT、Tantivy、Whoosh 时，只需要把这里改成
        `mysql_fulltext` / `external_bm25`，主 recall trace 仍然沿用同一套字段。
        """
        backend = (self.RECALL_KEYWORD_BACKEND or "like_bm25").strip().lower()
        allowed = {"like_bm25", "mysql_fulltext", "external_bm25", "disabled"}
        return backend if backend in allowed else "like_bm25"

    @property
    def bm25_index_path(self) -> str:
        """返回本地 BM25 检索副本路径。"""
        if self.BM25_INDEX_PATH:
            return self.BM25_INDEX_PATH
        return str(Path(self.TARGET_FILE_SANDBOX) / "keyword_index" / "memo_bm25.sqlite3")

    @property
    def recall_default_limits(self) -> dict[str, int]:
        """返回各层默认召回预算，避免 top-k 分散硬编码在 recall 主链里。"""
        return {
            "persona": max(0, self.RECALL_LIMIT_PERSONA),
            "scenario": max(0, self.RECALL_LIMIT_SCENARIO),
            "memory": max(0, self.RECALL_LIMIT_MEMORY),
            "conversation_summary": max(0, self.RECALL_LIMIT_SUMMARY),
            "conversation_chunk": max(0, self.RECALL_LIMIT_RAW_CHUNK),
        }

    @property
    def recall_config_snapshot(self) -> dict[str, object]:
        """给 Demo/诊断导出展示当前 recall 策略。"""
        # 这里返回的是“可展示快照”，故意保留稳定字段名，方便 CLI、Demo、导出复用。
        return {
            "strategy": self.recall_strategy,
            "keyword_backend": self.recall_keyword_backend,
            "vector_top_k": self.RECALL_VECTOR_TOP_K,
            "limits": self.recall_default_limits,
            "trace_enabled": self.RECALL_TRACE_ENABLED,
            "context_budget_chars": self.RECALL_CONTEXT_BUDGET_CHARS,
            "bm25": {"index_path": self.bm25_index_path, "top_k": self.BM25_TOP_K},
            "context_layer_budget_ratios": {
                "persona": 0.18,
                "scenario": 0.22,
                "memory": 0.20,
                "summary": 0.18,
                "raw_chunk": 0.12,
                "task_context": 0.10,
            },
        }

    @property
    def pipeline_config_snapshot(self) -> dict[str, object]:
        """给 Demo/诊断导出展示当前 L1/L2/L3 调度阈值。"""
        return {
            "extract_conversation_threshold": max(1, self.PIPELINE_EXTRACT_CONVERSATION_THRESHOLD),
            "warmup_turn_limit": max(0, self.PIPELINE_WARMUP_TURN_LIMIT),
            "warmup_l2_memory_threshold": max(1, self.PIPELINE_WARMUP_L2_MEMORY_THRESHOLD),
            "l2_memory_threshold": max(1, self.PIPELINE_L2_MEMORY_THRESHOLD),
            "l2_interval_seconds": max(0, self.PIPELINE_L2_INTERVAL_SECONDS),
            "persona_scenario_threshold": max(1, self.PIPELINE_PERSONA_SCENARIO_THRESHOLD),
            "persona_interval_seconds": max(0, self.PIPELINE_PERSONA_INTERVAL_SECONDS),
            "l1_idle_timeout_seconds": max(0, self.PIPELINE_L1_IDLE_TIMEOUT_SECONDS),
            "idle_scan_limit": max(1, self.PIPELINE_IDLE_SCAN_LIMIT),
        }

    @property
    def milvus_uri(self) -> str:
        # 把 host/port 收敛成单一 URI，减少向量层自己拼接协议地址时出错。
        return f"http://{self.MILVUS_HOST}:{self.MILVUS_PORT}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回单例配置，避免反复解析环境变量。"""
    # 配置对象在进程内缓存成单例，减少每次调用都重新读 .env / JSON 的开销。
    return Settings()
