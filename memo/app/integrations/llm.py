"""统一文本模型路由层：按任务返回对应的 OpenAI-compatible 客户端。"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from typing import Literal

from openai import AsyncOpenAI

from app.core.config import get_settings


TextModelTask = Literal["agent_chat", "extract", "scenario", "persona", "long_text_summary"]


@dataclass(slots=True)
class TextModelConfig:
    """单个文本任务当前使用的模型配置。"""

    provider: str
    model: str
    base_url: str
    api_key: str
    context_window: int
    output_window: int


def get_text_model_config(task: TextModelTask) -> TextModelConfig:
    """按任务读取文本模型配置。"""
    settings = get_settings()
    config = settings.text_model_config(task)
    return TextModelConfig(
        provider=config["provider"],
        model=config["model"],
        base_url=config["base_url"],
        api_key=config["api_key"],
        context_window=int(config.get("context_window") or 0),
        output_window=int(config.get("output_window") or 0),
    )


def get_text_model_client(task: TextModelTask) -> AsyncOpenAI:
    """按任务返回异步 OpenAI-compatible 客户端。"""
    config = get_text_model_config(task)
    return AsyncOpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
    )


def get_all_text_model_configs() -> dict[str, dict[str, str]]:
    """返回页面观察台可直接展示的全部文本模型路由。"""
    tasks: tuple[TextModelTask, ...] = ("agent_chat", "extract", "scenario", "persona", "long_text_summary")
    return {task: asdict(get_text_model_config(task)) for task in tasks}


def get_llm_client(task: TextModelTask = "agent_chat") -> AsyncOpenAI:
    """兼容旧接口：默认返回 agent_chat 路由客户端。"""
    return get_text_model_client(task)
