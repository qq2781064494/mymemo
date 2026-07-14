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

    # provider/model/base_url/api_key 负责“连到哪”和“用哪个模型”，
    # context/output window 则是上层做 prompt 裁剪和长文本分块的依据。
    provider: str
    model: str
    base_url: str
    api_key: str
    context_window: int
    output_window: int


def get_text_model_config(task: TextModelTask) -> TextModelConfig:
    """按任务读取文本模型配置。"""
    settings = get_settings()
    # 不同任务允许路由到不同模型：比如 extract/scenario/persona 可以独立调参，
    # 这里统一从 Settings 解析，避免业务层自己拼 provider/base_url/model。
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
    # 客户端只关心协议入口和鉴权；真正的模型名、上下文窗等仍通过 config 暴露给上层。
    return AsyncOpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
    )


def get_all_text_model_configs() -> dict[str, dict[str, str]]:
    """返回页面观察台可直接展示的全部文本模型路由。"""
    tasks: tuple[TextModelTask, ...] = ("agent_chat", "extract", "scenario", "persona", "long_text_summary")
    # 这里返回的是“当前路由快照”，适合诊断面板和配置检查；
    # 它不创建客户端，也不触发任何真实网络请求。
    return {task: asdict(get_text_model_config(task)) for task in tasks}
