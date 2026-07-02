"""通用提取层使用的文本模型路由包装。"""

from app.integrations.llm import get_text_model_client
from app.integrations.llm import get_text_model_config


def get_extraction_client(task: str):
    """按任务路由返回文本模型客户端。"""
    return get_text_model_client(task)


def get_extraction_model_config(task: str):
    """按任务路由返回文本模型配置。"""
    return get_text_model_config(task)
