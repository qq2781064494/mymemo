"""Embedding 配置封装。"""

from dataclasses import dataclass

from app.core.config import get_settings


@dataclass(slots=True)
class EmbeddingClientConfig:
    """描述 embedding 服务连接所需的最小配置。"""
    # 这里只保留向量服务真正需要的字段，避免把整个 Settings 对象继续往下透传。
    provider: str
    model: str
    base_url: str
    api_key: str
    timeout_seconds: float


def get_embedding_client() -> EmbeddingClientConfig:
    """从 Settings 组装 embedding 客户端配置对象。"""
    settings = get_settings()
    # 这里故意只返回配置对象，不直接创建网络客户端；
    # 这样向量索引层可以按需要选择 httpx 或其他实现，而配置来源保持一致。
    return EmbeddingClientConfig(
        provider=settings.EMBEDDING_PROVIDER,
        model=settings.EMBEDDING_MODEL,
        base_url=settings.EMBEDDING_BASE_URL,
        api_key=settings.EMBEDDING_API_KEY,
        timeout_seconds=settings.EMBEDDING_TIMEOUT_SECONDS,
    )
