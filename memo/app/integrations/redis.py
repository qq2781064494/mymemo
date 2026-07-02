"""Redis 连接入口。"""

from redis import Redis

from app.core.config import get_settings


def get_redis_connection() -> Redis:
    """基于配置创建 Redis 连接。"""
    settings = get_settings()
    return Redis.from_url(settings.REDIS_URL)


def ping_redis() -> bool:
    """执行 Redis ping，供探活或调试使用。"""
    try:
        return bool(get_redis_connection().ping())
    except Exception:
        return False
