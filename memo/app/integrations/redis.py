"""Redis 连接入口。"""

from redis import Redis

from app.core.config import get_settings


def get_redis_connection() -> Redis:
    """基于配置创建 Redis 连接。"""
    settings = get_settings()
    # 每次都从当前 Settings 取 URL，避免队列层把 Redis 地址散落硬编码在别处。
    # 连接对象本身保持轻量创建，真正的网络交互发生在后续命令执行阶段。
    return Redis.from_url(settings.REDIS_URL)


def ping_redis() -> bool:
    """执行 Redis ping，供探活或调试使用。"""
    try:
        return bool(get_redis_connection().ping())
    except Exception:
        # 探活接口只回答“现在通不通”，不把底层异常向上抛给诊断页面。
        return False
