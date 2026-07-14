"""RQ 队列入口。"""

from rq import Queue

from app.core.config import get_settings
from app.integrations.redis import get_redis_connection


def get_queue() -> Queue:
    """创建默认队列实例，供后台提取任务入队。"""
    settings = get_settings()
    # 这里每次按当前配置取 Queue，避免把 queue name 或 redis 连接硬编码在业务层。
    # 调用方只需要关心“往默认任务通道入队”，不需要知道 Redis/RQ 的装配细节。
    # 如果未来拆多条队列，这里仍然是集中切换入口，业务层不用逐处改构造代码。
    return Queue(name=settings.RQ_QUEUE_NAME, connection=get_redis_connection())
