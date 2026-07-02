"""RQ 队列入口。"""

from rq import Queue

from app.core.config import get_settings
from app.integrations.redis import get_redis_connection


def get_queue() -> Queue:
    """创建默认队列实例，供后台提取任务入队。"""
    settings = get_settings()
    return Queue(name=settings.RQ_QUEUE_NAME, connection=get_redis_connection())
