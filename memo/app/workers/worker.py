"""RQ worker 启动入口。"""

import os
import platform

from rq import SimpleWorker
from rq import Worker

from app.integrations.redis import get_redis_connection
from app.core.config import get_settings


def _pick_worker_class() -> type[Worker]:
    """按运行环境选择 worker 类型，避免 macOS 本地开发时 fork 崩溃。"""
    mode = os.getenv("RQ_WORKER_MODE", "").strip().lower()
    if mode == "simple":
        return SimpleWorker
    if mode == "fork":
        return Worker
    # macOS 下默认使用 SimpleWorker，避免 Objective-C 运行时在 fork 后崩溃。
    if platform.system() == "Darwin":
        return SimpleWorker
    return Worker


def run_worker() -> None:
    """启动默认队列的 worker 进程。"""
    settings = get_settings()
    connection = get_redis_connection()
    worker_class = _pick_worker_class()
    # RQ 2.x 已不再推荐使用顶层 Connection 上下文，这里直接把 Redis 连接传给 Worker。
    worker = worker_class([settings.RQ_QUEUE_NAME], connection=connection)
    worker.work()


if __name__ == "__main__":
    run_worker()
