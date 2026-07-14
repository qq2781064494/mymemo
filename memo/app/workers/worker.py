"""RQ worker 启动入口。"""

import asyncio
import logging
import os
import platform
import threading
import time
from typing import Any
from uuid import uuid4

from rq import SimpleWorker
from rq import Worker
from rq.job import Job
from rq.registry import DeferredJobRegistry
from rq.registry import ScheduledJobRegistry
from rq.registry import StartedJobRegistry

from app.core.config import get_settings
from app.integrations.redis import get_redis_connection
from app.workers.tasks import recover_interrupted_tasks
from app.workers.tasks import reconcile_running_tasks_task
from app.workers.tasks import retry_failed_tasks_on_startup
from app.workers.tasks import scan_idle_pipeline_states

logger = logging.getLogger(__name__)
RECONCILE_RUNNING_JOB_PATH = "app.workers.tasks.reconcile_running_tasks_task"


def _pick_worker_class() -> type[Worker]:
    """按运行环境选择 worker 类型，避免 macOS 本地开发时 fork 崩溃。"""
    mode = os.getenv("RQ_WORKER_MODE", "").strip().lower()
    # 显式环境变量优先，方便线上和本地在不改代码的前提下强制切换 worker 形态。
    if mode == "simple":
        return SimpleWorker
    if mode == "fork":
        return Worker
    # macOS 下默认使用 SimpleWorker，避免 Objective-C 运行时在 fork 后崩溃。
    if platform.system() == "Darwin":
        return SimpleWorker
    return Worker


def _is_reconcile_running_job(job: Job | None) -> bool:
    """判断一个 RQ job 是否就是 running 对账任务。"""
    return bool(job and getattr(job, "func_name", None) == RECONCILE_RUNNING_JOB_PATH)


def _has_active_reconcile_job(queue: Any) -> bool:
    """检查队列或 registry 中是否已有 queued/running/deferred/scheduled 的对账任务。"""
    for job_id in queue.get_job_ids():
        if _is_reconcile_running_job(queue.fetch_job(job_id)):
            return True
    for registry_cls in (StartedJobRegistry, DeferredJobRegistry, ScheduledJobRegistry):
        registry = registry_cls(queue=queue)
        for job_id in registry.get_job_ids(cleanup=False):
            if _is_reconcile_running_job(queue.fetch_job(job_id)):
                return True
    return False


def _enqueue_periodic_reconcile_once(*, queue: Any, connection: Any, settings: Any) -> bool:
    """在持有 Redis 锁时尝试入队一次 running 对账任务。"""
    if _has_active_reconcile_job(queue):
        return False
    queue.enqueue(
        RECONCILE_RUNNING_JOB_PATH,
        reason="worker_periodic_reconcile_running",
        stale_seconds=settings.RUNNING_TASK_RECONCILE_STALE_SECONDS,
        limit=settings.RUNNING_TASK_RECONCILE_LIMIT,
    )
    return True


def _maybe_enqueue_periodic_reconcile(*, queue: Any, connection: Any, settings: Any) -> bool:
    """拿到 Redis 锁后尝试入队一次 reconcile job；拿不到锁时直接跳过。"""
    interval = max(1, int(settings.RUNNING_TASK_RECONCILE_INTERVAL_SECONDS))
    lock_ttl = max(interval * 2, 10)
    lock_key = f"memo:reconcile_running:{settings.RQ_QUEUE_NAME}:lock"
    token = uuid4().hex
    acquired = False
    try:
        acquired = bool(connection.set(lock_key, token, ex=lock_ttl, nx=True))
        if not acquired:
            return False
        return _enqueue_periodic_reconcile_once(queue=queue, connection=connection, settings=settings)
    finally:
        if acquired and connection.get(lock_key) == token.encode("utf-8"):
            connection.delete(lock_key)


def _start_periodic_reconcile_thread(*, queue: Any, connection: Any, settings: Any) -> threading.Thread | None:
    """启动一个只负责周期入队 reconcile job 的后台线程。"""
    if not settings.RUNNING_TASK_RECONCILE_ENABLED:
        return None

    interval = max(1, int(settings.RUNNING_TASK_RECONCILE_INTERVAL_SECONDS))

    def _loop() -> None:
        while True:
            time.sleep(interval)
            try:
                _maybe_enqueue_periodic_reconcile(queue=queue, connection=connection, settings=settings)
            except Exception:  # pragma: no cover - 周期线程异常只记日志，不影响主 worker
                logger.exception("Failed to enqueue periodic reconcile-running job.")

    thread = threading.Thread(
        target=_loop,
        name="memo-reconcile-running-scheduler",
        daemon=True,
    )
    thread.start()
    return thread


def run_worker() -> None:
    """启动默认队列的 worker 进程。"""
    settings = get_settings()
    connection = get_redis_connection()
    worker_class = _pick_worker_class()
    # 启动前先把上一次异常退出留下的 running 任务收口，避免流水线状态假卡住。
    asyncio.run(recover_interrupted_tasks())
    # 如果用户修好了模型配置/余额/本地服务，重启 worker 时自动补跑少量 failed 主链任务。
    asyncio.run(retry_failed_tasks_on_startup())
    # 再做一次 idle timeout 扫描：如果用户停在某轮后 worker 才启动，也能补发 L1 提取。
    asyncio.run(scan_idle_pipeline_states(reason="worker_startup_idle_scan"))
    # RQ 2.x 已不再推荐使用顶层 Connection 上下文，这里直接把 Redis 连接传给 Worker。
    # 真正消费任务的仍是标准 RQ worker；前面的 recover/idle-scan 只是启动期收口动作。
    worker = worker_class([settings.RQ_QUEUE_NAME], connection=connection)
    # 周期线程只负责“往队列里投一个 reconcile job”，不直接碰业务数据库状态。
    _start_periodic_reconcile_thread(queue=worker.queues[0], connection=connection, settings=settings)
    worker.work()


if __name__ == "__main__":
    run_worker()
