"""worker 入口的周期 reconcile 调度测试。"""

from __future__ import annotations

from types import SimpleNamespace

from app.workers import worker as worker_module


class _FakeConnection:
    """最小 Redis 连接桩，只覆盖周期锁所需接口。"""

    def __init__(self, *, acquire_lock: bool = True) -> None:
        self.acquire_lock = acquire_lock
        self.lock_value: bytes | None = None
        self.deleted_keys: list[str] = []

    def set(self, key, value, ex=None, nx=None):
        if not self.acquire_lock:
            return False
        self.lock_value = str(value).encode("utf-8")
        return True

    def get(self, key):
        return self.lock_value

    def delete(self, key):
        self.deleted_keys.append(key)
        self.lock_value = None


class _FakeQueue:
    """最小队列桩，记录 enqueue 调用。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def enqueue(self, job_path, **kwargs):
        self.calls.append((job_path, kwargs))
        return SimpleNamespace(id="job-reconcile")


def test_maybe_enqueue_periodic_reconcile_skips_when_lock_not_acquired(monkeypatch):
    """多 worker 并发下，拿不到锁的实例应直接跳过，不重复入队。"""
    queue = _FakeQueue()
    connection = _FakeConnection(acquire_lock=False)
    settings = SimpleNamespace(
        RUNNING_TASK_RECONCILE_INTERVAL_SECONDS=60,
        RUNNING_TASK_RECONCILE_STALE_SECONDS=60,
        RUNNING_TASK_RECONCILE_LIMIT=100,
        RQ_QUEUE_NAME="memo",
    )

    monkeypatch.setattr(worker_module, "_enqueue_periodic_reconcile_once", lambda **kwargs: True)

    enqueued = worker_module._maybe_enqueue_periodic_reconcile(queue=queue, connection=connection, settings=settings)

    assert enqueued is False
    assert queue.calls == []


def test_enqueue_periodic_reconcile_once_skips_when_active_job_exists(monkeypatch):
    """队列里已有 queued/running 的 reconcile job 时，不应继续堆积同类任务。"""
    queue = _FakeQueue()
    connection = _FakeConnection()
    settings = SimpleNamespace(
        RUNNING_TASK_RECONCILE_STALE_SECONDS=60,
        RUNNING_TASK_RECONCILE_LIMIT=100,
    )

    monkeypatch.setattr(worker_module, "_has_active_reconcile_job", lambda queue: True)

    enqueued = worker_module._enqueue_periodic_reconcile_once(queue=queue, connection=connection, settings=settings)

    assert enqueued is False
    assert queue.calls == []


def test_enqueue_periodic_reconcile_once_enqueues_reconcile_job(monkeypatch):
    """没有活跃 reconcile 任务时，应按固定参数入队新的对账任务。"""
    queue = _FakeQueue()
    connection = _FakeConnection()
    settings = SimpleNamespace(
        RUNNING_TASK_RECONCILE_STALE_SECONDS=120,
        RUNNING_TASK_RECONCILE_LIMIT=33,
    )

    monkeypatch.setattr(worker_module, "_has_active_reconcile_job", lambda queue: False)

    enqueued = worker_module._enqueue_periodic_reconcile_once(queue=queue, connection=connection, settings=settings)

    assert enqueued is True
    assert queue.calls == [
        (
            worker_module.RECONCILE_RUNNING_JOB_PATH,
            {
                "reason": "worker_periodic_reconcile_running",
                "stale_seconds": 120,
                "limit": 33,
            },
        )
    ]
