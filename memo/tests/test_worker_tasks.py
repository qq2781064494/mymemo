"""worker 跟进任务构造测试。"""

from __future__ import annotations

import pytest

from app.workers import tasks as tasks_module


class _FakeQueue:
    """最小假队列，只记录 enqueue 参数。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    def enqueue(self, job_path, *args, **kwargs):
        self.calls.append((job_path, args, kwargs))

        class _Job:
            id = "job-1"

        return _Job()


class _FakeTask:
    """最小任务对象。"""

    def __init__(self, task_id: int) -> None:
        self.id = task_id
        self.payload = {}


class _FakeAsyncSession:
    """最小异步 session 上下文。"""

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


@pytest.mark.asyncio
async def test_create_follow_up_task_for_embed_memory_does_not_require_other_keys(monkeypatch):
    """创建 embed_memory 跟进任务时，不应错误访问 conversation_id 等无关键。"""
    fake_queue = _FakeQueue()
    fake_task = _FakeTask(task_id=1)

    async def fake_create_memo_task(session, task_type, payload, status="queued"):
        return fake_task

    async def fake_get_memo_task(session, task_id):
        return fake_task

    async def fake_update_memo_task(session, task, *, status, payload=None, error_message=None):
        if payload is not None:
            task.payload = payload
        return task

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession())
    monkeypatch.setattr(tasks_module, "create_memo_task", fake_create_memo_task)
    monkeypatch.setattr(tasks_module, "get_memo_task", fake_get_memo_task)
    monkeypatch.setattr(tasks_module, "update_memo_task", fake_update_memo_task)
    monkeypatch.setattr(tasks_module, "get_queue", lambda: fake_queue)

    _, job_id = await tasks_module._create_follow_up_task(
        "embed_memory",
        {"memory_id": 123, "session_id": "s1", "user_id": "u1"},
    )

    assert job_id == "job-1"
    assert fake_queue.calls[0][0] == "app.workers.tasks.embed_memory_task"
    assert fake_queue.calls[0][1] == (123,)


@pytest.mark.asyncio
async def test_create_follow_up_task_for_summarize_event_uses_event_id(monkeypatch):
    """创建 summarize_event 跟进任务时，应只依赖 event_id。"""
    fake_queue = _FakeQueue()
    fake_task = _FakeTask(task_id=2)

    async def fake_create_memo_task(session, task_type, payload, status="queued"):
        return fake_task

    async def fake_get_memo_task(session, task_id):
        return fake_task

    async def fake_update_memo_task(session, task, *, status, payload=None, error_message=None):
        if payload is not None:
            task.payload = payload
        return task

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession())
    monkeypatch.setattr(tasks_module, "create_memo_task", fake_create_memo_task)
    monkeypatch.setattr(tasks_module, "get_memo_task", fake_get_memo_task)
    monkeypatch.setattr(tasks_module, "update_memo_task", fake_update_memo_task)
    monkeypatch.setattr(tasks_module, "get_queue", lambda: fake_queue)

    _, job_id = await tasks_module._create_follow_up_task(
        "summarize_event",
        {"event_id": 88, "session_id": "s1", "user_id": "u1"},
    )

    assert job_id == "job-1"
    assert fake_queue.calls[0][0] == "app.workers.tasks.summarize_event_task"
    assert fake_queue.calls[0][1] == (88,)
