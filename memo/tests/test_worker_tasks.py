"""worker 跟进任务构造测试。"""

from __future__ import annotations

from datetime import UTC
from datetime import datetime
from datetime import timedelta
from types import SimpleNamespace

import pytest

from app.memo.types import PersonaRefreshResult
from app.memo.types import ScenarioBuildResult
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

    def __init__(
        self,
        task_id: int,
        task_type: str = "embed_memory",
        payload: dict | None = None,
        updated_at: datetime | None = None,
    ) -> None:
        self.id = task_id
        self.task_type = task_type
        self.payload = payload or {}
        self.status = "queued"
        self.error_message = None
        self.updated_at = updated_at or (datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=5))


class _FakePipelineState:
    """最小 pipeline state 对象，用于 idle scan 测试。"""

    def __init__(self, user_id: str = "u1", session_id: str = "s1") -> None:
        self.id = 9
        self.user_id = user_id
        self.session_id = session_id
        self.pending_conversation_count = 1


class _FakeAsyncSession:
    """最小异步 session 上下文。"""

    def __init__(self, running_tasks=None):
        self.running_tasks = running_tasks or []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, statement):
        class _Scalars:
            def __init__(self, rows):
                self.rows = rows

            def all(self):
                return self.rows

        class _Result:
            def __init__(self, rows):
                self.rows = rows

            def scalars(self):
                return _Scalars(self.rows)

        return _Result(self.running_tasks)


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

    # embed_memory 只依赖 memory_id；如果错误访问 conversation_id 之类字段，这里会立刻暴露。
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


@pytest.mark.asyncio
async def test_create_follow_up_task_for_reindex_vectors_keeps_scope(monkeypatch):
    """创建 reindex_vectors 任务时，应把 user/session 范围传给 worker。"""
    fake_queue = _FakeQueue()
    fake_task = _FakeTask(task_id=3, task_type="reindex_vectors")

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
        "reindex_vectors",
        {"doc_type": "memory", "user_id": "u1", "session_id": "s1"},
    )

    # reindex 不只是传 doc_type，还要把 user/session 范围透传给 worker，避免误扫全库。
    assert job_id == "job-1"
    assert fake_queue.calls[0][0] == "app.workers.tasks.reindex_vectors_task"
    assert fake_queue.calls[0][1] == ("memory",)
    assert fake_queue.calls[0][2]["user_id"] == "u1"
    assert fake_queue.calls[0][2]["session_id"] == "s1"


@pytest.mark.asyncio
async def test_create_follow_up_task_for_extract_l1_uses_session_and_user(monkeypatch):
    """idle scan 补发 extract_l1 时，应把 session_id/user_id 传给 RQ 任务。"""
    fake_queue = _FakeQueue()
    fake_task = _FakeTask(task_id=4, task_type="extract_l1")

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
        "extract_l1",
        {"session_id": "s1", "user_id": "u1"},
    )

    assert job_id == "job-1"
    assert fake_queue.calls[0][0] == "app.workers.tasks.extract_l1_task"
    assert fake_queue.calls[0][1] == ("s1", "u1")


@pytest.mark.asyncio
async def test_scan_idle_pipeline_states_enqueues_extract_l1(monkeypatch):
    """空闲扫描应把超时 pending state 转成 extract_l1 后台任务。"""
    state = _FakePipelineState(user_id="u1", session_id="s1")
    marked_states = []
    created_payloads = []

    async def fake_list_idle_pipeline_states(session, *, idle_before, limit):
        assert limit == 10
        return [state]

    async def fake_mark_idle_extract_scheduled(session, *, state):
        marked_states.append(state)

    async def fake_create_follow_up_task(task_type, payload):
        created_payloads.append((task_type, payload))
        return 41, "job-idle-1"

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession())
    monkeypatch.setattr(tasks_module, "list_idle_pipeline_states", fake_list_idle_pipeline_states)
    monkeypatch.setattr(tasks_module, "mark_idle_extract_scheduled", fake_mark_idle_extract_scheduled)
    monkeypatch.setattr(tasks_module, "should_schedule_idle_extract", lambda state: True)
    monkeypatch.setattr(tasks_module, "_create_follow_up_task", fake_create_follow_up_task)
    monkeypatch.setattr(
        tasks_module,
        "get_settings",
        lambda: type(
            "Settings",
            (),
            {"PIPELINE_L1_IDLE_TIMEOUT_SECONDS": 600, "PIPELINE_IDLE_SCAN_LIMIT": 10},
        )(),
    )

    result = await tasks_module.scan_idle_pipeline_states(reason="test_idle")

    # idle scan 的关键是：标记 state、创建 extract_l1 跟进任务，并把触发原因写进 payload。
    assert result["status"] == "done"
    assert result["scheduled_count"] == 1
    assert marked_states == [state]
    assert created_payloads[0][0] == "extract_l1"
    assert created_payloads[0][1]["session_id"] == "s1"
    assert created_payloads[0][1]["user_id"] == "u1"
    assert created_payloads[0][1]["trigger"] == "test_idle"


@pytest.mark.asyncio
async def test_reconcile_running_tasks_dry_run_reports_missing_rq_job_id(monkeypatch):
    """dry-run 应报告缺少 rq_job_id 的 running 任务，但不改数据库。"""
    running_task = _FakeTask(
        task_id=11,
        task_type="build_l2",
        payload={"user_id": "u1", "session_id": "s1", "stage": "build_l2"},
        updated_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10),
    )
    updated = []

    async def fake_update_memo_task(session, task, *, status, payload=None, error_message=None):
        updated.append((task.id, status, payload, error_message))
        return task

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([running_task]))
    monkeypatch.setattr(tasks_module, "update_memo_task", fake_update_memo_task)
    monkeypatch.setattr(
        tasks_module,
        "get_settings",
        lambda: SimpleNamespace(RUNNING_TASK_RECONCILE_STALE_SECONDS=60, RUNNING_TASK_RECONCILE_LIMIT=100),
    )

    result = await tasks_module.reconcile_running_tasks(dry_run=True)

    assert result["candidate_count"] == 1
    assert result["reconciled_count"] == 0
    assert result["candidates"][0]["reason"] == "missing_rq_job_id"
    assert updated == []


@pytest.mark.asyncio
async def test_reconcile_running_tasks_marks_missing_rq_job_failed_and_updates_pipeline(monkeypatch):
    """缺少 rq_job_id 的主链 running 任务应收口 failed，并同步 pipeline 失败阶段。"""
    running_task = _FakeTask(
        task_id=12,
        task_type="build_l2",
        payload={"user_id": "u1", "session_id": "s1", "stage": "build_l2"},
        updated_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10),
    )
    updates = []
    pipeline_failures = []

    async def fake_update_memo_task(session, task, *, status, payload=None, error_message=None):
        task.status = status
        task.payload = payload or task.payload
        task.error_message = error_message
        updates.append((task.id, status, payload, error_message))
        return task

    async def fake_mark_pipeline_failed(session, *, user_id, session_id, stage, error_message):
        pipeline_failures.append((user_id, session_id, stage, error_message))

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([running_task]))
    monkeypatch.setattr(tasks_module, "update_memo_task", fake_update_memo_task)
    monkeypatch.setattr(tasks_module, "mark_pipeline_failed", fake_mark_pipeline_failed)
    async def fake_write_worker_recovery_event(**kwargs):
        return {"event_id": "evt-1", "id": 91}

    monkeypatch.setattr(tasks_module, "_write_worker_recovery_event", fake_write_worker_recovery_event)
    monkeypatch.setattr(
        tasks_module,
        "get_settings",
        lambda: SimpleNamespace(RUNNING_TASK_RECONCILE_STALE_SECONDS=60, RUNNING_TASK_RECONCILE_LIMIT=100),
    )

    result = await tasks_module.reconcile_running_tasks(dry_run=False, record_audit_event=True)

    assert result["reconciled_count"] == 1
    assert result["reconciled_task_ids"] == [12]
    assert updates[0][1] == "failed"
    assert updates[0][2]["reconciled_running_task"] is True
    assert pipeline_failures == [("u1", "s1", "build_l2", updates[0][3])]
    assert result["audit_event_id"] == "evt-1"
    assert result["audit_event_sql_id"] == 91


@pytest.mark.asyncio
async def test_reconcile_running_tasks_keeps_active_started_job(monkeypatch):
    """RQ 仍是 started 的 running 任务应保持 running。"""
    running_task = _FakeTask(
        task_id=13,
        task_type="extract_l1",
        payload={"user_id": "u1", "session_id": "s1", "rq_job_id": "job-13"},
        updated_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10),
    )
    updated = []

    async def fake_update_memo_task(session, task, *, status, payload=None, error_message=None):
        updated.append((task.id, status))
        return task

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([running_task]))
    monkeypatch.setattr(tasks_module, "update_memo_task", fake_update_memo_task)
    monkeypatch.setattr(tasks_module, "_fetch_rq_job_status", lambda job_id: (object(), "started"))
    monkeypatch.setattr(
        tasks_module,
        "get_settings",
        lambda: SimpleNamespace(RUNNING_TASK_RECONCILE_STALE_SECONDS=60, RUNNING_TASK_RECONCILE_LIMIT=100),
    )

    result = await tasks_module.reconcile_running_tasks(dry_run=False)

    assert result["candidate_count"] == 1
    assert result["reconciled_count"] == 0
    assert result["kept_running_task_ids"] == [13]
    assert result["candidates"][0]["rq_status"] == "started"
    assert updated == []


@pytest.mark.asyncio
async def test_reconcile_running_tasks_marks_finished_job_failed(monkeypatch):
    """RQ 已 finished 但数据库仍 running 时，应统一收口为 failed。"""
    running_task = _FakeTask(
        task_id=14,
        task_type="embed_memory",
        payload={"user_id": "u1", "session_id": "s1", "rq_job_id": "job-14"},
        updated_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10),
    )
    updates = []
    pipeline_failures = []

    async def fake_update_memo_task(session, task, *, status, payload=None, error_message=None):
        updates.append((task.id, status, error_message))
        return task

    async def fake_mark_pipeline_failed(session, **kwargs):
        pipeline_failures.append(kwargs)

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([running_task]))
    monkeypatch.setattr(tasks_module, "update_memo_task", fake_update_memo_task)
    monkeypatch.setattr(tasks_module, "mark_pipeline_failed", fake_mark_pipeline_failed)
    monkeypatch.setattr(tasks_module, "_fetch_rq_job_status", lambda job_id: (object(), "finished"))
    monkeypatch.setattr(
        tasks_module,
        "get_settings",
        lambda: SimpleNamespace(RUNNING_TASK_RECONCILE_STALE_SECONDS=60, RUNNING_TASK_RECONCILE_LIMIT=100),
    )

    result = await tasks_module.reconcile_running_tasks(dry_run=False)

    assert result["reconciled_count"] == 1
    assert result["candidates"][0]["reason"] == "rq_job_finished_but_db_running"
    assert updates == [(14, "failed", "RQ job 已 finished，但 memo_tasks 仍停在 running，任务状态需要人工/系统收口。")]
    assert pipeline_failures == []


@pytest.mark.asyncio
async def test_reconcile_running_tasks_respects_scope(monkeypatch):
    """scoped reconcile 只应处理命中的 user/session 范围。"""
    in_scope = _FakeTask(
        task_id=15,
        task_type="build_l2",
        payload={"user_id": "u1", "session_id": "s1"},
        updated_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10),
    )
    out_of_scope = _FakeTask(
        task_id=16,
        task_type="build_l2",
        payload={"user_id": "u2", "session_id": "s2"},
        updated_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10),
    )

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([in_scope, out_of_scope]))
    monkeypatch.setattr(
        tasks_module,
        "get_settings",
        lambda: SimpleNamespace(RUNNING_TASK_RECONCILE_STALE_SECONDS=60, RUNNING_TASK_RECONCILE_LIMIT=100),
    )

    result = await tasks_module.reconcile_running_tasks(dry_run=True, user_id="u1", session_id="s1")

    assert result["candidate_count"] == 1
    assert result["candidates"][0]["task_id"] == 15


@pytest.mark.asyncio
async def test_scan_idle_pipeline_states_respects_user_session_scope(monkeypatch):
    """HostAdapter 主动 flush 时，idle scan 应只补发当前 user/session。"""
    target_state = _FakePipelineState(user_id="u1", session_id="s1")
    other_state = _FakePipelineState(user_id="u2", session_id="s2")
    marked_states = []
    created_payloads = []

    async def fake_list_idle_pipeline_states(session, *, idle_before, limit):
        return [target_state, other_state]

    def fake_should_schedule_idle_extract(state):
        return True

    async def fake_mark_idle_extract_scheduled(session, *, state):
        marked_states.append(state)

    async def fake_create_follow_up_task(task_type, payload):
        created_payloads.append((task_type, payload))
        return 11, "job-11"

    async def fake_run_with_task_status(task_id, payload, func):
        return await func()

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession())
    monkeypatch.setattr(tasks_module, "list_idle_pipeline_states", fake_list_idle_pipeline_states)
    monkeypatch.setattr(tasks_module, "should_schedule_idle_extract", fake_should_schedule_idle_extract)
    monkeypatch.setattr(tasks_module, "mark_idle_extract_scheduled", fake_mark_idle_extract_scheduled)
    monkeypatch.setattr(tasks_module, "_create_follow_up_task", fake_create_follow_up_task)
    monkeypatch.setattr(tasks_module, "_run_with_task_status", fake_run_with_task_status)

    result = await tasks_module.scan_idle_pipeline_states(
        reason="host_adapter_shutdown_flush",
        user_id="u1",
        session_id="s1",
    )

    # HostAdapter 的 flush 只能补发当前 user/session，不能顺手扫到其他会话。
    assert result["scheduled_count"] == 1
    assert result["scope"] == {"user_id": "u1", "session_id": "s1"}
    assert marked_states == [target_state]
    assert created_payloads[0][1]["session_id"] == "s1"


@pytest.mark.asyncio
async def test_recover_interrupted_tasks_marks_running_pipeline_task_failed(monkeypatch):
    """worker 重启时应把旧 running 任务收口，并记录流水线失败阶段。"""
    running_task = _FakeTask(
        task_id=7,
        task_type="extract_l1",
        payload={"user_id": "u1", "session_id": "s1"},
    )
    running_task.status = "running"
    pipeline_failures = []

    async def fake_update_memo_task(session, task, *, status, payload=None, error_message=None):
        task.status = status
        task.payload = payload or task.payload
        task.error_message = error_message
        return task

    async def fake_mark_pipeline_failed(session, *, user_id, session_id, stage, error_message):
        pipeline_failures.append(
            {
                "user_id": user_id,
                "session_id": session_id,
                "stage": stage,
                "error_message": error_message,
            }
        )

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([running_task]))
    monkeypatch.setattr(tasks_module, "update_memo_task", fake_update_memo_task)
    monkeypatch.setattr(tasks_module, "mark_pipeline_failed", fake_mark_pipeline_failed)

    result = await tasks_module.recover_interrupted_tasks(reason="test_restart", record_audit_event=False)

    # 对旧 running 任务的恢复策略不是继续假装运行，而是先收口成 failed，再把失败阶段
    # 写回 pipeline state，方便后续恢复计划判断。
    assert result == {"recovered_count": 1, "task_ids": [7], "scope": {"user_id": None, "session_id": None}}
    assert running_task.status == "failed"
    assert running_task.payload["recovered_by_worker"] is True
    assert running_task.payload["recovery_reason"] == "test_restart"
    assert pipeline_failures[0]["stage"] == "extract_l1"


@pytest.mark.asyncio
async def test_recover_interrupted_tasks_requeues_queued_task(monkeypatch):
    """worker 重启时应把数据库里遗留的 queued 任务重新塞回 RQ。"""
    queued_task = _FakeTask(
        task_id=8,
        task_type="extract_l1",
        payload={"user_id": "u1", "session_id": "s1"},
    )
    fake_queue = _FakeQueue()

    async def fake_update_memo_task(session, task, *, status, payload=None, error_message=None):
        task.status = status
        task.payload = payload or task.payload
        task.error_message = error_message
        return task

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([queued_task]))
    monkeypatch.setattr(tasks_module, "update_memo_task", fake_update_memo_task)
    monkeypatch.setattr(tasks_module, "get_queue", lambda: fake_queue)

    result = await tasks_module.recover_interrupted_tasks(reason="test_restart", record_audit_event=False)

    assert result["recovered_count"] == 0
    assert result["task_ids"] == []
    assert result["requeued_count"] == 1
    assert result["requeued_task_ids"] == [8]
    assert queued_task.status == "queued"
    assert queued_task.payload["requeued_by_worker"] is True
    assert queued_task.payload["recovery_reason"] == "test_restart"
    assert queued_task.payload["rq_job_id"] == "job-1"
    assert fake_queue.calls[0][0] == "app.workers.tasks.extract_l1_task"
    assert fake_queue.calls[0][1] == ("s1", "u1")
    assert fake_queue.calls[0][2]["task_id"] == 8


@pytest.mark.asyncio
async def test_recover_interrupted_tasks_requeues_pending_task(monkeypatch):
    """兼容目标里的 pending 语义：待调度任务也应在 worker 启动时补偿入队。"""
    pending_task = _FakeTask(
        task_id=9,
        task_type="build_l2",
        payload={"user_id": "u1", "session_id": "s1"},
    )
    pending_task.status = "pending"
    fake_queue = _FakeQueue()

    async def fake_update_memo_task(session, task, *, status, payload=None, error_message=None):
        task.status = status
        task.payload = payload or task.payload
        task.error_message = error_message
        return task

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([pending_task]))
    monkeypatch.setattr(tasks_module, "update_memo_task", fake_update_memo_task)
    monkeypatch.setattr(tasks_module, "get_queue", lambda: fake_queue)

    result = await tasks_module.recover_interrupted_tasks(reason="test_restart", record_audit_event=False)

    assert result["requeued_count"] == 1
    assert result["requeued_task_ids"] == [9]
    assert pending_task.status == "queued"
    assert pending_task.payload["recovered_from_status"] == "pending"
    assert pending_task.payload["requeued_by_worker"] is True
    assert fake_queue.calls[0][0] == "app.workers.tasks.build_l2_task"
    assert fake_queue.calls[0][1] == ("u1",)
    assert fake_queue.calls[0][2]["session_id"] == "s1"
    assert fake_queue.calls[0][2]["task_id"] == 9


@pytest.mark.asyncio
async def test_retry_failed_tasks_on_startup_requeues_extract_l1(monkeypatch):
    """worker 重启时应自动补跑可重试的 failed extract_l1，适合修好模型配置后恢复。"""
    failed_task = _FakeTask(
        task_id=12,
        task_type="extract_l1",
        payload={"user_id": "u1", "session_id": "s1"},
    )
    failed_task.status = "failed"
    fake_queue = _FakeQueue()

    async def fake_update_memo_task(session, task, *, status, payload=None, error_message=None):
        task.status = status
        task.payload = payload or task.payload
        task.error_message = error_message
        return task

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([failed_task]))
    monkeypatch.setattr(tasks_module, "update_memo_task", fake_update_memo_task)
    monkeypatch.setattr(tasks_module, "get_queue", lambda: fake_queue)

    result = await tasks_module.retry_failed_tasks_on_startup(record_audit_event=False)

    assert result["retried_count"] == 1
    assert result["retried_task_ids"] == [12]
    assert failed_task.status == "queued"
    assert failed_task.error_message is None
    assert failed_task.payload["startup_retry_count"] == 1
    assert failed_task.payload["requeued_failed_by_worker_startup"] is True
    assert fake_queue.calls[0][0] == "app.workers.tasks.extract_l1_task"
    assert fake_queue.calls[0][1] == ("s1", "u1")
    assert fake_queue.calls[0][2]["task_id"] == 12


@pytest.mark.asyncio
async def test_retry_failed_tasks_on_startup_respects_retry_limit(monkeypatch):
    """已自动重试过的 failed 任务不应在每次 worker 启动时无限重复入队。"""
    failed_task = _FakeTask(
        task_id=13,
        task_type="extract_l1",
        payload={"user_id": "u1", "session_id": "s1", "startup_retry_count": 1},
    )
    failed_task.status = "failed"
    fake_queue = _FakeQueue()

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([failed_task]))
    monkeypatch.setattr(tasks_module, "get_queue", lambda: fake_queue)

    result = await tasks_module.retry_failed_tasks_on_startup(record_audit_event=False, max_attempts=1)

    assert result["retried_count"] == 0
    assert result["skipped"] == [{"task_id": 13, "reason": "retry_limit_reached", "retry_count": 1}]
    assert failed_task.status == "failed"
    assert fake_queue.calls == []


@pytest.mark.asyncio
async def test_recover_interrupted_tasks_respects_user_session_scope(monkeypatch):
    """HostAdapter 主动 flush 时，应只恢复当前 user/session 范围内的任务。"""
    scoped_task = _FakeTask(
        task_id=10,
        task_type="extract_l1",
        payload={"user_id": "u1", "session_id": "s1"},
    )
    scoped_task.status = "running"
    other_task = _FakeTask(
        task_id=11,
        task_type="extract_l1",
        payload={"user_id": "u2", "session_id": "s2"},
    )
    other_task.status = "running"

    async def fake_update_memo_task(session, task, *, status, payload=None, error_message=None):
        task.status = status
        task.payload = payload or task.payload
        task.error_message = error_message
        return task

    async def fake_mark_pipeline_failed(*args, **kwargs):
        return None

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([scoped_task, other_task]))
    monkeypatch.setattr(tasks_module, "update_memo_task", fake_update_memo_task)
    monkeypatch.setattr(tasks_module, "mark_pipeline_failed", fake_mark_pipeline_failed)

    result = await tasks_module.recover_interrupted_tasks(
        reason="host_adapter_shutdown_flush",
        user_id="u1",
        session_id="s1",
        record_audit_event=False,
    )

    assert result["task_ids"] == [10]
    assert result["scope"] == {"user_id": "u1", "session_id": "s1"}
    assert scoped_task.status == "failed"
    assert other_task.status == "running"


@pytest.mark.asyncio
async def test_recover_interrupted_tasks_writes_audit_event_by_default(monkeypatch):
    """worker recovery 默认应写入系统事件，方便诊断包追踪启动恢复做了什么。"""
    audit_calls = []

    async def fake_write_worker_recovery_event(*, reason, result, user_id, session_id):
        audit_calls.append(
            {
                "reason": reason,
                "result": result,
                "user_id": user_id,
                "session_id": session_id,
            }
        )
        return {"id": 99, "event_id": "worker-recovery-test"}

    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession([]))
    monkeypatch.setattr(tasks_module, "_write_worker_recovery_event", fake_write_worker_recovery_event)

    result = await tasks_module.recover_interrupted_tasks(reason="test_restart", user_id="u1", session_id="s1")

    assert result["audit_event_id"] == "worker-recovery-test"
    assert result["audit_event_sql_id"] == 99
    assert audit_calls[0]["reason"] == "test_restart"
    assert audit_calls[0]["result"]["recovered_count"] == 0
    assert audit_calls[0]["user_id"] == "u1"
    assert audit_calls[0]["session_id"] == "s1"


@pytest.mark.asyncio
async def test_build_l2_task_returns_quality_metrics(monkeypatch):
    """L2 worker 结果应携带质量指标，方便页面判断场景构建是否健康。"""

    async def fake_run_with_task_status(task_id, payload, func):
        return await func()

    async def fake_get_or_create_pipeline_state(session, *, user_id, session_id):
        return SimpleNamespace(last_persona_at=None)

    async def fake_build_l2_scenarios_for_user(session, *, user_id, session_id=None):
        return ScenarioBuildResult(
            user_id=user_id,
            session_id=session_id,
            source_memory_count=4,
            built_count=1,
            updated_count=0,
            status="done",
            built_scenario_ids=[7],
            quality_metrics={
                "parsed_scenario_count": 2,
                "accepted_scenario_count": 1,
                "rejected_no_evidence_count": 1,
            },
        )

    completed_calls = []

    async def fake_mark_l2_completed(*args, **kwargs):
        completed_calls.append(kwargs)
        return None

    async def fake_should_schedule_persona(*args, **kwargs):
        return False

    async def fake_create_follow_up_task(task_type, payload):
        return 50, f"job-{task_type}"

    monkeypatch.setattr(tasks_module, "_run_with_task_status", fake_run_with_task_status)
    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession())
    monkeypatch.setattr(tasks_module, "get_or_create_pipeline_state", fake_get_or_create_pipeline_state)
    monkeypatch.setattr(tasks_module, "build_l2_scenarios_for_user", fake_build_l2_scenarios_for_user)
    monkeypatch.setattr(tasks_module, "mark_l2_completed", fake_mark_l2_completed)
    monkeypatch.setattr(tasks_module, "should_schedule_persona", fake_should_schedule_persona)
    monkeypatch.setattr(tasks_module, "_create_follow_up_task", fake_create_follow_up_task)

    result = await tasks_module._run_build_l2_task(user_id="u1", session_id="s1")

    assert result["quality_metrics"]["parsed_scenario_count"] == 2
    assert result["quality_metrics"]["rejected_no_evidence_count"] == 1
    assert result["built_scenario_ids"] == [7]
    assert result["l2_checkpoint_advanced"] is True
    assert result["checkpoint_skip_reason"] is None
    assert completed_calls[0]["scenario_ids"] == [7]


@pytest.mark.asyncio
async def test_build_l2_task_skips_checkpoint_without_effective_changes(monkeypatch):
    """L2 没有有效场景产物时不能推进 checkpoint，避免误吃掉未聚合的 L1。"""

    async def fake_run_with_task_status(task_id, payload, func):
        return await func()

    async def fake_get_or_create_pipeline_state(session, *, user_id, session_id):
        return SimpleNamespace(last_persona_at=None)

    async def fake_build_l2_scenarios_for_user(session, *, user_id, session_id=None):
        return ScenarioBuildResult(
            user_id=user_id,
            session_id=session_id,
            source_memory_count=3,
            built_count=0,
            updated_count=0,
            merged_count=0,
            status="no_effective_changes",
            source_memory_ids=[11, 12, 13],
            quality_metrics={"build_status": "no_effective_changes"},
        )

    async def fake_mark_l2_completed(*args, **kwargs):
        raise AssertionError("无有效 L2 变更时不应该推进 checkpoint")

    async def fake_should_schedule_persona(*args, **kwargs):
        raise AssertionError("无有效 L2 变更时不应该触发 persona")

    async def fake_create_follow_up_task(task_type, payload):
        raise AssertionError("无场景 id 时不应该创建后续向量任务")

    monkeypatch.setattr(tasks_module, "_run_with_task_status", fake_run_with_task_status)
    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession())
    monkeypatch.setattr(tasks_module, "get_or_create_pipeline_state", fake_get_or_create_pipeline_state)
    monkeypatch.setattr(tasks_module, "build_l2_scenarios_for_user", fake_build_l2_scenarios_for_user)
    monkeypatch.setattr(tasks_module, "mark_l2_completed", fake_mark_l2_completed)
    monkeypatch.setattr(tasks_module, "should_schedule_persona", fake_should_schedule_persona)
    monkeypatch.setattr(tasks_module, "_create_follow_up_task", fake_create_follow_up_task)

    result = await tasks_module._run_build_l2_task(user_id="u1", session_id="s1")

    assert result["status"] == "no_effective_changes"
    assert result["l2_checkpoint_advanced"] is False
    assert result["checkpoint_skip_reason"] == "no_effective_changes"
    assert result["source_memory_ids"] == [11, 12, 13]
    assert result["embed_scenario_job_ids"] == []


@pytest.mark.asyncio
async def test_refresh_persona_task_returns_quality_metrics(monkeypatch):
    """Persona worker 结果应说明 L3 是否使用了 L2 主来源或 L1 兜底。"""

    async def fake_run_with_task_status(task_id, payload, func):
        return await func()

    async def fake_refresh_persona_for_user(session, *, user_id):
        return PersonaRefreshResult(
            user_id=user_id,
            source_scenario_count=2,
            source_memory_count=0,
            version=3,
            status="done",
            persona_id=9,
            quality_metrics={
                "source_mode": "scenario_primary",
                "l3_uses_l2_primary": True,
                "selected_scenario_count": 2,
                "memory_fallback_used": False,
            },
        )

    async def fake_mark_persona_completed(*args, **kwargs):
        return None

    async def fake_create_follow_up_task(task_type, payload):
        return 51, "job-persona-embed"

    monkeypatch.setattr(tasks_module, "_run_with_task_status", fake_run_with_task_status)
    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession())
    monkeypatch.setattr(tasks_module, "refresh_persona_for_user", fake_refresh_persona_for_user)
    monkeypatch.setattr(tasks_module, "mark_persona_completed", fake_mark_persona_completed)
    monkeypatch.setattr(tasks_module, "_create_follow_up_task", fake_create_follow_up_task)

    result = await tasks_module._run_refresh_persona_task(user_id="u1")

    assert result["quality_metrics"]["selected_scenario_count"] == 2
    assert result["quality_metrics"]["source_mode"] == "scenario_primary"
    assert result["quality_metrics"]["l3_uses_l2_primary"] is True
    assert result["quality_metrics"]["memory_fallback_used"] is False
    assert result["source_memory_count"] == 0
    assert result["l3_checkpoint_advanced"] is True
    assert result["checkpoint_skip_reason"] is None
    assert result["follow_up_persona_embed_job_id"] == "job-persona-embed"


@pytest.mark.asyncio
async def test_refresh_persona_task_does_not_complete_checkpoint_when_needs_review(monkeypatch):
    """Persona 高漂移进入 review 时，worker 不应推进 L3 checkpoint 或发向量任务。"""
    calls: list[tuple] = []

    async def fake_run_with_task_status(task_id, payload, func):
        return await func()

    async def fake_refresh_persona_for_user(session, *, user_id):
        return PersonaRefreshResult(
            user_id=user_id,
            source_scenario_count=2,
            source_memory_count=0,
            version=3,
            status="needs_review",
            persona_id=9,
            source_scenario_ids=[7],
            quality_metrics={
                "persona_drift": {"drift_level": "high", "needs_attention": True},
                "skipped_reason": "persona_drift_needs_review",
            },
        )

    async def fake_mark_persona_completed(*args, **kwargs):
        calls.append(("mark_persona_completed", args, kwargs))

    async def fake_create_follow_up_task(task_type, payload):
        calls.append(("follow_up", task_type, payload))
        return 51, "job-persona-embed"

    monkeypatch.setattr(tasks_module, "_run_with_task_status", fake_run_with_task_status)
    monkeypatch.setattr(tasks_module, "AsyncSessionLocal", lambda: _FakeAsyncSession())
    monkeypatch.setattr(tasks_module, "refresh_persona_for_user", fake_refresh_persona_for_user)
    monkeypatch.setattr(tasks_module, "mark_persona_completed", fake_mark_persona_completed)
    monkeypatch.setattr(tasks_module, "_create_follow_up_task", fake_create_follow_up_task)

    result = await tasks_module._run_refresh_persona_task(user_id="u1")

    assert result["status"] == "needs_review"
    assert result["quality_metrics"]["skipped_reason"] == "persona_drift_needs_review"
    assert result["l3_checkpoint_advanced"] is False
    assert result["checkpoint_skip_reason"] == "needs_review"
    assert result["follow_up_persona_embed_job_id"] is None
    assert calls == []
