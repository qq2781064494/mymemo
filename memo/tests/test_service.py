"""MemoService 构造与最小编排测试。"""

from types import SimpleNamespace

import pytest

from app.memo import MemoService
from app.memo.storage import insert_scenario_operations
from app.memo.types import ExternalExtractCandidate
from app.memo.types import ExternalMemoryPayload
from app.memo.kernel import CaptureRecord
from app.ops.service import MemoOpsService


def test_service_constructor_creates_instance():
    """确认默认构造可以成功创建服务实例。"""
    service = MemoService()
    assert isinstance(service, MemoService)


class FakeAsyncSession:
    """最小异步 session 上下文。"""

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakeWriteSession(FakeAsyncSession):
    """用于测试 storage 写入函数的最小 session。"""

    def __init__(self):
        self.added = []

    def add(self, item):
        self.added.append(item)

    async def flush(self):
        return None

    async def refresh(self, item):
        if getattr(item, "id", None) is None:
            item.id = len(self.added)


@pytest.mark.asyncio
async def test_insert_scenario_operations_maps_l2_ledger_fields():
    """L2 操作 ledger 应落成独立 ORM 记录，支持后续时间线审计。"""
    session = FakeWriteSession()

    operations = await insert_scenario_operations(
        session,
        user_id="u1",
        session_id="s1",
        records=[
            {
                "model_action": "create",
                "effective_action": "update",
                "reason": "normalized_title_duplicate",
                "target_scenario_id": 7,
                "model_scenario_id": None,
                "source_memory_ids": [1, 2],
                "merge_scenario_ids": [],
                "absorbed_scenario_ids": [],
                "system_overrode_model_action": True,
            }
        ],
    )

    # 这里锁住的是 L2 操作账本字段映射，后续 scenario timeline / drift 诊断都依赖它。
    assert len(operations) == 1
    assert operations[0].user_id == "u1"
    assert operations[0].session_id == "s1"
    assert operations[0].model_action == "create"
    assert operations[0].effective_action == "update"
    assert operations[0].reason == "normalized_title_duplicate"
    assert operations[0].target_scenario_id == 7
    assert operations[0].source_memory_ids == [1, 2]
    assert operations[0].operation_payload["system_overrode_model_action"] is True


@pytest.mark.asyncio
async def test_capture_user_message_enqueues_event_chunk_embedding(monkeypatch):
    """capture_user_message 应在事件落库后补一个事件原文 chunk 向量任务。"""
    captured_jobs: list[tuple[int, str | None, str | None]] = []
    captured_attachment_refs: list[dict] | None = None

    async def fake_kernel_capture_user_message(
        self,
        *,
        session_id,
        user_id,
        content,
        attachment_refs=None,
        turn_id=None,
        run_id=None,
        request_id=None,
        dedupe_key=None,
        event_id=None,
    ):
        nonlocal captured_attachment_refs
        captured_attachment_refs = attachment_refs
        return CaptureRecord(
            event=SimpleNamespace(id=11, event_id="evt-1", summary_status="not_needed"),
            conversation=SimpleNamespace(id=123, session_id=session_id, user_id=user_id, role="user", content=content),
        )

    async def fake_enqueue_embed_event_chunks(self, event_id, *, session_id=None, user_id=None):
        captured_jobs.append((event_id, session_id, user_id))
        return "job-embed-event-1"

    monkeypatch.setattr("app.memo.kernel.MemoKernel.capture_user_message", fake_kernel_capture_user_message)
    monkeypatch.setattr(MemoService, "enqueue_embed_event_chunks", fake_enqueue_embed_event_chunks)

    service = MemoService(session_factory=lambda: FakeAsyncSession())
    result = await service.capture_user_message(
        session_id="s1",
        user_id="u1",
        content="你好",
        attachment_refs=[{"attachment_id": "att-1", "file_name": "demo.pdf", "attachment_type": "document"}],
    )

    # user message 落库后除了 conversation 本体，还要顺手补一条事件原文分块向量任务。
    assert result.conversation.id == 123
    assert captured_jobs == [(11, "s1", "u1")]
    assert captured_attachment_refs == [{"attachment_id": "att-1", "file_name": "demo.pdf", "attachment_type": "document"}]


@pytest.mark.asyncio
async def test_capture_assistant_message_uses_main_pipeline_threshold(monkeypatch):
    """assistant capture 只按 memo 主 pipeline 阈值调度，不再读取适配层 L1.5 gate。"""

    captured_allow_extract: list[bool] = []
    extract_jobs: list[tuple[str, str]] = []
    embed_jobs: list[int] = []

    async def fake_kernel_capture_assistant_message(self, **kwargs):
        return CaptureRecord(
            event=SimpleNamespace(id=22, event_id="evt-assistant", summary_status="not_needed"),
            conversation=SimpleNamespace(id=456, role="assistant", content=kwargs["content"]),
        )

    async def fake_mark_capture_and_check_extract(session, *, user_id, session_id, allow_extract=True):
        captured_allow_extract.append(allow_extract)
        return allow_extract

    async def fake_enqueue_extract_l1(self, *, session_id, user_id):
        extract_jobs.append((session_id, user_id))
        return "job-extract"

    async def fake_enqueue_embed_event_chunks(self, event_id, *, session_id=None, user_id=None):
        embed_jobs.append(event_id)
        return "job-embed"

    monkeypatch.setattr("app.memo.kernel.MemoKernel.capture_assistant_message", fake_kernel_capture_assistant_message)
    monkeypatch.setattr("app.memo.service.mark_capture_and_check_extract", fake_mark_capture_and_check_extract)
    monkeypatch.setattr(MemoService, "enqueue_extract_l1", fake_enqueue_extract_l1)
    monkeypatch.setattr(MemoService, "enqueue_embed_event_chunks", fake_enqueue_embed_event_chunks)

    service = MemoService(session_factory=lambda: FakeAsyncSession())
    result = await service.capture_assistant_message(session_id="s1", user_id="u1", content="工具结果很多，先不沉淀。")

    # assistant capture 现在只看 memo 主 pipeline 的 allow_extract 判定，不再额外读适配层阈值。
    assert result.conversation.id == 456
    assert result.extract_job_id == "job-extract"
    assert captured_allow_extract == [True]
    assert extract_jobs == [("s1", "u1")]
    assert embed_jobs == [22]


@pytest.mark.asyncio
async def test_recall_records_memory_injection_event(monkeypatch):
    """recall 完成后应补一条 memory_injection 事件，供事件流审计。"""

    injected_payloads: list[dict] = []

    async def fake_recall_memory_bundle(session, *, session_id, user_id, query, limit=5, exclude_turn_id=None):
        return SimpleNamespace(
            recall_route="persona_query",
            recall_quality="strong",
            used_fallback=False,
            covered_topics=["中文", "偏好"],
            recalled_memory_ids=[1],
            recalled_scenario_ids=[2],
            recalled_persona_ids=[3],
            recalled_conversation_ids=[4],
            dropped_memory_ids=[],
            dropped_summary_event_ids=[],
            dropped_raw_chunk_keys=[],
            summary_context_text="[相关长文本摘要]\n- 用户长期偏好中文注释。",
            task_context_text="[相关短期任务上下文]\n- node_id=n1 label=tool ref=/tmp/ref.md",
            task_context_refs=[{"node_id": "n1", "ref_path": "/tmp/ref.md"}],
            raw_chunk_context_text="[相关原始对话片段]\n- 用户: 以后请用中文注释。",
            stable_context_text="[稳定用户画像]\n偏好中文协作。",
            memory_context_text="[相关长期记忆]\n- 偏好中文注释。",
            conversation_context_text="[相关原始对话片段]\n- 用户: 以后请用中文注释。",
        )

    async def fake_capture_memory_injection(self, **kwargs):
        injected_payloads.append(kwargs["payload"])
        return CaptureRecord(event=SimpleNamespace(event_id="evt-inject"), conversation=None)

    monkeypatch.setattr("app.memo.service.recall_memory_bundle", fake_recall_memory_bundle)
    monkeypatch.setattr("app.memo.kernel.MemoKernel.capture_memory_injection", fake_capture_memory_injection)

    service = MemoService(session_factory=lambda: FakeAsyncSession())
    result = await service.recall(session_id="s1", user_id="u1", query="记得我的偏好吗？", turn_id="turn-1")

    # recall 除了返回 RecallResult，还要把注入证据记成 memory_injection 事件，便于后续审计。
    assert result.recalled_memory_ids == [1]
    assert injected_payloads
    assert injected_payloads[0]["memory_ids"] == [1]
    assert injected_payloads[0]["task_context_refs"] == [{"node_id": "n1", "ref_path": "/tmp/ref.md"}]


@pytest.mark.asyncio
async def test_ingest_candidates_delegates_to_external_ingest_impl(monkeypatch):
    """service 应把外部候选项入口转调到 external_ingest 实现。"""
    captured_kwargs: dict = {}

    async def fake_ingest_candidates(session, *, user_id, session_id, candidates, source="external_extractor"):
        captured_kwargs.update(
            {
                "user_id": user_id,
                "session_id": session_id,
                "candidates": candidates,
                "source": source,
            }
        )
        return SimpleNamespace(inserted_count=1, skipped_count=0)

    monkeypatch.setattr("app.memo.service.ingest_candidates_impl", fake_ingest_candidates)

    service = MemoService(session_factory=lambda: FakeAsyncSession())
    result = await service.ingest_candidates(
        user_id="u1",
        session_id="s1",
        source="ext",
        candidates=[ExternalExtractCandidate(item_type="preference", content="用户偏好中文注释。", priority=80, source_refs={})],
    )

    # service 层这里只负责 session 管理和参数透传，不重复实现 external_ingest 逻辑。
    assert result.inserted_count == 1
    assert captured_kwargs["source"] == "ext"
    assert captured_kwargs["user_id"] == "u1"


@pytest.mark.asyncio
async def test_ingest_memories_delegates_to_external_ingest_impl(monkeypatch):
    """service 应把外部 memory 入口转调到 external_ingest 实现。"""
    captured_kwargs: dict = {}

    async def fake_ingest_memories(session, *, user_id, session_id, memories, source="external_extractor"):
        captured_kwargs.update(
            {
                "user_id": user_id,
                "session_id": session_id,
                "memories": memories,
                "source": source,
            }
        )
        return SimpleNamespace(inserted_count=1, skipped_count=0)

    monkeypatch.setattr("app.memo.service.ingest_memories_impl", fake_ingest_memories)

    service = MemoService(session_factory=lambda: FakeAsyncSession())
    result = await service.ingest_memories(
        user_id="u1",
        session_id="s1",
        source="ext",
        memories=[ExternalMemoryPayload(memory_type="fact", content="用户使用 memo 项目。", priority=70, source_refs={})],
    )

    assert result.inserted_count == 1
    assert captured_kwargs["source"] == "ext"
    assert captured_kwargs["session_id"] == "s1"


@pytest.mark.asyncio
async def test_enqueue_reindex_vectors_keeps_user_and_session_scope(monkeypatch):
    """重建索引入队时要保留 user/session 范围，避免误触全库重建。"""
    captured_kwargs: dict = {}

    async def fake_enqueue_job(self, **kwargs):
        captured_kwargs.update(kwargs)
        return "job-reindex-1"

    monkeypatch.setattr(MemoService, "_enqueue_job", fake_enqueue_job)

    service = MemoService(session_factory=lambda: FakeAsyncSession())
    job_id = await service.enqueue_reindex_vectors("memory", user_id="u1", session_id="s1")

    assert job_id == "job-reindex-1"
    assert captured_kwargs["task_type"] == "reindex_vectors"
    assert captured_kwargs["job_path"] == "app.workers.tasks.reindex_vectors_task"
    assert captured_kwargs["args"] == ["memory"]
    assert captured_kwargs["kwargs"] == {"user_id": "u1", "session_id": "s1"}
    assert captured_kwargs["payload"] == {"doc_type": "memory", "user_id": "u1", "session_id": "s1"}


@pytest.mark.asyncio
async def test_preview_reindex_vectors_delegates_to_lifecycle_impl(monkeypatch):
    """ops service 的 reindex dry-run 应转调 lifecycle，只读预览影响范围。"""
    captured_kwargs: dict = {}

    async def fake_preview_reindex_vectors(session, *, doc_type, user_id, session_id):
        captured_kwargs.update({"doc_type": doc_type, "user_id": user_id, "session_id": session_id})
        return {"dry_run": True, "candidate_counts": {"memory": 2}}

    monkeypatch.setattr("app.ops.service.preview_reindex_vectors_impl", fake_preview_reindex_vectors)

    service = MemoOpsService(session_factory=lambda: FakeAsyncSession())
    result = await service.preview_reindex_vectors("memory", user_id="u1", session_id="s1")

    assert result["dry_run"] is True
    assert result["candidate_counts"] == {"memory": 2}
    assert captured_kwargs == {"doc_type": "memory", "user_id": "u1", "session_id": "s1"}


@pytest.mark.asyncio
async def test_retry_pipeline_stage_dry_run_only_explains_target():
    """pipeline stage retry 默认只解释会重试哪一层，不创建队列任务。"""

    service = MemoOpsService(session_factory=lambda: FakeAsyncSession())
    result = await service.retry_pipeline_stage(user_id="u1", session_id="s1", stage="l2")

    assert result["dry_run"] is True
    assert result["operation"] == "pipeline_retry"
    assert result["stage"] == "build_l2"
    assert result["task_type"] == "build_l2"
    assert result["job_would_enqueue"] is True


@pytest.mark.asyncio
async def test_get_pipeline_status_returns_checkpoint_state_machine(monkeypatch):
    """Service 应能只读返回 L1/L2/L3 checkpoint 状态机，供 CLI/Demo/宿主复用。"""

    fake_state = SimpleNamespace(
        conversation_count=3,
        pending_conversation_count=1,
        last_l1_memory_id=11,
        last_l2_scenario_id=None,
        last_persona_id=None,
        last_l1_event_id=101,
        last_l1_turn_id="turn-1",
        last_l2_memory_id=None,
        last_l3_scenario_id=None,
        last_extract_at=None,
        last_l2_at=None,
        last_persona_at=None,
        last_failed_stage=None,
        last_error_message=None,
        updated_at=None,
    )

    async def fake_get_pipeline_state(session, *, user_id, session_id):
        assert user_id == "u1"
        assert session_id == "s1"
        return fake_state

    async def fake_list_recent_memo_tasks(session, *, user_id, session_id, limit=30):
        assert user_id == "u1"
        assert session_id == "s1"
        return [
            SimpleNamespace(id=9, task_type="embed_memory", status="running", error_message=None),
            SimpleNamespace(id=10, task_type="reindex_vectors", status="failed", error_message="milvus down"),
        ]

    monkeypatch.setattr("app.ops.service.get_pipeline_state", fake_get_pipeline_state)
    monkeypatch.setattr("app.ops.service.list_recent_memo_tasks", fake_list_recent_memo_tasks)

    service = MemoOpsService(session_factory=lambda: FakeAsyncSession())
    result = await service.get_pipeline_status(user_id="u1", session_id="s1")

    assert result["operation"] == "pipeline_status"
    assert result["user_id"] == "u1"
    status = result["pipeline_status"]
    assert status["has_state"] is True
    assert status["checkpoint"]["l1_last_event_id"] == 101
    assert status["stages"]["l1"]["status"] == "ready"
    assert any(action["stage"] == "l1" for action in status["retry_actions"])
    assert result["task_stage_status"]["stages"]["embedding"]["status"] == "active"
    assert result["task_stage_status"]["stages"]["reindex"]["status"] == "failed"
    assert result["blocking_summary"]["blocking_stage"] == "reindex"
    assert result["blocking_summary"]["severity"] == "error"


@pytest.mark.asyncio
async def test_retry_pipeline_stage_execute_enqueues_selected_stage(monkeypatch):
    """pipeline stage retry 执行模式应只重新入队用户指定的阶段。"""

    calls: list[tuple[str, str, str | None]] = []

    async def fake_enqueue_build_l2(self, user_id, session_id=None):
        calls.append(("build_l2", user_id, session_id))
        return "job-l2"

    monkeypatch.setattr(MemoService, "enqueue_build_l2", fake_enqueue_build_l2)

    service = MemoOpsService(memo_service=MemoService(session_factory=lambda: FakeAsyncSession()))
    result = await service.retry_pipeline_stage(user_id="u1", session_id="s1", stage="scenario", dry_run=False)

    assert result["dry_run"] is False
    assert result["status"] == "queued"
    assert result["rq_job_id"] == "job-l2"
    assert calls == [("build_l2", "u1", "s1")]


@pytest.mark.asyncio
async def test_rollback_scenario_execute_writes_audit_event(monkeypatch):
    """L2 rollback 执行成功后应写入事件流，避免维护操作静默发生。"""

    captured_events: list[dict] = []

    async def fake_rollback_scenario(session, *, user_id, snapshot_path, dry_run=True):
        return {
            "operation": "scenario_rollback",
            "status": "done",
            "snapshot_path": snapshot_path,
            "restored_scenario_id": 7,
            "restored_session_id": "s-from-snapshot",
        }

    async def fake_capture_event(self, **kwargs):
        captured_events.append(kwargs)
        return CaptureRecord(event=SimpleNamespace(id=99, event_id="evt-rollback"), conversation=None)

    monkeypatch.setattr("app.ops.service.rollback_scenario_from_snapshot", fake_rollback_scenario)
    monkeypatch.setattr("app.memo.kernel.MemoKernel.capture_event", fake_capture_event)

    service = MemoOpsService(session_factory=lambda: FakeAsyncSession())
    result = await service.rollback_scenario(
        user_id="u1",
        session_id="s-current",
        snapshot_path="/tmp/scenario.json",
        dry_run=False,
    )

    assert result["status"] == "done"
    assert captured_events[0]["session_id"] == "s-current"
    assert captured_events[0]["event_type"] == "system_message"
    assert captured_events[0]["source"] == "memory"
    assert captured_events[0]["actor"] == "memo_rollback"
    assert captured_events[0]["content_json"]["operation"] == "scenario_rollback"


@pytest.mark.asyncio
async def test_rollback_persona_dry_run_does_not_write_audit_event(monkeypatch):
    """Persona rollback dry-run 只预览，不应写审计事件。"""

    captured_events: list[dict] = []

    async def fake_rollback_persona(session, *, user_id, snapshot_path, dry_run=True):
        return {
            "operation": "persona_rollback",
            "dry_run": dry_run,
            "snapshot_path": snapshot_path,
        }

    async def fake_capture_event(self, **kwargs):
        captured_events.append(kwargs)
        return CaptureRecord(event=SimpleNamespace(id=99, event_id="evt-rollback"), conversation=None)

    monkeypatch.setattr("app.ops.service.rollback_persona_from_snapshot", fake_rollback_persona)
    monkeypatch.setattr("app.memo.kernel.MemoKernel.capture_event", fake_capture_event)

    service = MemoOpsService(session_factory=lambda: FakeAsyncSession())
    result = await service.rollback_persona(
        user_id="u1",
        session_id="s1",
        snapshot_path="/tmp/persona.json",
        dry_run=True,
    )

    assert result["dry_run"] is True
    assert captured_events == []


@pytest.mark.asyncio
async def test_get_persona_status_delegates_to_persona_inspector(monkeypatch):
    """service 的 persona-status 入口应只读转调 persona 诊断函数。"""
    captured = {}

    async def fake_inspect_persona_status(session, *, user_id, limit=5):
        captured.update({"session": session, "user_id": user_id, "limit": limit})
        return {"operation": "persona_status", "status": "stable"}

    monkeypatch.setattr("app.ops.service.inspect_persona_status", fake_inspect_persona_status)

    service = MemoOpsService(session_factory=lambda: FakeAsyncSession())
    result = await service.get_persona_status(user_id="u1", limit=3)

    assert result["status"] == "stable"
    assert captured["user_id"] == "u1"
    assert captured["limit"] == 3


@pytest.mark.asyncio
async def test_review_persona_execute_writes_audit_event(monkeypatch):
    """persona review 执行后应写入审计 event，方便追踪人工决策。"""

    captured_events: list[dict] = []

    async def fake_accept(session, *, user_id, snapshot_path, dry_run=True):
        return {
            "operation": "persona_review_accept",
            "dry_run": dry_run,
            "snapshot_path": snapshot_path,
            "status": "done",
        }

    async def fake_capture_event(self, **kwargs):
        captured_events.append(kwargs)
        return CaptureRecord(event=SimpleNamespace(id=99, event_id="evt-review"), conversation=None)

    monkeypatch.setattr("app.ops.service.accept_persona_review_from_snapshot", fake_accept)
    monkeypatch.setattr("app.memo.kernel.MemoKernel.capture_event", fake_capture_event)

    service = MemoOpsService(session_factory=lambda: FakeAsyncSession())
    result = await service.review_persona(
        user_id="u1",
        session_id="s1",
        snapshot_path="/tmp/persona-review.json",
        action="accept",
        dry_run=False,
    )

    assert result["status"] == "done"
    assert captured_events[0]["session_id"] == "s1"
    assert captured_events[0]["event_type"] == "system_message"
    assert captured_events[0]["content_json"]["operation"] == "persona_review_accept"


@pytest.mark.asyncio
async def test_archive_session_vectors_delegates_to_lifecycle_impl(monkeypatch):
    """service 的会话归档入口应转调 lifecycle，并保留 dry-run 参数。"""
    captured_kwargs: dict = {}

    async def fake_archive_session_vectors(session, *, user_id, session_id, dry_run=True):
        captured_kwargs.update({"user_id": user_id, "session_id": session_id, "dry_run": dry_run})
        return {"mysql_preserved": True, "archived_vector_docs": {"count": 2}}

    monkeypatch.setattr("app.ops.service.archive_session_vectors_impl", fake_archive_session_vectors)

    service = MemoOpsService(session_factory=lambda: FakeAsyncSession())
    result = await service.archive_session_vectors(user_id="u1", session_id="s1", dry_run=False)

    assert result["mysql_preserved"] is True
    assert captured_kwargs == {"user_id": "u1", "session_id": "s1", "dry_run": False}


@pytest.mark.asyncio
async def test_cleanup_orphan_artifacts_delegates_to_lifecycle_impl(monkeypatch):
    """service 的孤儿清理入口应转调 lifecycle，不绕过统一一致性扫描。"""
    captured_kwargs: dict = {}

    async def fake_cleanup_orphan_artifacts(session, *, user_id, session_id=None, dry_run=True):
        captured_kwargs.update({"user_id": user_id, "session_id": session_id, "dry_run": dry_run})
        return {"operation": "cleanup_orphans", "dry_run": dry_run}

    monkeypatch.setattr("app.ops.service.cleanup_orphan_artifacts_impl", fake_cleanup_orphan_artifacts)

    service = MemoOpsService(session_factory=lambda: FakeAsyncSession())
    result = await service.cleanup_orphan_artifacts(user_id="u1", session_id="s1", dry_run=False)

    assert result["operation"] == "cleanup_orphans"
    assert captured_kwargs == {"user_id": "u1", "session_id": "s1", "dry_run": False}
