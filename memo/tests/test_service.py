"""MemoService 构造与最小编排测试。"""

from types import SimpleNamespace

import pytest

from app.memo import MemoService
from app.memo.kernel import CaptureRecord


def test_service_from_settings_creates_instance():
    """确认默认配置下可以成功构造服务实例。"""
    service = MemoService.from_settings()
    assert isinstance(service, MemoService)


class FakeAsyncSession:
    """最小异步 session 上下文。"""

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


@pytest.mark.asyncio
async def test_capture_user_message_enqueues_event_chunk_embedding(monkeypatch):
    """capture_user_message 应在事件落库后补一个事件原文 chunk 向量任务。"""
    captured_jobs: list[tuple[int, str | None, str | None]] = []

    async def fake_kernel_capture_user_message(self, *, session_id, user_id, content, turn_id=None, run_id=None, request_id=None, dedupe_key=None):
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
    result = await service.capture_user_message(session_id="s1", user_id="u1", content="你好")

    assert result.conversation.id == 123
    assert captured_jobs == [(11, "s1", "u1")]


@pytest.mark.asyncio
async def test_recall_records_memory_injection_event(monkeypatch):
    """recall 完成后应补一条 memory_injection 事件，供事件流审计。"""

    injected_payloads: list[dict] = []

    async def fake_recall_memory_bundle(session, *, session_id, user_id, query, limit=5):
        return SimpleNamespace(
            recalled_memory_ids=[1],
            recalled_scenario_ids=[2],
            recalled_persona_ids=[3],
            recalled_conversation_ids=[4],
            summary_context_text="[相关长文本摘要]\n- 用户长期偏好中文注释。",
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

    assert result.recalled_memory_ids == [1]
    assert injected_payloads
    assert injected_payloads[0]["memory_ids"] == [1]
