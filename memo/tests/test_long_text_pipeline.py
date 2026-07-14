"""长文本摘要与双索引链路测试。"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from app.memo.long_text_summary import _resolve_summary_budgets
from app.memo.long_text_summary import get_long_text_summary_budget_snapshot
from app.memo.long_text_summary import summarize_event_by_id
from app.memo.vector_index import build_vector_document_for_event_summary
from app.memo.vector_index import build_vector_documents_for_event


def _build_event(**overrides):
    """构造测试用事件对象。"""
    base = {
        "id": 1,
        "event_id": "evt-1",
        "event_type": "user_message",
        "source": "user",
        "actor": "user",
        "user_id": "u1",
        "session_id": "s1",
        "content_text": "用户希望以后优先使用中文注释。",
        "summary_text": None,
        "summary_status": "pending",
        "content_json": {},
        "created_at": datetime.now(UTC),
    }
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.mark.asyncio
async def test_summarize_event_by_id_uses_rolling_summary(monkeypatch):
    """超长文本摘要应分多轮滚动处理，并返回 summary_rounds。"""
    _, _, raw_chars = _resolve_summary_budgets(8192, 1024)
    event = _build_event(content_text="A" * (raw_chars * 2 + 300))
    calls: list[str] = []

    async def fake_get_memory_event_by_id(session, event_id):
        return event

    async def fake_update_memory_event_summary(session, event_obj, *, summary_status, summary_text=None, summary_model=None):
        event_obj.summary_status = summary_status
        event_obj.summary_text = summary_text
        event_obj.summary_model = summary_model
        return event_obj

    class FakeClient:
        class _Chat:
            class _Completions:
                async def create(self, *, model, temperature, messages):
                    user_content = messages[-1]["content"]
                    # 记录每轮送进模型的内容，后面用来证明确实走了滚动多轮摘要。
                    calls.append(user_content)
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f"summary-{len(calls)}"))])

            completions = _Completions()

        chat = _Chat()

    monkeypatch.setattr("app.memo.long_text_summary.get_memory_event_by_id", fake_get_memory_event_by_id)
    monkeypatch.setattr("app.memo.long_text_summary.update_memory_event_summary", fake_update_memory_event_summary)
    monkeypatch.setattr("app.memo.long_text_summary.get_text_model_client", lambda task: FakeClient())
    monkeypatch.setattr(
        "app.memo.long_text_summary.get_text_model_config",
        lambda task: SimpleNamespace(model="Qwen3.5-9B-MLX-4bit", context_window=8192, output_window=1024),
    )

    result = await summarize_event_by_id(session=None, event_id=1)

    # 超长文本应该拆成多轮，最终 summary_text 取最后一轮滚动汇总结果。
    assert result["status"] == "done"
    assert result["summary_rounds"] >= 3
    assert event.summary_text == f"summary-{len(calls)}"
    assert len(calls) >= 3


def test_build_vector_documents_for_event_and_summary():
    """同一事件应能产出原文 chunk 文档和摘要文档。"""
    event = _build_event(
        content_text="中文注释。" * 200,
        summary_text="用户长期偏好中文注释，解释保持简洁。",
    )

    chunk_documents = build_vector_documents_for_event(event, embedding_model="pending")
    summary_document = build_vector_document_for_event_summary(event, embedding_model="pending")

    # 同一事件会同时产出 raw chunk lane 和 summary lane，供 recall 分层使用。
    assert len(chunk_documents) >= 2
    assert all(document.doc_type == "conversation_chunk" for document in chunk_documents)
    assert all(document.event_id == "evt-1" for document in chunk_documents)
    assert summary_document is not None
    assert summary_document.doc_type == "conversation_summary"
    assert summary_document.event_id == "evt-1"


def test_get_long_text_summary_budget_snapshot(monkeypatch):
    """预算快照应能反映当前摘要模型的上下文上限与动态窗口。"""
    monkeypatch.setattr(
        "app.memo.long_text_summary.get_text_model_config",
        lambda task: SimpleNamespace(
            model="Qwen3.5-9B-MLX-4bit",
            provider="mlx",
            context_window=16000,
            output_window=2000,
        ),
    )

    budget = get_long_text_summary_budget_snapshot()

    # 预算快照不是固定常量，而是根据当前 long_text_summary 模型配置动态推导。
    assert budget["model"] == "Qwen3.5-9B-MLX-4bit"
    assert budget["context_window"] == 16000
    assert budget["output_window"] == 2000
    assert budget["carry_chars"] > 0
    assert budget["raw_chunk_chars"] > 0
