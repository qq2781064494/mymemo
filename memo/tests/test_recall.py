"""recall 检索策略测试：覆盖关键词拆分与长期记忆兜底行为。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from app.memo import recall as recall_module


@dataclass
class FakeMemory:
    """测试用记忆对象。"""

    id: int
    content: str
    priority: int
    created_at: datetime
    updated_at: datetime
    memory_type: str = "preference"


@pytest.mark.asyncio
async def test_search_memories_falls_back_to_session_memories_when_query_misses(monkeypatch):
    """当整句 query 命不中时，应回退到当前 session 的高优先级长期记忆。"""
    now = datetime.now(UTC)
    fallback_memories = [
        FakeMemory(id=1, content="合作时优先使用中文注释。", priority=80, created_at=now, updated_at=now),
        FakeMemory(id=2, content="memo项目保留MySQL和Redis。", priority=90, created_at=now, updated_at=now),
    ]

    async def fake_search_memories_from_store(session, query, session_id=None, user_id=None, limit=5):
        return []

    async def fake_list_memories_from_store(session, session_id, limit=20):
        return list(fallback_memories)

    monkeypatch.setattr(recall_module, "search_memories_from_store", fake_search_memories_from_store)
    monkeypatch.setattr(recall_module, "list_memories_from_store", fake_list_memories_from_store)

    results = await recall_module.search_memories(
        session=None,
        query="我现在的长期偏好和项目约束是什么？",
        session_id="s1",
        limit=2,
    )

    assert [memory.id for memory in results] == [2, 1]


@pytest.mark.asyncio
async def test_search_memories_uses_keyword_matches_before_fallback(monkeypatch):
    """当整句命不中但关键词能命中时，应优先返回关键词检索结果。"""
    now = datetime.now(UTC)
    memory = FakeMemory(id=3, content="将记忆层接入LangGraph。", priority=100, created_at=now, updated_at=now)

    async def fake_search_memories_from_store(session, query, session_id=None, user_id=None, limit=5):
        if query in {"我现在的长期目标是什么", "目标", "计划", "想做", "后续"}:
            return [memory]
        return []

    async def fake_list_memories_from_store(session, session_id, limit=20):
        raise AssertionError("关键词召回已命中时，不应再走 fallback。")

    monkeypatch.setattr(recall_module, "search_memories_from_store", fake_search_memories_from_store)
    monkeypatch.setattr(recall_module, "list_memories_from_store", fake_list_memories_from_store)

    results = await recall_module.search_memories(
        session=None,
        query="我现在的长期目标是什么？",
        session_id="s1",
        limit=2,
    )

    assert [memory.id for memory in results] == [3]


def test_trim_memories_for_injection_limits_similar_topic_and_respects_stable_coverage():
    """若 persona/scenario 已覆盖主题，则相似 L1 不应继续大量注入。"""
    now = datetime.now(UTC)
    memories = [
        FakeMemory(id=1, content="用户偏好在合作中优先使用中文注释。", priority=89, created_at=now, updated_at=now),
        FakeMemory(id=2, content="用户偏好优先使用中文注释，解释保持简洁。", priority=88, created_at=now, updated_at=now),
        FakeMemory(id=3, content="memo项目应保留MySQL和Redis，不切换到SQLite。", priority=91, created_at=now, updated_at=now, memory_type="constraint"),
    ]

    trimmed = recall_module._trim_memories_for_injection(
        memories,
        query="你记得我的协作偏好和当前项目约束吗？",
        persona_text="[稳定用户画像]\n用户偏好中文协作，尤其希望代码注释优先使用中文。沟通与说明风格上倾向简洁直接。",
        scenario_text="[相关场景]\n- 项目存储约束: memo 项目当前保留 MySQL 和 Redis，不切换到 SQLite。",
        max_items=3,
    )

    assert len(trimmed) <= 1
    assert all("中文注释" not in memory.content for memory in trimmed)


def test_select_related_scenarios_prefers_memory_linked_scenarios():
    """scenario 应优先选择与本轮命中记忆相关的场景。"""
    now = datetime.now(UTC)
    memories = [FakeMemory(id=10, content="用户偏好中文注释。", priority=80, created_at=now, updated_at=now)]
    scenarios = [
        SimpleNamespace(id=1, title="协作偏好", summary="偏好中文协作。", source_memory_ids=[10]),
        SimpleNamespace(id=2, title="其他", summary="其他主题。", source_memory_ids=[99]),
    ]
    related = recall_module._select_related_scenarios(memories, scenarios)
    assert [scenario.id for scenario in related] == [1]


@pytest.mark.asyncio
async def test_recall_memory_bundle_prefers_vector_hits_and_backfills_sql(monkeypatch):
    """向量命中后，应按 sql_id 回表拿到 memory/scenario/persona/conversation 真内容。"""
    now = datetime.now(UTC)
    memory = FakeMemory(id=11, content="用户偏好中文注释。", priority=95, created_at=now, updated_at=now)
    scenario = SimpleNamespace(id=21, title="协作偏好", summary="偏好中文协作。", source_memory_ids=[11])
    persona = SimpleNamespace(id=31, content="用户偏好中文协作。", version=1)
    summary_event = SimpleNamespace(
        id=41,
        event_id="evt-41",
        event_type="user_message",
        source="user",
        actor="user",
        content_text="以后请优先用中文注释，并保持解释简洁。",
        summary_text="用户要求后续协作优先使用中文注释，解释保持简洁。",
    )
    raw_event = SimpleNamespace(
        id=42,
        event_id="evt-42",
        event_type="user_message",
        source="user",
        actor="user",
        content_text="这个 memo 项目先保留 MySQL 和 Redis，不要切 SQLite。",
        summary_text="memo 项目当前约束是保留 MySQL 和 Redis，不切换到 SQLite。",
    )
    hits = [
        SimpleNamespace(doc_type="persona", sql_id=31, user_id="u1", session_id="s1", chunk_index=0, role=None, score=0.99, content_hash="p"),
        SimpleNamespace(doc_type="scenario", sql_id=21, user_id="u1", session_id="s1", chunk_index=0, role=None, score=0.95, content_hash="s"),
        SimpleNamespace(doc_type="memory", sql_id=11, user_id="u1", session_id="s1", chunk_index=0, role=None, score=0.94, content_hash="m"),
        SimpleNamespace(doc_type="conversation_summary", sql_id=41, event_id="evt-41", user_id="u1", session_id="s1", chunk_index=0, role="user", score=0.935, content_hash="cs"),
        SimpleNamespace(doc_type="conversation_chunk", sql_id=42, event_id="evt-42", user_id="u1", session_id="s1", chunk_index=0, role="user", score=0.93, content_hash="c"),
    ]

    async def fake_search_vectors(query, *, user_id, session_id, limit_by_type=None, top_k=12):
        return hits

    async def fake_get_personas_by_ids(session, ids):
        return [persona]

    async def fake_get_scenarios_by_ids(session, ids):
        return [scenario]

    async def fake_get_memories_by_ids(session, ids):
        return [memory]

    async def fake_get_memory_events_by_ids(session, ids):
        rows = {41: summary_event, 42: raw_event}
        return [rows[item] for item in ids if item in rows]

    monkeypatch.setattr(recall_module, "search_vectors", fake_search_vectors)
    monkeypatch.setattr(recall_module, "get_personas_by_ids", fake_get_personas_by_ids)
    monkeypatch.setattr(recall_module, "get_scenarios_by_ids", fake_get_scenarios_by_ids)
    monkeypatch.setattr(recall_module, "get_memories_by_ids", fake_get_memories_by_ids)
    monkeypatch.setattr(recall_module, "get_memory_events_by_ids", fake_get_memory_events_by_ids)
    async def fake_get_active_persona(*args, **kwargs):
        return None

    async def fake_list_scenarios_by_user(*args, **kwargs):
        return []

    monkeypatch.setattr(recall_module, "get_active_persona", fake_get_active_persona)
    monkeypatch.setattr(recall_module, "list_scenarios_by_user", fake_list_scenarios_by_user)

    result = await recall_module.recall_memory_bundle(
        session=None,
        session_id="s1",
        user_id="u1",
        query="你记得我的偏好吗？",
    )

    assert result.recalled_scenario_ids == [21]
    assert result.recalled_persona_ids == [31]
    assert result.recalled_summary_event_ids == [41]
    assert result.recalled_conversation_ids == [42]
    assert result.vector_hits
    assert result.summary_vector_hits
    assert result.raw_vector_hits
    assert result.recalled_memories == []
    assert "[相关长文本摘要]" in result.summary_context_text
    assert "[相关原始对话片段]" in result.raw_chunk_context_text
    assert "[稳定用户画像]" in result.model_input
    assert "[相关场景]" in result.model_input
    assert "[相关长文本摘要]" in result.model_input
