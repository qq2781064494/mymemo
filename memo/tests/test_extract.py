"""extract 解析逻辑测试。"""

from types import SimpleNamespace

import pytest

from app.memo.extract import _dedupe_payloads
from app.memo.extract import _is_long_lived_memory
from app.memo.extract import _normalize_payload
from app.memo.extract import _parse_memories
from app.memo.types import ExtractedMemoryPayload


@pytest.mark.asyncio
async def test_extract_skips_vector_similar_memory(monkeypatch):
    """当向量检索已命中高相似 L1 时，不应重复写入新 memory。"""

    class FakeSession:
        async def commit(self):
            return None

    async def fake_get_recent_extractable_events(session, session_id, limit=10):
        return [SimpleNamespace(id=1, event_type="user_message", actor="user", content_text="以后请优先用中文注释。", content_json=None)]

    class FakeResponse:
        class Choice:
            class Message:
                content = '[{"memory_type":"preference","content":"用户偏好中文注释。","priority":90,"source_refs":{"message_ids":[1]}}]'

            message = Message()

        choices = [Choice()]

    class FakeClient:
        class Chat:
            class Completions:
                async def create(self, **kwargs):
                    return FakeResponse()

            completions = Completions()

        chat = Chat()

    async def fake_search_similar_documents(*args, **kwargs):
        return [SimpleNamespace(doc_type="memory", sql_id=99, score=0.95)]

    async def fake_insert_memory(*args, **kwargs):
        raise AssertionError("命中高相似向量后不应继续插入 memory。")

    monkeypatch.setattr("app.memo.extraction_adapter.get_recent_extractable_events", fake_get_recent_extractable_events)
    monkeypatch.setattr("app.extraction.runner.get_extraction_client", lambda task: FakeClient())
    monkeypatch.setattr("app.extraction.runner.get_extraction_model_config", lambda task: SimpleNamespace(model="extract-test"))
    monkeypatch.setattr("app.memo.extraction_adapter.search_similar_documents", fake_search_similar_documents)
    monkeypatch.setattr("app.memo.extraction_adapter.insert_memory", fake_insert_memory)

    from app.memo.extract import extract_l1_memories_for_session

    result = await extract_l1_memories_for_session(
        FakeSession(),
        session_id="s1",
        user_id="u1",
    )

    assert result.inserted_count == 0
    assert result.skipped_count == 1


@pytest.mark.asyncio
async def test_extract_ignores_memory_injection_events(monkeypatch):
    """提取阶段不应把 memory_injection 事件重新吸收成长期记忆。"""

    class FakeSession:
        async def commit(self):
            return None

    async def fake_get_recent_extractable_events(session, session_id, limit=10):
        return [
            SimpleNamespace(id=1, event_type="memory_injection", actor="memo_kernel", content_text="这段内容不该再被提取。", content_json=None),
            SimpleNamespace(id=2, event_type="assistant_message", actor="main_agent", content_text="以后请优先使用中文注释。", content_json=None),
        ]

    class FakeResponse:
        class Choice:
            class Message:
                content = "[]"

            message = Message()

        choices = [Choice()]

    class FakeClient:
        class Chat:
            class Completions:
                async def create(self, **kwargs):
                    prompt_text = kwargs["messages"][-1]["content"]
                    assert "memory_injection" not in prompt_text
                    assert "这段内容不该再被提取" not in prompt_text
                    return FakeResponse()

            completions = Completions()

        chat = Chat()

    monkeypatch.setattr("app.memo.extraction_adapter.get_recent_extractable_events", fake_get_recent_extractable_events)
    monkeypatch.setattr("app.extraction.runner.get_extraction_client", lambda task: FakeClient())
    monkeypatch.setattr("app.extraction.runner.get_extraction_model_config", lambda task: SimpleNamespace(model="extract-test"))

    from app.memo.extract import extract_l1_memories_for_session

    result = await extract_l1_memories_for_session(FakeSession(), session_id="s1", user_id="u1")
    assert result.source_message_count == 1


def test_parse_memories_accepts_json_fence():
    """确认 fenced JSON 也能被解析。"""
    raw = """```json
[
  {
    "memory_type": "preference",
    "content": "用户偏好先做本地模块。",
    "priority": 85,
    "source_refs": {"session_id": "s1", "message_ids": [1, 2]}
  }
]
```"""
    parsed = _parse_memories(raw)
    assert len(parsed) == 1
    assert parsed[0].memory_type == "preference"
    assert parsed[0].priority == 85
    assert parsed[0].source_refs["session_id"] == "s1"


def test_parse_memories_rejects_non_array_payload():
    """确认非数组 JSON 会被拒绝。"""
    with pytest.raises(ValueError):
        _parse_memories('{"memory_type":"fact"}')


def test_is_long_lived_memory_filters_short_lived_phrases():
    """明显偏短期的表述不应进入长期记忆。"""
    assert _is_long_lived_memory("用户长期偏好中文注释。") is True
    assert _is_long_lived_memory("这次先做一下。") is False
    assert _is_long_lived_memory("刚刚提到先试试。") is False


def test_dedupe_payloads_merges_similar_preferences():
    """同义偏好应在单次提取结果内被合并成更完整的一条。"""
    payloads = [
        _normalize_payload(
            ExtractedMemoryPayload(
                memory_type="preference",
                content="用户偏好在合作中优先使用中文注释",
                priority=80,
                source_refs={"message_ids": [1]},
            )
        ),
        _normalize_payload(
            ExtractedMemoryPayload(
                memory_type="preference",
                content="用户偏好优先使用中文注释，解释保持简洁",
                priority=88,
                source_refs={"message_ids": [2]},
            )
        ),
        _normalize_payload(
            ExtractedMemoryPayload(
                memory_type="preference",
                content="用户偏好简洁的解释风格",
                priority=70,
                source_refs={"message_ids": [3]},
            )
        ),
    ]

    deduped = _dedupe_payloads(payloads)

    assert 1 <= len(deduped) <= 2
    assert any("中文注释" in item.content and "简洁" in item.content for item in deduped)
    merged = next(item for item in deduped if "中文注释" in item.content)
    assert merged.priority == 88
    assert merged.source_refs["message_ids"] == [1, 2, 3]
