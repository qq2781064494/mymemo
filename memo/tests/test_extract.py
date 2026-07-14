"""extract 解析逻辑测试。"""

from types import SimpleNamespace

import pytest

from app.memo.extract import ExtractionProfile
from app.memo.extract import ExtractionSourceItem
from app.memo.extract import ExtractedCandidate
from app.memo.extract import _dedupe_payloads
from app.memo.extract import _enrich_payload_source_refs
from app.memo.extract import _is_long_lived_memory
from app.memo.extract import _normalize_payload
from app.memo.extract import _parse_memories
from app.memo.extract import build_extraction_messages
from app.memo.extract import clean_candidates
from app.memo.extract import event_to_source_item
from app.memo.extract import parse_extracted_candidates
from app.memo.extract import persist_memory_payloads
from app.memo.extract import run_extraction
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

    monkeypatch.setattr("app.memo.extract.get_recent_extractable_events", fake_get_recent_extractable_events)
    monkeypatch.setattr("app.memo.extract.get_extraction_client", lambda task: FakeClient())
    monkeypatch.setattr("app.memo.extract.get_extraction_model_config", lambda task: SimpleNamespace(model="extract-test"))
    monkeypatch.setattr("app.memo.extract.search_similar_documents", fake_search_similar_documents)
    monkeypatch.setattr("app.memo.extract.insert_memory", fake_insert_memory)

    from app.memo.extract import extract_l1_memories_for_session

    result = await extract_l1_memories_for_session(
        FakeSession(),
        session_id="s1",
        user_id="u1",
    )

    assert result.inserted_count == 0
    assert result.skipped_count == 1
    assert result.quality_metrics
    assert result.quality_metrics["raw_candidate_count"] == 1
    assert result.quality_metrics["duplicate_skipped_count"] == 1
    assert result.quality_metrics["inserted_count"] == 0
    assert result.quality_metrics["l1_quality_summary"] == {
        "status": "duplicates",
        "next_action": "no_new_memory_needed",
        "raw_candidate_count": 1,
        "payload_count": 1,
        "deduped_payload_count": 1,
        "within_run_dropped_count": 0,
        "filtered_count": 0,
        "short_lived_filtered_count": 0,
        "low_long_lived_score_filtered_count": 0,
        "duplicate_skipped_count": 1,
        "inserted_count": 0,
        "skipped_count": 1,
        "scene_hint_coverage_rate": 0.0,
        "scene_hint_l2_ready": False,
        "long_lived_score_present_count": 0,
        "long_lived_score_missing_count": 1,
    }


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

    monkeypatch.setattr("app.memo.extract.get_recent_extractable_events", fake_get_recent_extractable_events)
    monkeypatch.setattr("app.memo.extract.get_extraction_client", lambda task: FakeClient())
    monkeypatch.setattr("app.memo.extract.get_extraction_model_config", lambda task: SimpleNamespace(model="extract-test"))

    from app.memo.extract import extract_l1_memories_for_session

    result = await extract_l1_memories_for_session(FakeSession(), session_id="s1", user_id="u1")
    assert result.source_message_count == 1
    assert result.quality_metrics
    assert result.quality_metrics["source_item_count"] == 1
    assert result.quality_metrics["raw_candidate_count"] == 0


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


def test_parse_memories_keeps_scene_hint():
    """L1 提取结果应保留 scene_hint，方便 L2 优先按场景归并。"""
    raw = """
[
  {
    "memory_type": "preference",
    "content": "用户偏好中文注释。",
    "priority": 88,
    "source_refs": {"message_ids": [1]},
    "scene_hint": "中文协作与简洁表达偏好",
    "scene_reason": "该记忆描述了稳定协作风格。"
  }
]
"""
    parsed = _parse_memories(raw)
    assert parsed[0].scene_hint == "中文协作与简洁表达偏好"
    assert parsed[0].scene_reason == "该记忆描述了稳定协作风格。"


def test_parse_memories_keeps_long_lived_score():
    """L1 提取结果应保留长期性评分，供落库前质量过滤使用。"""
    raw = """
[
  {
    "memory_type": "constraint",
    "content": "memo 项目保留 MySQL 和 Redis。",
    "priority": 90,
    "long_lived_score": 120,
    "source_refs": {"message_ids": [1]},
    "scene_hint": "项目存储方案约束",
    "scene_reason": "该记忆描述稳定项目约束。"
  }
]
"""
    parsed = _parse_memories(raw)
    assert parsed[0].long_lived_score == 100


def test_clean_candidates_keeps_scene_hint():
    """候选清洗不能丢掉 L1 给 L2 的场景提示。"""
    profile = ExtractionProfile(
        name="memo-l1-test",
        task="extract",
        system_prompt="只返回 JSON。",
        instruction_text="提取长期记忆。",
        allowed_source_types={"user_message"},
        allowed_item_types={"preference"},
    )
    cleaned = clean_candidates(
        [
            ExtractedCandidate(
                item_type="preference",
                content=" 用户偏好中文注释。 ",
                priority=120,
                source_refs={"message_ids": [1]},
                scene_hint="中文协作与简洁表达偏好",
                scene_reason="该候选描述稳定协作风格。",
            )
        ],
        profile,
    )

    assert len(cleaned) == 1
    assert cleaned[0].priority == 100
    assert cleaned[0].scene_hint == "中文协作与简洁表达偏好"
    assert cleaned[0].scene_reason == "该候选描述稳定协作风格。"


def test_clean_candidates_keeps_long_lived_score():
    """候选清洗应保留 long_lived_score，避免后续质量过滤失效。"""
    profile = ExtractionProfile(
        name="memo-l1-test",
        task="extract",
        system_prompt="只返回 JSON。",
        instruction_text="提取长期记忆。",
        allowed_source_types={"user_message"},
        allowed_item_types={"preference"},
    )
    cleaned = clean_candidates(
        [
            ExtractedCandidate(
                item_type="preference",
                content="用户偏好中文注释。",
                priority=90,
                source_refs={"message_ids": [1]},
                long_lived_score=72,
            )
        ],
        profile,
    )

    assert cleaned[0].long_lived_score == 72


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


@pytest.mark.asyncio
async def test_persist_memory_payloads_filters_low_long_lived_score(monkeypatch):
    """长期性评分过低的候选不应进入 memories，并应进入质量指标。"""

    class FakeSession:
        async def commit(self):
            return None

    async def fake_search_similar_documents(*args, **kwargs):
        return []

    async def fake_find_similar_memory(*args, **kwargs):
        return None

    async def fake_insert_memory(*args, **kwargs):
        raise AssertionError("低 long_lived_score 的候选不应写入 memories。")

    monkeypatch.setattr("app.memo.extract.search_similar_documents", fake_search_similar_documents)
    monkeypatch.setattr("app.memo.extract.find_similar_memory", fake_find_similar_memory)
    monkeypatch.setattr("app.memo.extract.insert_memory", fake_insert_memory)

    result = await persist_memory_payloads(
        FakeSession(),
        session_id="s1",
        user_id="u1",
        source_message_count=1,
        payloads=[
            ExtractedMemoryPayload(
                memory_type="preference",
                content="用户暂时想试一下某个按钮。",
                priority=50,
                source_refs={"message_ids": [1]},
                long_lived_score=40,
            )
        ],
    )

    assert result.inserted_count == 0
    assert result.skipped_count == 1
    assert result.quality_metrics
    assert result.quality_metrics["low_long_lived_score_filtered_count"] == 1
    assert result.quality_metrics["filter_reason_counts"]["low_long_lived_score"] == 1
    assert result.quality_metrics["payload_long_lived_score_summary"] == {
        "present_count": 1,
        "missing_count": 0,
        "min": 40,
        "max": 40,
        "avg": 40.0,
    }
    assert result.quality_metrics["l1_quality_summary"]["status"] == "filtered"
    assert result.quality_metrics["l1_quality_summary"]["filtered_count"] == 1
    assert result.quality_metrics["l1_quality_summary"]["next_action"] == "tighten_or_review_l1_prompt"


@pytest.mark.asyncio
async def test_persist_memory_payloads_reports_scene_hint_summary(monkeypatch):
    """L1 写入时要记录 scene_hint 覆盖率，方便回放发现 L2 分组线索缺失。"""

    class FakeSession:
        async def commit(self):
            return None

    async def fake_search_similar_documents(*args, **kwargs):
        return []

    async def fake_find_similar_memory(*args, **kwargs):
        return None

    async def fake_insert_memory(*args, **kwargs):
        return SimpleNamespace(id=123)

    monkeypatch.setattr("app.memo.extract.search_similar_documents", fake_search_similar_documents)
    monkeypatch.setattr("app.memo.extract.find_similar_memory", fake_find_similar_memory)
    monkeypatch.setattr("app.memo.extract.insert_memory", fake_insert_memory)

    result = await persist_memory_payloads(
        FakeSession(),
        session_id="s1",
        user_id="u1",
        source_message_count=2,
        payloads=[
            ExtractedMemoryPayload(
                memory_type="preference",
                content="用户偏好中文注释。",
                priority=88,
                source_refs={"message_ids": [1]},
                scene_hint="中文协作偏好",
                scene_reason="长期协作风格",
                long_lived_score=90,
            ),
            ExtractedMemoryPayload(
                memory_type="preference",
                content="用户偏好解释保持简洁。",
                priority=86,
                source_refs={"message_ids": [2]},
                scene_hint="中文协作偏好",
                scene_reason="长期协作风格",
                long_lived_score=91,
            ),
            ExtractedMemoryPayload(
                memory_type="constraint",
                content="memo 项目必须保留 MySQL 和 Redis。",
                priority=90,
                source_refs={"message_ids": [3]},
                scene_hint=None,
                long_lived_score=92,
            ),
        ],
    )

    assert result.inserted_count == 3
    assert result.quality_metrics
    assert result.quality_metrics["scene_hint_summary"] == {
        "total_count": 3,
        "present_count": 2,
        "missing_count": 1,
        "coverage_rate": 0.6667,
        "unique_count": 1,
        "top_hints": ["中文协作偏好"],
        "ready_group_count": 1,
        "ready_groups": [{"scene_hint": "中文协作偏好", "payload_indexes": [0, 1], "memory_count": 2}],
        "singleton_hints": [],
        "l2_ready": True,
    }
    assert result.quality_metrics["l1_quality_summary"] == {
        "status": "inserted",
        "next_action": "continue_l2_grouping",
        "raw_candidate_count": 3,
        "payload_count": 3,
        "deduped_payload_count": 3,
        "within_run_dropped_count": 0,
        "filtered_count": 0,
        "short_lived_filtered_count": 0,
        "low_long_lived_score_filtered_count": 0,
        "duplicate_skipped_count": 0,
        "inserted_count": 3,
        "skipped_count": 0,
        "scene_hint_coverage_rate": 0.6667,
        "scene_hint_l2_ready": True,
        "long_lived_score_present_count": 3,
        "long_lived_score_missing_count": 0,
    }


def test_event_to_source_item_keeps_attachment_refs_as_extraction_metadata():
    """事件带附件时，提取输入应能看到附件真源引用，但不把附件正文混进真源层定义。"""
    event = SimpleNamespace(
        id=1,
        event_id="evt-1",
        event_type="user_message",
        actor="user",
        content_text="请结合附件看一下这个需求。",
        summary_text=None,
        session_id="s1",
        user_id="u1",
        turn_id="t1",
        content_json={
            "attachment_refs": [
                {
                    "attachment_id": "att-1",
                    "file_name": "需求说明.pdf",
                    "mime_type": "application/pdf",
                    "attachment_type": "document",
                }
            ]
        },
    )

    item = event_to_source_item(event)

    assert item is not None
    assert "[attachment_refs]" in item.content
    assert item.metadata["attachment_refs"][0]["attachment_id"] == "att-1"


def test_build_extraction_messages_includes_source_meta_for_audit_chain():
    """L1 prompt 应显式带上 L0 回表索引，不能只靠正文自然语言描述来源。"""
    profile = ExtractionProfile(
        name="memo-l1-test",
        task="extract",
        system_prompt="只返回 JSON。",
        instruction_text="提取长期记忆。",
        allowed_source_types={"user_message"},
        allowed_item_types={"preference"},
    )
    messages = build_extraction_messages(
        profile=profile,
        items=[
            ExtractionSourceItem(
                item_id=1,
                source_type="user_message",
                role="user",
                content="请结合附件看需求。",
                metadata={
                    "event_id": "evt-1",
                    "session_id": "s1",
                    "user_id": "u1",
                    "turn_id": "turn-1",
                    "attachment_refs": [{"attachment_id": "att-1"}],
                },
            )
        ],
    )

    user_prompt = messages[-1]["content"]
    assert "[source_meta]" in user_prompt
    assert "event_id=evt-1" in user_prompt
    assert "turn_id=turn-1" in user_prompt
    assert "attachment_ids=['att-1']" in user_prompt


def test_enrich_payload_source_refs_adds_event_and_attachment_links():
    """提取后的 source_refs 应补齐 event_ids 和 attachment_ids，保证可追溯。"""
    payload = ExtractedMemoryPayload(
        memory_type="preference",
        content="用户偏好参考附件后讨论需求。",
        priority=80,
        source_refs={"message_ids": [1]},
    )
    item_by_id = {
        1: ExtractionSourceItem(
            item_id=1,
            source_type="user_message",
            role="user",
            content="请结合附件看一下这个需求。",
            metadata={
                "event_id": "evt-1",
                "attachment_refs": [{"attachment_id": "att-1"}],
            },
        )
    }

    enriched = _enrich_payload_source_refs(
        payload,
        item_by_id=item_by_id,
        session_id="s1",
        user_id="u1",
    )

    assert enriched.source_refs["session_id"] == "s1"
    assert enriched.source_refs["user_id"] == "u1"
    assert enriched.source_refs["event_ids"] == [1]
    assert enriched.source_refs["event_public_ids"] == ["evt-1"]
    assert enriched.source_refs["attachment_ids"] == ["att-1"]
    assert enriched.scene_hint is None


@pytest.mark.asyncio
async def test_run_extraction_respects_profile_source_whitelist(monkeypatch):
    """profile 应能决定哪些 source 会真正参与提取。"""

    class FakeResponse:
        class Choice:
            class Message:
                content = '[{"item_type":"fact","content":"用户明确要求中文注释。","priority":90,"source_refs":{"message_ids":[1]}}]'

            message = Message()

        choices = [Choice()]

    class FakeClient:
        class Chat:
            class Completions:
                async def create(self, **kwargs):
                    prompt_text = kwargs["messages"][-1]["content"]
                    assert "memory_injection" in prompt_text
                    assert "assistant_message" not in prompt_text
                    return FakeResponse()

            completions = Completions()

        chat = Chat()

    profile = ExtractionProfile(
        name="generic-test",
        task="extract",
        system_prompt="只返回 JSON。",
        instruction_text="请提取结构化候选。",
        allowed_source_types={"memory_injection"},
        allowed_item_types={"fact"},
    )
    items = [
        ExtractionSourceItem(item_id=1, source_type="memory_injection", role="memory", content="这是注入摘要。"),
        ExtractionSourceItem(item_id=2, source_type="assistant_message", role="assistant", content="这条不应进入提取。"),
    ]

    monkeypatch.setattr("app.memo.extract.get_extraction_client", lambda task: FakeClient())
    monkeypatch.setattr("app.memo.extract.get_extraction_model_config", lambda task: SimpleNamespace(model="extract-test"))

    result = await run_extraction(profile, items, task="extract", context={"session_id": "s1"})

    assert result.source_item_count == 1
    assert result.candidate_count == 1
    assert result.candidates[0].item_type == "fact"
    assert result.quality_metrics
    assert result.quality_metrics["candidate_long_lived_score_summary"] == {
        "present_count": 0,
        "missing_count": 1,
        "min": None,
        "max": None,
        "avg": None,
    }


@pytest.mark.asyncio
async def test_run_extraction_reports_long_lived_score_summary(monkeypatch):
    """提取质量指标应汇总模型候选的长期性评分，便于观察 prompt 质量。"""

    class FakeResponse:
        class Choice:
            class Message:
                content = """
[
  {"item_type":"fact","content":"用户长期维护 memo 项目。","priority":90,"long_lived_score":80,"source_refs":{"message_ids":[1]}},
  {"item_type":"fact","content":"用户希望长期保留 MySQL。","priority":88,"long_lived_score":100,"source_refs":{"message_ids":[1]}}
]
"""

            message = Message()

        choices = [Choice()]

    class FakeClient:
        class Chat:
            class Completions:
                async def create(self, **kwargs):
                    return FakeResponse()

            completions = Completions()

        chat = Chat()

    profile = ExtractionProfile(
        name="score-summary-test",
        task="extract",
        system_prompt="只返回 JSON。",
        instruction_text="请提取结构化候选。",
        allowed_source_types={"user_message"},
        allowed_item_types={"fact"},
    )
    items = [ExtractionSourceItem(item_id=1, source_type="user_message", role="user", content="我长期维护 memo，保留 MySQL。")]

    monkeypatch.setattr("app.memo.extract.get_extraction_client", lambda task: FakeClient())
    monkeypatch.setattr("app.memo.extract.get_extraction_model_config", lambda task: SimpleNamespace(model="extract-test"))

    result = await run_extraction(profile, items, task="extract", context={"session_id": "s1"})

    assert result.quality_metrics
    assert result.quality_metrics["candidate_long_lived_score_summary"] == {
        "present_count": 2,
        "missing_count": 0,
        "min": 80,
        "max": 100,
        "avg": 90.0,
    }


def test_run_extraction_parser_accepts_memory_type_alias():
    """解析器需要兼容 memo 侧的 memory_type 字段命名。"""
    profile = ExtractionProfile(
        name="alias-test",
        task="extract",
        system_prompt="",
        instruction_text="",
        allowed_source_types={"user_message"},
        allowed_item_types={"preference"},
    )
    candidates = parse_extracted_candidates(
        '[{"memory_type":"preference","content":"用户偏好中文注释。","priority":80,"source_refs":{"message_ids":[1]}}]',
        profile,
    )
    assert len(candidates) == 1
    assert candidates[0].item_type == "preference"
