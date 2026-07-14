"""外部提取结果导入 memo 的测试。"""

from types import SimpleNamespace

import pytest

from app.memo.external_ingest import ingest_candidates
from app.memo.external_ingest import ingest_memories
from app.memo.types import ExternalExtractCandidate
from app.memo.types import ExternalMemoryPayload


class FakeSession:
    """最小 session 假对象，只提供 commit。"""

    async def commit(self):
        return None


@pytest.mark.asyncio
async def test_ingest_candidates_enriches_source_refs(monkeypatch):
    """外部候选项导入时，应补齐 source、session_id、user_id 和 ingest_mode。"""
    inserted_payloads: list[dict] = []

    async def fake_search_similar_documents(*args, **kwargs):
        return []

    async def fake_find_similar_memory(*args, **kwargs):
        return None

    async def fake_insert_memory(*args, **kwargs):
        inserted_payloads.append(kwargs)
        return SimpleNamespace(id=101)

    monkeypatch.setattr("app.memo.extract.search_similar_documents", fake_search_similar_documents)
    monkeypatch.setattr("app.memo.extract.find_similar_memory", fake_find_similar_memory)
    monkeypatch.setattr("app.memo.extract.insert_memory", fake_insert_memory)

    result = await ingest_candidates(
        FakeSession(),
        user_id="u1",
        session_id="s1",
        source="custom-extractor",
        candidates=[
            ExternalExtractCandidate(
                item_type="preference",
                content="用户偏好中文注释。",
                priority=88,
                source_refs={"external_run_id": "run-1", "external_candidate_id": "c1"},
            )
        ],
    )

    # 外部候选导入最核心的是 source_refs 要被补齐成 memo 内部统一溯源格式。
    assert result.inserted_count == 1
    assert inserted_payloads
    assert inserted_payloads[0]["source_refs"]["source"] == "custom-extractor"
    assert inserted_payloads[0]["source_refs"]["ingest_mode"] == "candidate"
    assert inserted_payloads[0]["source_refs"]["session_id"] == "s1"
    assert inserted_payloads[0]["source_refs"]["user_id"] == "u1"
    assert result.quality_metrics
    # 质量指标用于导入报告和调试页面，不能只插入成功却不产出统计。
    assert result.quality_metrics["external_candidate_count"] == 1
    assert result.quality_metrics["mapped_payload_count"] == 1


@pytest.mark.asyncio
async def test_ingest_candidates_skips_invalid_item_type(monkeypatch):
    """不受 memo 支持的外部候选类型不应进入 memories。"""

    async def fake_search_similar_documents(*args, **kwargs):
        return []

    async def fake_find_similar_memory(*args, **kwargs):
        return None

    async def fake_insert_memory(*args, **kwargs):
        raise AssertionError("非法 item_type 不应触发 insert_memory。")

    monkeypatch.setattr("app.memo.extract.search_similar_documents", fake_search_similar_documents)
    monkeypatch.setattr("app.memo.extract.find_similar_memory", fake_find_similar_memory)
    monkeypatch.setattr("app.memo.extract.insert_memory", fake_insert_memory)

    result = await ingest_candidates(
        FakeSession(),
        user_id="u1",
        session_id="s1",
        candidates=[
            ExternalExtractCandidate(
                item_type="note",
                content="这只是外部笔记，不是 memo 支持的类型。",
                priority=50,
                source_refs={},
            )
        ],
    )

    # 不支持的候选类型应该在映射阶段就被过滤，而不是落到 insert_memory 再失败。
    assert result.inserted_count == 0
    assert result.skipped_count == 1
    assert result.quality_metrics
    assert result.quality_metrics["invalid_candidate_count"] == 1
    assert result.quality_metrics["mapped_payload_count"] == 0


@pytest.mark.asyncio
async def test_ingest_memories_filters_short_lived_payload(monkeypatch):
    """外部直接导入 memory 时，仍要经过 memo 的长期过滤。"""

    async def fake_search_similar_documents(*args, **kwargs):
        return []

    async def fake_find_similar_memory(*args, **kwargs):
        return None

    async def fake_insert_memory(*args, **kwargs):
        raise AssertionError("明显短期内容不应进入 memories。")

    monkeypatch.setattr("app.memo.extract.search_similar_documents", fake_search_similar_documents)
    monkeypatch.setattr("app.memo.extract.find_similar_memory", fake_find_similar_memory)
    monkeypatch.setattr("app.memo.extract.insert_memory", fake_insert_memory)

    result = await ingest_memories(
        FakeSession(),
        user_id="u1",
        session_id="s1",
        memories=[
            ExternalMemoryPayload(
                memory_type="goal",
                content="这次先做一下。",
                priority=70,
                source_refs={},
            )
        ],
    )

    # 即使外部系统直接给出“memory”，memo 仍然要坚持自己的长期性过滤标准。
    assert result.inserted_count == 0
    assert result.skipped_count == 1
    assert result.quality_metrics
    assert result.quality_metrics["external_memory_count"] == 1
    assert result.quality_metrics["short_lived_filtered_count"] == 1
