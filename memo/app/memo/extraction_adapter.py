"""Memo Extraction Adapter：把通用 extraction 能力映射到 memo 的 L1 长期记忆。"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models.event import MemoryEvent
from app.extraction.profiles import ExtractionProfile
from app.extraction.runner import run_extraction
from app.extraction.types import ExtractedCandidate
from app.extraction.types import ExtractionSourceItem
from app.memo.extraction_rules import VALID_MEMORY_TYPES
from app.memo.extraction_rules import dedupe_payloads
from app.memo.extraction_rules import is_long_lived_memory
from app.memo.extraction_rules import normalize_payload
from app.memo.storage import find_similar_memory
from app.memo.storage import get_recent_extractable_events
from app.memo.storage import insert_memory
from app.memo.types import ExtractResult
from app.memo.types import ExtractedMemoryPayload
from app.memo.vector_index import search_similar_documents


L1_EXTRACTION_SYSTEM_PROMPT = """你要从一段对话中提取可长期复用的记忆。
只返回 JSON 数组，不要输出任何额外说明。
每一项必须包含：
- memory_type: 取值只能是 preference、fact、constraint、goal
- content: 简洁中文句子
- priority: 1 到 100 的整数
- source_refs: 包含 session_id 和 message_ids 的对象

只提取长期有效、后续仍可能复用的记忆。
应保留：
- 稳定的用户偏好与协作风格
- 长期项目约束
- 持续性目标
- 未来多轮对话中仍可能复用的事实

不要保留：
- 一次性任务步骤
- 临时聊天上下文
- 同一意思的重复改写
- 寒暄或情绪化填充
- 助手冗长解释
- 之后大概率不会再用到的细节

`content` 的规则：
- 使用简洁的中文陈述句
- 一条记忆只表达一个稳定事实
- 不要把许多无关事实混成一个大总结
- 避免使用“这次”“刚刚”“当前这轮”“本轮提到”这类短期措辞
- 优先做稳定抽象，不要机械照抄原话
- 如果两条候选记忆高度相似，保留信息更完整的那条

不要输出 markdown。
"""


def build_memo_l1_extraction_profile() -> ExtractionProfile:
    """构造 memo L1 专用 profile，只负责定义提取语义，不负责落库。"""
    return ExtractionProfile(
        name="memo_l1",
        task="extract",
        system_prompt=L1_EXTRACTION_SYSTEM_PROMPT,
        instruction_text="下面是最近的多源上下文，请提取可复用的长期记忆，并以 JSON 数组返回。",
        allowed_source_types={"user_message", "assistant_message", "tool_result", "external_document"},
        allowed_item_types=set(VALID_MEMORY_TYPES),
        extra_hints=[
            "source_refs.message_ids 应尽量引用参与提取的 item_id。",
            "如果原文提供了 long_text_summary，可以把它作为辅助理解，但不要把摘要机械复制成记忆。",
        ],
    )


def event_to_source_item(event: MemoryEvent) -> ExtractionSourceItem | None:
    """把 memory event 统一映射成通用 extraction 输入对象。"""
    text = (event.content_text or "").strip()
    if not text:
        return None
    role_map = {
        "user_message": "user",
        "assistant_message": "assistant",
        "tool_result": "tool",
        "external_document": "document",
        "system_message": "system",
        "memory_injection": "memory",
        "agent_error": "error",
    }
    role = role_map.get(event.event_type)
    if role is None:
        return None
    if event.event_type == "tool_result":
        tool_name = ""
        if isinstance(event.content_json, dict):
            tool_name = str(event.content_json.get("tool_name") or "")
        text = f"[tool_result:{tool_name or event.actor}] {text}"
    return ExtractionSourceItem(
        item_id=event.id,
        source_type=event.event_type,
        role=role,
        actor=event.actor,
        content=text,
        summary_text=(str(getattr(event, "summary_text", "") or "").strip() or None),
        metadata={
            "session_id": getattr(event, "session_id", None),
            "user_id": getattr(event, "user_id", None),
            "turn_id": getattr(event, "turn_id", None),
        },
    )


def candidate_to_memory_payload(candidate: ExtractedCandidate) -> ExtractedMemoryPayload:
    """把通用候选项映射成 memo 的 L1 领域对象。"""
    return ExtractedMemoryPayload(
        memory_type=candidate.item_type,  # type: ignore[arg-type]
        content=candidate.content,
        priority=candidate.priority,
        source_refs=candidate.source_refs,
    )


async def extract_l1_from_events(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str,
    message_limit: int = 10,
) -> ExtractResult:
    """从事件真源读取输入，调用通用 extraction，再按 memo 规则落成 L1。"""
    events = await get_recent_extractable_events(session, session_id=session_id, limit=message_limit)
    items = [item for event in events if (item := event_to_source_item(event)) is not None]
    profile = build_memo_l1_extraction_profile()
    extraction_result = await run_extraction(
        profile,
        items,
        task="extract",
        context={"user_id": user_id, "session_id": session_id},
    )
    if extraction_result.source_item_count == 0:
        return ExtractResult(
            session_id=session_id,
            user_id=user_id,
            source_message_count=0,
            extracted_count=0,
            inserted_count=0,
            skipped_count=0,
            status="no_messages",
        )

    parsed = [normalize_payload(candidate_to_memory_payload(item)) for item in extraction_result.candidates]
    parsed = dedupe_payloads(parsed)
    inserted_count = 0
    skipped_count = 0
    inserted_memory_ids: list[int] = []
    for item in parsed:
        if not is_long_lived_memory(item.content):
            skipped_count += 1
            continue

        duplicate = None
        try:
            hits = await search_similar_documents(
                item.content,
                doc_type="memory",
                user_id=user_id,
                top_k=3,
            )
            duplicate = next(
                (
                    hit
                    for hit in hits
                    if hit.doc_type == "memory"
                    and hit.score >= get_settings().VECTOR_DEDUPE_MEMORY_THRESHOLD
                ),
                None,
            )
        except Exception:
            duplicate = None

        if duplicate is None:
            duplicate = await find_similar_memory(
                session,
                session_id=session_id,
                memory_type=item.memory_type,
                content=item.content,
            )
        if duplicate:
            skipped_count += 1
            continue

        source_refs: dict[str, Any] = {"session_id": session_id, "user_id": user_id, **item.source_refs}
        memory = await insert_memory(
            session,
            session_id=session_id,
            user_id=user_id,
            memory_type=item.memory_type,
            content=item.content,
            priority=item.priority,
            source_refs=source_refs,
        )
        inserted_count += 1
        inserted_memory_ids.append(memory.id)

    await session.commit()
    return ExtractResult(
        session_id=session_id,
        user_id=user_id,
        source_message_count=extraction_result.source_item_count,
        extracted_count=len(parsed),
        inserted_count=inserted_count,
        skipped_count=skipped_count,
        status="done",
        inserted_memory_ids=inserted_memory_ids,
    )
