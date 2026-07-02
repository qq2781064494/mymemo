"""memo extract facade：对外保留旧入口，内部转调 Memo Extraction Adapter。"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.extraction.parser import parse_extracted_candidates
from app.memo.extraction_adapter import build_memo_l1_extraction_profile
from app.memo.extraction_adapter import extract_l1_from_events
from app.memo.extraction_rules import dedupe_payloads as _dedupe_payloads
from app.memo.extraction_rules import is_long_lived_memory as _is_long_lived_memory
from app.memo.extraction_rules import normalize_payload as _normalize_payload
from app.memo.types import ExtractResult
from app.memo.types import ExtractedMemoryPayload


def _parse_memories(raw_text: str) -> list[ExtractedMemoryPayload]:
    """兼容旧测试入口：用通用 parser 解析，再映射回 memo 记忆对象。"""
    profile = build_memo_l1_extraction_profile()
    candidates = parse_extracted_candidates(raw_text, profile)
    return [
        ExtractedMemoryPayload(
            memory_type=item.item_type,  # type: ignore[arg-type]
            content=item.content,
            priority=item.priority,
            source_refs=item.source_refs,
        )
        for item in candidates
    ]


async def extract_l1_memories_for_session(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str,
    message_limit: int = 10,
) -> ExtractResult:
    """对外保留旧函数名，内部统一交给 adapter 实现。"""
    return await extract_l1_from_events(
        session,
        session_id=session_id,
        user_id=user_id,
        message_limit=message_limit,
    )


async def extract_memories_for_session(
    session: AsyncSession,
    session_id: str,
    message_limit: int = 10,
) -> ExtractResult:
    """兼容旧接口：没有显式 user_id 时回退为 session_id。"""
    return await extract_l1_memories_for_session(
        session,
        session_id=session_id,
        user_id=session_id,
        message_limit=message_limit,
    )
