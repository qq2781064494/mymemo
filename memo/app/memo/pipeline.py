"""渐进式记忆流水线调度逻辑。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app.memo.storage import count_memories_since
from app.memo.storage import count_scenarios_since
from app.memo.storage import get_or_create_pipeline_state
from app.memo.storage import update_pipeline_state


EXTRACT_CONVERSATION_THRESHOLD = 1
L2_MEMORY_THRESHOLD = 3
L2_INTERVAL = timedelta(minutes=10)
PERSONA_SCENARIO_THRESHOLD = 1
PERSONA_INTERVAL = timedelta(hours=6)


def _now() -> datetime:
    """返回去掉时区信息的 UTC 时间，便于与 MySQL datetime 对齐。"""
    return datetime.now(UTC).replace(tzinfo=None)


async def mark_capture_and_check_extract(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
) -> bool:
    """在 capture 后累计待提取轮次，并判断是否该触发 L1。"""
    state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id)
    state.conversation_count += 1
    state.pending_conversation_count += 1

    should_extract = state.pending_conversation_count >= EXTRACT_CONVERSATION_THRESHOLD
    if should_extract:
        state.pending_conversation_count = 0
        state.last_extract_at = _now()

    await session.commit()
    await session.refresh(state)
    return should_extract


async def should_schedule_l2(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    last_l2_at: datetime | None,
) -> bool:
    """根据 L1 累积量与时间间隔判断是否应该触发 L2。"""
    if last_l2_at is None:
        return True
    memory_count = await count_memories_since(session, user_id=user_id, session_id=session_id, since=last_l2_at)
    if memory_count >= L2_MEMORY_THRESHOLD:
        return True
    return _now() - last_l2_at >= L2_INTERVAL


async def should_schedule_persona(
    session: AsyncSession,
    *,
    user_id: str,
    last_persona_at: datetime | None,
) -> bool:
    """根据场景累积量与时间间隔判断是否应该刷新 persona。"""
    if last_persona_at is None:
        return True
    scenario_count = await count_scenarios_since(session, user_id=user_id, since=last_persona_at)
    if scenario_count >= PERSONA_SCENARIO_THRESHOLD:
        return True
    return _now() - last_persona_at >= PERSONA_INTERVAL


async def mark_l2_completed(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
) -> None:
    """更新某个 session 的最近 L2 执行时间。"""
    state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id)
    await update_pipeline_state(session, state, last_l2_at=_now())


async def mark_persona_completed(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
) -> None:
    """更新某个 session 的最近 persona 刷新时间。"""
    state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id)
    await update_pipeline_state(session, state, last_persona_at=_now())
