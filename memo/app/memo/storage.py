"""底层数据库读写函数：只负责 CRUD，不负责业务编排。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.conversation import Conversation
from app.db.models.event import MemoryEvent
from app.db.models.memory import Memory
from app.db.models.persona import Persona
from app.db.models.pipeline_state import MemoPipelineState
from app.db.models.scenario import Scenario
from app.db.models.task import MemoTask
from app.memo.dedupe import are_memories_similar


EXTRACTABLE_EVENT_TYPES = {"user_message", "assistant_message", "tool_result", "external_document"}


async def get_memory_event_by_event_id(session: AsyncSession, event_id: str) -> MemoryEvent | None:
    """按 event_id 读取事件真源记录。"""
    result = await session.execute(select(MemoryEvent).where(MemoryEvent.event_id == event_id))
    return result.scalar_one_or_none()


async def get_memory_event_by_id(session: AsyncSession, event_id: int) -> MemoryEvent | None:
    """按自增主键读取事件真源记录。"""
    result = await session.execute(select(MemoryEvent).where(MemoryEvent.id == event_id))
    return result.scalar_one_or_none()


async def find_memory_event_by_dedupe_key(
    session: AsyncSession,
    *,
    session_id: str,
    turn_id: str | None,
    event_type: str,
    dedupe_key: str | None,
) -> MemoryEvent | None:
    """按同一轮 dedupe_key 查找重复事件。"""
    if not dedupe_key:
        return None
    result = await session.execute(
        select(MemoryEvent).where(
            MemoryEvent.session_id == session_id,
            MemoryEvent.turn_id == turn_id,
            MemoryEvent.event_type == event_type,
            MemoryEvent.dedupe_key == dedupe_key,
        )
    )
    return result.scalar_one_or_none()


async def create_memory_event(
    session: AsyncSession,
    *,
    event_id: str,
    user_id: str,
    session_id: str,
    event_type: str,
    source: str,
    actor: str,
    status: str,
    content_text: str | None = None,
    content_json: dict[str, Any] | None = None,
    summary_status: str = "not_needed",
    summary_model: str | None = None,
    turn_id: str | None = None,
    run_id: str | None = None,
    request_id: str | None = None,
    parent_event_id: str | None = None,
    dedupe_key: str | None = None,
    error_message: str | None = None,
) -> MemoryEvent:
    """创建一条事件真源记录，并保证 event_id / dedupe_key 幂等。"""
    existing = await get_memory_event_by_event_id(session, event_id)
    if existing is not None:
        return existing

    deduped = await find_memory_event_by_dedupe_key(
        session,
        session_id=session_id,
        turn_id=turn_id,
        event_type=event_type,
        dedupe_key=dedupe_key,
    )
    if deduped is not None:
        return deduped

    event = MemoryEvent(
        event_id=event_id,
        request_id=request_id,
        user_id=user_id,
        session_id=session_id,
        turn_id=turn_id,
        run_id=run_id,
        parent_event_id=parent_event_id,
        event_type=event_type,
        source=source,
        actor=actor,
        status=status,
        content_text=content_text,
        content_json=content_json,
        summary_status=summary_status,
        summary_model=summary_model,
        error_message=error_message,
        dedupe_key=dedupe_key,
    )
    session.add(event)
    await session.flush()
    await session.refresh(event)
    return event


async def get_conversation_by_event_id(session: AsyncSession, event_id: str) -> Conversation | None:
    """按投影事件 id 读取聊天消息视图。"""
    result = await session.execute(select(Conversation).where(Conversation.event_id == event_id))
    return result.scalar_one_or_none()


async def project_event_to_conversation(
    session: AsyncSession,
    *,
    event: MemoryEvent,
    role: str,
    content: str,
) -> Conversation:
    """把消息事件同步投影到 conversations 兼容表。"""
    existing = await get_conversation_by_event_id(session, event.event_id)
    if existing is not None:
        return existing

    conversation = Conversation(
        event_id=event.event_id,
        session_id=event.session_id,
        user_id=event.user_id,
        turn_id=event.turn_id,
        role=role,
        content=content,
        embedding_status="pending",
    )
    session.add(conversation)
    await session.flush()
    await session.refresh(conversation)
    return conversation


async def capture_message(
    session: AsyncSession,
    session_id: str,
    user_id: str,
    role: str,
    content: str,
    *,
    turn_id: str | None = None,
    event_id: str | None = None,
) -> Conversation:
    """写入单条原始对话消息。"""
    conversation = Conversation(
        event_id=event_id,
        session_id=session_id,
        user_id=user_id,
        turn_id=turn_id,
        role=role,
        content=content,
        embedding_status="pending",
    )
    session.add(conversation)
    await session.commit()
    await session.refresh(conversation)
    return conversation


async def capture_turn(
    session: AsyncSession,
    session_id: str,
    user_id: str,
    user_text: str,
    assistant_text: str,
    *,
    turn_id: str | None = None,
) -> tuple[Conversation, Conversation]:
    """一次性写入一轮 user/assistant 消息。"""
    user_message = Conversation(
        session_id=session_id,
        user_id=user_id,
        turn_id=turn_id,
        role="user",
        content=user_text,
        embedding_status="pending",
    )
    assistant_message = Conversation(
        session_id=session_id,
        user_id=user_id,
        turn_id=turn_id,
        role="assistant",
        content=assistant_text,
        embedding_status="pending",
    )
    session.add_all([user_message, assistant_message])
    await session.commit()
    await session.refresh(user_message)
    await session.refresh(assistant_message)
    return user_message, assistant_message


async def get_recent_conversations(
    session: AsyncSession,
    session_id: str,
    limit: int = 10,
) -> list[Conversation]:
    """取最近若干条对话，供提取逻辑使用。"""
    result = await session.execute(
        select(Conversation)
        .where(Conversation.session_id == session_id)
        .order_by(Conversation.created_at.desc(), Conversation.id.desc())
        .limit(limit)
    )
    return list(reversed(list(result.scalars())))


async def list_recent_events(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str | None = None,
    limit: int = 50,
) -> list[MemoryEvent]:
    """读取最近事件流，供调试面板或提取逻辑使用。"""
    stmt = select(MemoryEvent).where(MemoryEvent.session_id == session_id)
    if user_id:
        stmt = stmt.where(MemoryEvent.user_id == user_id)
    result = await session.execute(
        stmt.order_by(MemoryEvent.created_at.desc(), MemoryEvent.id.desc()).limit(limit)
    )
    return list(result.scalars())


async def get_memory_events_by_event_ids(session: AsyncSession, event_ids: list[str]) -> list[MemoryEvent]:
    """按 event_id 列表批量读取事件，保持传入顺序。"""
    if not event_ids:
        return []
    result = await session.execute(select(MemoryEvent).where(MemoryEvent.event_id.in_(event_ids)))
    rows = {row.event_id: row for row in result.scalars()}
    return [rows[event_id] for event_id in event_ids if event_id in rows]


async def get_memory_events_by_ids(session: AsyncSession, event_ids: list[int]) -> list[MemoryEvent]:
    """按自增主键批量读取事件，尽量保持传入顺序。"""
    if not event_ids:
        return []
    result = await session.execute(select(MemoryEvent).where(MemoryEvent.id.in_(event_ids)))
    rows = {row.id: row for row in result.scalars()}
    return [rows[event_id] for event_id in event_ids if event_id in rows]


async def get_recent_extractable_events(
    session: AsyncSession,
    *,
    session_id: str,
    limit: int = 10,
) -> list[MemoryEvent]:
    """读取最近可用于提取长期记忆的事件，并按时间正序返回。"""
    result = await session.execute(
        select(MemoryEvent)
        .where(
            MemoryEvent.session_id == session_id,
            MemoryEvent.event_type.in_(EXTRACTABLE_EVENT_TYPES),
            or_(MemoryEvent.status == "done", MemoryEvent.status == "partial"),
        )
        .order_by(MemoryEvent.created_at.desc(), MemoryEvent.id.desc())
        .limit(limit)
    )
    return list(reversed(list(result.scalars())))


async def get_conversation_by_id(session: AsyncSession, conversation_id: int) -> Conversation | None:
    """按主键读取单条原始对话。"""
    result = await session.execute(select(Conversation).where(Conversation.id == conversation_id))
    return result.scalar_one_or_none()


async def get_conversations_by_ids(session: AsyncSession, conversation_ids: list[int]) -> list[Conversation]:
    """按给定主键列表批量读取对话，并尽量保持传入顺序。"""
    if not conversation_ids:
        return []
    result = await session.execute(select(Conversation).where(Conversation.id.in_(conversation_ids)))
    rows = {row.id: row for row in result.scalars()}
    return [rows[conversation_id] for conversation_id in conversation_ids if conversation_id in rows]


async def get_conversation_context_by_ids(
    session: AsyncSession,
    *,
    session_id: str,
    conversation_ids: list[int],
    neighbor_window: int = 1,
    limit: int = 8,
) -> list[Conversation]:
    """按命中对话补回相邻上下文，便于 recall 注入原始事实片段。"""
    if not conversation_ids:
        return []
    result = await session.execute(
        select(Conversation)
        .where(Conversation.session_id == session_id)
        .order_by(Conversation.id.asc())
    )
    rows = list(result.scalars())
    if not rows:
        return []

    indexed = {row.id: index for index, row in enumerate(rows)}
    selected_indexes: set[int] = set()
    for conversation_id in conversation_ids:
        center = indexed.get(conversation_id)
        if center is None:
            continue
        for candidate_index in range(max(0, center - neighbor_window), min(len(rows), center + neighbor_window + 1)):
            selected_indexes.add(candidate_index)

    ordered = [rows[index] for index in sorted(selected_indexes)]
    return ordered[:limit]


async def list_memories(
    session: AsyncSession,
    session_id: str,
    limit: int = 20,
) -> list[Memory]:
    """列出某个 session 的最近记忆。"""
    result = await session.execute(
        select(Memory)
        .where(Memory.session_id == session_id)
        .order_by(Memory.created_at.desc(), Memory.id.desc())
        .limit(limit)
    )
    return list(result.scalars())


async def list_memories_by_user(
    session: AsyncSession,
    user_id: str,
    limit: int = 20,
) -> list[Memory]:
    """列出某个 user 的最近 L1 记忆。"""
    result = await session.execute(
        select(Memory)
        .where(Memory.user_id == user_id)
        .order_by(Memory.priority.desc(), Memory.updated_at.desc(), Memory.id.desc())
        .limit(limit)
    )
    return list(result.scalars())


async def get_memory_by_id(session: AsyncSession, memory_id: int) -> Memory | None:
    """按主键读取单条 L1 记忆。"""
    result = await session.execute(select(Memory).where(Memory.id == memory_id))
    return result.scalar_one_or_none()


async def get_memories_by_ids(session: AsyncSession, memory_ids: list[int]) -> list[Memory]:
    """按给定主键列表批量读取 L1 记忆，并保持传入顺序。"""
    if not memory_ids:
        return []
    result = await session.execute(select(Memory).where(Memory.id.in_(memory_ids)))
    rows = {row.id: row for row in result.scalars()}
    return [rows[memory_id] for memory_id in memory_ids if memory_id in rows]


async def search_memories(
    session: AsyncSession,
    query: str,
    session_id: str | None = None,
    user_id: str | None = None,
    limit: int = 5,
) -> list[Memory]:
    """用简单 SQL 模糊匹配实现第一版 recall。"""
    stmt = select(Memory).where(Memory.content.ilike(f"%{query}%"))
    if session_id:
        stmt = stmt.where(Memory.session_id == session_id)
    if user_id:
        stmt = stmt.where(Memory.user_id == user_id)
    result = await session.execute(stmt.order_by(Memory.priority.desc(), Memory.created_at.desc(), Memory.id.desc()).limit(limit))
    return list(result.scalars())


async def find_duplicate_memory(
    session: AsyncSession,
    session_id: str,
    memory_type: str,
    content: str,
) -> Memory | None:
    """检查同 session/type/content 的完全重复记忆。"""
    result = await session.execute(
        select(Memory).where(
            Memory.session_id == session_id,
            Memory.memory_type == memory_type,
            Memory.content == content,
        )
    )
    return result.scalar_one_or_none()


async def find_similar_memory(
    session: AsyncSession,
    session_id: str,
    memory_type: str,
    content: str,
) -> Memory | None:
    """查找同 session 内的近义记忆，避免措辞变化导致重复写库。"""
    result = await session.execute(
        select(Memory)
        .where(
            Memory.session_id == session_id,
            Memory.memory_type == memory_type,
        )
        .order_by(Memory.priority.desc(), Memory.updated_at.desc(), Memory.id.desc())
        .limit(50)
    )
    candidate = type("CandidateMemory", (), {"memory_type": memory_type, "content": content})()
    for memory in result.scalars():
        if are_memories_similar(candidate, memory):
            return memory
    return None


async def insert_memory(
    session: AsyncSession,
    session_id: str,
    user_id: str,
    memory_type: str,
    content: str,
    priority: int,
    source_refs: dict[str, Any] | None,
) -> Memory:
    """插入一条新的结构化记忆。"""
    memory = Memory(
        session_id=session_id,
        user_id=user_id,
        memory_type=memory_type,
        content=content,
        priority=priority,
        source_refs=source_refs,
        embedding_status="pending",
    )
    session.add(memory)
    await session.flush()
    await session.refresh(memory)
    return memory


async def update_memory_embedding_status(
    session: AsyncSession,
    memory: Memory,
    status: str,
) -> Memory:
    """更新 L1 记忆的向量状态。"""
    memory.embedding_status = status
    await session.commit()
    await session.refresh(memory)
    return memory


async def count_memories_since(
    session: AsyncSession,
    user_id: str,
    since: datetime | None,
    *,
    session_id: str | None = None,
) -> int:
    """统计某个时间点之后新增的 L1 记忆数。"""
    stmt = select(Memory).where(Memory.user_id == user_id)
    if session_id:
        stmt = stmt.where(Memory.session_id == session_id)
    if since is not None:
        stmt = stmt.where(Memory.updated_at > since)
    result = await session.execute(stmt)
    return len(list(result.scalars()))


async def list_scenarios_by_user(
    session: AsyncSession,
    user_id: str,
    limit: int = 20,
) -> list[Scenario]:
    """列出某个 user 当前的场景块。"""
    result = await session.execute(
        select(Scenario)
        .where(Scenario.user_id == user_id, Scenario.status == "active")
        .order_by(Scenario.updated_at.desc(), Scenario.id.desc())
        .limit(limit)
    )
    return list(result.scalars())


async def get_scenario_by_id(session: AsyncSession, scenario_id: int) -> Scenario | None:
    """按主键读取单条 L2 场景。"""
    result = await session.execute(select(Scenario).where(Scenario.id == scenario_id))
    return result.scalar_one_or_none()


async def get_scenarios_by_ids(session: AsyncSession, scenario_ids: list[int]) -> list[Scenario]:
    """按给定主键列表批量读取 L2 场景，并保持传入顺序。"""
    if not scenario_ids:
        return []
    result = await session.execute(select(Scenario).where(Scenario.id.in_(scenario_ids)))
    rows = {row.id: row for row in result.scalars()}
    return [rows[scenario_id] for scenario_id in scenario_ids if scenario_id in rows]


async def find_duplicate_scenario(
    session: AsyncSession,
    user_id: str,
    title: str,
) -> Scenario | None:
    """按 user_id + title 查找重复场景。"""
    result = await session.execute(
        select(Scenario).where(
            Scenario.user_id == user_id,
            Scenario.title == title,
        )
    )
    return result.scalar_one_or_none()


async def insert_scenario(
    session: AsyncSession,
    user_id: str,
    session_id: str | None,
    title: str,
    summary: str,
    source_memory_ids: list[int],
) -> Scenario:
    """插入新的场景块。"""
    scenario = Scenario(
        user_id=user_id,
        session_id=session_id,
        title=title,
        summary=summary,
        source_memory_ids=source_memory_ids,
        status="active",
        embedding_status="pending",
    )
    session.add(scenario)
    await session.flush()
    await session.refresh(scenario)
    return scenario


async def update_scenario(
    session: AsyncSession,
    scenario: Scenario,
    *,
    summary: str,
    source_memory_ids: list[int],
    session_id: str | None,
) -> Scenario:
    """更新已存在场景块的摘要与来源。"""
    scenario.summary = summary
    scenario.source_memory_ids = source_memory_ids
    scenario.session_id = session_id
    scenario.embedding_status = "pending"
    await session.flush()
    await session.refresh(scenario)
    return scenario


async def update_scenario_embedding_status(
    session: AsyncSession,
    scenario: Scenario,
    status: str,
) -> Scenario:
    """更新 L2 场景的向量状态。"""
    scenario.embedding_status = status
    await session.commit()
    await session.refresh(scenario)
    return scenario


async def count_scenarios_since(
    session: AsyncSession,
    user_id: str,
    since: datetime | None,
) -> int:
    """统计某个时间点之后新增或更新的场景数。"""
    stmt = select(Scenario).where(Scenario.user_id == user_id, Scenario.status == "active")
    if since is not None:
        stmt = stmt.where(Scenario.updated_at > since)
    result = await session.execute(stmt)
    return len(list(result.scalars()))


async def get_active_persona(
    session: AsyncSession,
    user_id: str,
) -> Persona | None:
    """读取某个 user 当前生效的 persona。"""
    result = await session.execute(
        select(Persona)
        .where(Persona.user_id == user_id, Persona.status == "active")
        .order_by(Persona.version.desc(), Persona.id.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def get_persona_by_id(session: AsyncSession, persona_id: int) -> Persona | None:
    """按主键读取单条 persona。"""
    result = await session.execute(select(Persona).where(Persona.id == persona_id))
    return result.scalar_one_or_none()


async def get_personas_by_ids(session: AsyncSession, persona_ids: list[int]) -> list[Persona]:
    """按给定主键列表批量读取 persona，并保持传入顺序。"""
    if not persona_ids:
        return []
    result = await session.execute(select(Persona).where(Persona.id.in_(persona_ids)))
    rows = {row.id: row for row in result.scalars()}
    return [rows[persona_id] for persona_id in persona_ids if persona_id in rows]


async def deactivate_active_personas(session: AsyncSession, user_id: str) -> None:
    """把 user 当前所有 active persona 标为 inactive。"""
    result = await session.execute(select(Persona).where(Persona.user_id == user_id, Persona.status == "active"))
    for persona in result.scalars():
        persona.status = "inactive"
    await session.flush()


async def insert_persona(
    session: AsyncSession,
    user_id: str,
    version: int,
    content: str,
    source_scenario_ids: list[int],
) -> Persona:
    """创建一个新的 persona 版本，并设为当前生效。"""
    persona = Persona(
        user_id=user_id,
        version=version,
        content=content,
        source_scenario_ids=source_scenario_ids,
        status="active",
        embedding_status="pending",
    )
    session.add(persona)
    await session.flush()
    await session.refresh(persona)
    return persona


async def update_persona_embedding_status(
    session: AsyncSession,
    persona: Persona,
    status: str,
) -> Persona:
    """更新 persona 的向量状态。"""
    persona.embedding_status = status
    await session.commit()
    await session.refresh(persona)
    return persona


async def update_conversation_embedding_status(
    session: AsyncSession,
    conversation: Conversation,
    status: str,
) -> Conversation:
    """更新原始对话的向量状态。"""
    conversation.embedding_status = status
    await session.commit()
    await session.refresh(conversation)
    return conversation


async def get_or_create_pipeline_state(
    session: AsyncSession,
    user_id: str,
    session_id: str,
) -> MemoPipelineState:
    """获取或创建某个 user/session 的流水线状态。"""
    result = await session.execute(
        select(MemoPipelineState).where(
            MemoPipelineState.user_id == user_id,
            MemoPipelineState.session_id == session_id,
        )
    )
    state = result.scalar_one_or_none()
    if state:
        return state

    state = MemoPipelineState(
        user_id=user_id,
        session_id=session_id,
        conversation_count=0,
        pending_conversation_count=0,
    )
    session.add(state)
    await session.flush()
    await session.refresh(state)
    return state


async def bump_pipeline_after_capture(
    session: AsyncSession,
    user_id: str,
    session_id: str,
) -> MemoPipelineState:
    """在 capture 后累计会话轮次与待提取轮次。"""
    state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id)
    state.conversation_count += 1
    state.pending_conversation_count += 1
    await session.commit()
    await session.refresh(state)
    return state


async def update_pipeline_state(
    session: AsyncSession,
    state: MemoPipelineState,
    *,
    pending_conversation_count: int | None = None,
    last_extract_at: datetime | None | object = ...,
    last_l2_at: datetime | None | object = ...,
    last_persona_at: datetime | None | object = ...,
) -> MemoPipelineState:
    """更新流水线状态中的计数器与时间戳。"""
    if pending_conversation_count is not None:
        state.pending_conversation_count = pending_conversation_count
    if last_extract_at is not ...:
        state.last_extract_at = last_extract_at
    if last_l2_at is not ...:
        state.last_l2_at = last_l2_at
    if last_persona_at is not ...:
        state.last_persona_at = last_persona_at
    await session.commit()
    await session.refresh(state)
    return state


async def update_memory_event_summary(
    session: AsyncSession,
    event: MemoryEvent,
    *,
    summary_status: str,
    summary_text: str | None = None,
    summary_model: str | None = None,
) -> MemoryEvent:
    """写回事件的长文本摘要结果。"""
    event.summary_status = summary_status
    event.summary_text = summary_text
    event.summary_model = summary_model
    await session.commit()
    await session.refresh(event)
    return event


async def get_pipeline_state(
    session: AsyncSession,
    user_id: str,
    session_id: str,
) -> MemoPipelineState | None:
    """读取已存在的流水线状态。"""
    result = await session.execute(
        select(MemoPipelineState).where(
            MemoPipelineState.user_id == user_id,
            MemoPipelineState.session_id == session_id,
        )
    )
    return result.scalar_one_or_none()


async def create_memo_task(
    session: AsyncSession,
    task_type: str,
    payload: dict[str, Any] | None,
    status: str = "queued",
) -> MemoTask:
    """创建后台任务记录。"""
    task = MemoTask(task_type=task_type, status=status, payload=payload)
    session.add(task)
    await session.commit()
    await session.refresh(task)
    return task


async def get_memo_task(session: AsyncSession, task_id: int) -> MemoTask | None:
    """按主键读取后台任务记录。"""
    result = await session.execute(select(MemoTask).where(MemoTask.id == task_id))
    return result.scalar_one_or_none()


async def update_memo_task(
    session: AsyncSession,
    task: MemoTask,
    *,
    status: str,
    payload: dict[str, Any] | None = None,
    error_message: str | None = None,
) -> MemoTask:
    """更新后台任务状态、payload 或错误信息。"""
    task.status = status
    if payload is not None:
        task.payload = payload
    task.error_message = error_message
    await session.commit()
    await session.refresh(task)
    return task
