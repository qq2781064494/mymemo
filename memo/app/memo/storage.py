"""memo 数据库读写层。

本文件只做 MySQL CRUD 和轻量查询封装：
- L0 event / attachment / chunk
- L1 memory
- L2 scenario / operation
- L3 persona
- pipeline state / memo task

不在这里写业务判断：
- 不判断什么该成为长期记忆
- 不判断场景应该 create/update/merge
- 不拼 prompt
- 不做 recall 注入裁剪
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from typing import Any

from sqlalchemy import desc, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.attachment import Attachment
from app.db.models.conversation import Conversation
from app.db.models.event import MemoryEvent
from app.db.models.event_attachment import EventAttachment
from app.db.models.event_chunk import EventChunk
from app.db.models.memory import Memory
from app.db.models.persona import Persona
from app.db.models.pipeline_state import MemoPipelineState
from app.db.models.scenario import Scenario
from app.db.models.scenario_operation import ScenarioOperation
from app.db.models.task import MemoTask
from app.memo.dedupe import are_memories_similar


EXTRACTABLE_EVENT_TYPES = {"user_message", "assistant_message", "tool_result", "external_document"}
EVENT_CHUNK_TYPES = {"raw", "summary", "ocr", "parsed_document"}


# ---------------------------------------------------------------------------
# L0 Event 真源：事件写入、幂等、内容哈希和聊天视图投影
# ---------------------------------------------------------------------------


def _build_event_content_hash(content_text: str | None, content_json: dict[str, Any] | None) -> str | None:
    """为事件真源生成稳定内容哈希。

    这里的用途不是做激进语义去重，而是：
    - 给原始事件留一份稳定指纹
    - 便于判断摘要/向量副本是否可能失效
    - 让附件/长文本等大对象后续更容易做一致性检查
    """
    payload = {"content_text": content_text or "", "content_json": content_json or {}}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    if not raw.strip():
        return None
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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
    user_id: str,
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
            MemoryEvent.user_id == user_id,
            MemoryEvent.session_id == session_id,
            MemoryEvent.turn_id == turn_id,
            MemoryEvent.event_type == event_type,
            MemoryEvent.dedupe_key == dedupe_key,
        )
    )
    return result.scalar_one_or_none()


async def find_memory_event_by_request_id(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    event_type: str,
    request_id: str | None,
) -> MemoryEvent | None:
    """按外部请求 id 查找重复事件。"""
    if not request_id:
        return None
    result = await session.execute(
        select(MemoryEvent).where(
            MemoryEvent.user_id == user_id,
            MemoryEvent.session_id == session_id,
            MemoryEvent.event_type == event_type,
            MemoryEvent.request_id == request_id,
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
        # event_id 是最强幂等键：同一次事件重放时直接返回旧记录，避免重复插入真源。
        return existing

    requested = await find_memory_event_by_request_id(
        session,
        user_id=user_id,
        session_id=session_id,
        event_type=event_type,
        request_id=request_id,
    )
    if requested is not None:
        # request_id 表示外部宿主的同一次请求；重试时应返回同一条事件。
        return requested

    deduped = await find_memory_event_by_dedupe_key(
        session,
        user_id=user_id,
        session_id=session_id,
        turn_id=turn_id,
        event_type=event_type,
        dedupe_key=dedupe_key,
    )
    if deduped is not None:
        # 某些宿主没有稳定 event_id，只能依赖 turn 内 dedupe_key 防止重复 capture。
        return deduped

    # 真正新建事件时，同时写入 content_hash。
    # 后续摘要、分块和向量副本都可以用这份指纹判断是否需要重建。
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
        content_hash=_build_event_content_hash(content_text, content_json),
        summary_status=summary_status,
        summary_model=summary_model,
        error_message=error_message,
        dedupe_key=dedupe_key,
    )
    session.add(event)
    try:
        await session.flush()
    except IntegrityError:
        # 并发重复提交可能同时通过上面的应用层查询；唯一索引兜底后，
        # 回滚当前事务并按同一优先级回查已有事件，让调用方得到幂等结果。
        await session.rollback()
        existing = await get_memory_event_by_event_id(session, event_id)
        if existing is not None:
            return existing
        requested = await find_memory_event_by_request_id(
            session,
            user_id=user_id,
            session_id=session_id,
            event_type=event_type,
            request_id=request_id,
        )
        if requested is not None:
            return requested
        deduped = await find_memory_event_by_dedupe_key(
            session,
            user_id=user_id,
            session_id=session_id,
            turn_id=turn_id,
            event_type=event_type,
            dedupe_key=dedupe_key,
        )
        if deduped is not None:
            return deduped
        raise
    await session.refresh(event)
    return event


async def update_memory_event_content_json(
    session: AsyncSession,
    event: MemoryEvent,
    *,
    content_json: dict[str, Any] | None,
) -> MemoryEvent:
    """更新事件的结构化元信息，并同步刷新内容哈希。"""
    event.content_json = content_json
    event.content_hash = _build_event_content_hash(event.content_text, content_json)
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
    content_json: dict[str, Any] | None = None,
) -> Conversation:
    """把消息事件同步投影到 conversations 聊天视图。"""
    existing = await get_conversation_by_event_id(session, event.event_id)
    if existing is not None:
        # conversations 是 event 的聊天视图投影，不是独立真源；
        # 已经投影过的消息直接复用，避免出现同一 event 两条聊天记录。
        return existing

    # 这里只保留面向会话浏览和 recall 的消息视图字段，
    # 更完整的上下文仍然以 memory_events 里的 event 真源为准。
    conversation = Conversation(
        event_id=event.event_id,
        session_id=event.session_id,
        user_id=event.user_id,
        turn_id=event.turn_id,
        role=role,
        content=content,
        content_json=content_json,
        embedding_status="pending",
    )
    session.add(conversation)
    # flush/refresh 后立刻拿到自增主键和默认字段，方便后续调用继续引用这条投影记录。
    await session.flush()
    await session.refresh(conversation)
    return conversation


# ---------------------------------------------------------------------------
# L0 Attachment 真源：附件对象、事件-附件关联和消息引用回写
# ---------------------------------------------------------------------------


def _normalize_attachment_ref(
    *,
    ref: dict[str, Any],
    user_id: str,
    session_id: str,
    source_event_id: int,
) -> dict[str, Any]:
    """把页面/外部传入的附件引用整理成统一结构。"""
    file_name = str(ref.get("file_name") or ref.get("name") or "attachment")
    file_ext = str(ref.get("file_ext") or "").strip() or None
    if not file_ext and "." in file_name:
        file_ext = file_name.rsplit(".", 1)[-1].lower()
    mime_type = ref.get("mime_type") or ref.get("type")
    attachment_type = ref.get("attachment_type") or ("image" if str(mime_type or "").startswith("image/") else "document")
    return {
        "attachment_id": str(ref.get("attachment_id") or ""),
        "source": ref.get("source") or "sandbox",
        "user_id": str(ref.get("user_id") or user_id),
        "session_id": str(ref.get("session_id") or session_id),
        "file_name": file_name,
        "file_ext": file_ext,
        "mime_type": mime_type,
        "file_size": ref.get("file_size"),
        "storage_path": str(ref.get("storage_path") or ""),
        "content_hash": ref.get("content_hash"),
        "attachment_type": attachment_type,
        "source_event_id": source_event_id,
    }


async def get_attachment_by_attachment_id(session: AsyncSession, attachment_id: str) -> Attachment | None:
    """按公开 attachment_id 读取附件真源对象。"""
    result = await session.execute(select(Attachment).where(Attachment.attachment_id == attachment_id))
    return result.scalar_one_or_none()


async def find_attachment_by_content_hash(
    session: AsyncSession,
    *,
    user_id: str,
    content_hash: str | None,
) -> Attachment | None:
    """按用户范围和内容哈希识别重复附件。"""
    if not content_hash:
        return None
    result = await session.execute(
        select(Attachment).where(
            Attachment.user_id == user_id,
            Attachment.content_hash == content_hash,
        )
    )
    return result.scalar_one_or_none()


async def upsert_attachment(
    session: AsyncSession,
    *,
    ref: dict[str, Any],
    user_id: str,
    session_id: str,
    source_event_id: int,
) -> Attachment:
    """把附件真源引用升级成正式附件对象。

    第一版优先使用：
    - 明确 attachment_id 幂等
    - 同 user + content_hash 的轻量复用
    """
    normalized = _normalize_attachment_ref(
        ref=ref,
        user_id=user_id,
        session_id=session_id,
        source_event_id=source_event_id,
    )
    existing = await get_attachment_by_attachment_id(session, normalized["attachment_id"])
    if existing is not None:
        # attachment_id 是附件层最直接的幂等键，命中后无需再新建真源对象。
        return existing
    duplicate = await find_attachment_by_content_hash(
        session,
        user_id=normalized["user_id"],
        content_hash=normalized["content_hash"],
    )
    if duplicate is not None:
        # 某些接入方可能不给稳定 attachment_id，这时退回内容哈希做轻量复用。
        return duplicate

    attachment = Attachment(
        attachment_id=normalized["attachment_id"],
        user_id=normalized["user_id"],
        session_id=normalized["session_id"],
        source_event_id=normalized["source_event_id"],
        file_name=normalized["file_name"],
        file_ext=normalized["file_ext"],
        mime_type=normalized["mime_type"],
        file_size=normalized["file_size"],
        storage_path=normalized["storage_path"],
        content_hash=normalized["content_hash"],
        attachment_type=normalized["attachment_type"],
    )
    session.add(attachment)
    await session.flush()
    await session.refresh(attachment)
    return attachment


async def link_event_attachment(
    session: AsyncSession,
    *,
    event_id: int,
    attachment_id: int,
    position: int,
) -> EventAttachment:
    """建立事件和附件的显式关联。"""
    result = await session.execute(
        select(EventAttachment).where(
            EventAttachment.event_id == event_id,
            EventAttachment.attachment_id == attachment_id,
        )
    )
    existing = result.scalar_one_or_none()
    if existing is not None:
        return existing

    link = EventAttachment(event_id=event_id, attachment_id=attachment_id, position=position)
    session.add(link)
    await session.flush()
    await session.refresh(link)
    return link


def build_attachment_ref_payload(attachment: Attachment) -> dict[str, Any]:
    """把附件 ORM 对象转回消息/事件里可直接复用的引用结构。"""
    return {
        "attachment_id": attachment.attachment_id,
        "source": "attachment_table",
        "user_id": attachment.user_id,
        "session_id": attachment.session_id,
        "file_name": attachment.file_name,
        "file_ext": attachment.file_ext,
        "mime_type": attachment.mime_type,
        "file_size": attachment.file_size,
        "storage_path": attachment.storage_path,
        "content_hash": attachment.content_hash,
        "attachment_type": attachment.attachment_type,
    }


async def sync_event_attachments(
    session: AsyncSession,
    *,
    event: MemoryEvent,
    attachment_refs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """把事件里的 attachment_refs 同步成附件真源对象和关联关系。"""
    normalized_refs: list[dict[str, Any]] = []
    for position, ref in enumerate(attachment_refs):
        # 每个 ref 都先升级成正式附件对象，再补事件-附件关联，最后回写统一引用结构。
        attachment = await upsert_attachment(
            session,
            ref=ref,
            user_id=event.user_id,
            session_id=event.session_id,
            source_event_id=event.id,
        )
        await link_event_attachment(
            session,
            event_id=event.id,
            attachment_id=attachment.id,
            position=position,
        )
        normalized_refs.append(build_attachment_ref_payload(attachment))
    return normalized_refs


# ---------------------------------------------------------------------------
# L0 查询视图：最近消息、最近事件、可提取事件和事件附件回表
# ---------------------------------------------------------------------------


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
    # SQL 按倒序截取“最近 N 条”更高效，返回前再翻转回正序，方便 L1 按原始时间理解上下文。
    return list(reversed(list(result.scalars())))


async def list_attachments_by_event_ids(
    session: AsyncSession,
    event_ids: list[int],
) -> dict[int, list[Attachment]]:
    """按事件批量读取附件对象，供 recall/debug 回表展示。"""
    if not event_ids:
        return {}
    result = await session.execute(
        select(EventAttachment, Attachment)
        .join(Attachment, Attachment.id == EventAttachment.attachment_id)
        .where(EventAttachment.event_id.in_(event_ids))
        .order_by(EventAttachment.event_id.asc(), EventAttachment.position.asc(), EventAttachment.id.asc())
    )
    mapping: dict[int, list[Attachment]] = {}
    for link, attachment in result.all():
        mapping.setdefault(link.event_id, []).append(attachment)
    return mapping


# ---------------------------------------------------------------------------
# L0 派生表示：raw / summary / OCR / parsed_document chunk
# ---------------------------------------------------------------------------


async def get_event_chunks(
    session: AsyncSession,
    *,
    event_ids: list[int],
    chunk_type: str | None = None,
) -> list[EventChunk]:
    """批量读取事件派生块。"""
    if not event_ids:
        return []
    stmt = select(EventChunk).where(EventChunk.event_id.in_(event_ids))
    if chunk_type:
        stmt = stmt.where(EventChunk.chunk_type == chunk_type)
    result = await session.execute(
        stmt.order_by(EventChunk.event_id.asc(), EventChunk.chunk_type.asc(), EventChunk.chunk_index.asc())
    )
    return list(result.scalars())


async def replace_event_chunks(
    session: AsyncSession,
    *,
    event_id: int,
    chunk_type: str,
    chunks: list[dict[str, Any]],
) -> list[EventChunk]:
    """用最新派生结果整体替换某个事件的一类 chunk。"""
    if chunk_type not in EVENT_CHUNK_TYPES:
        raise ValueError(f"Unsupported event chunk type: {chunk_type}")

    existing_result = await session.execute(
        select(EventChunk).where(
            EventChunk.event_id == event_id,
            EventChunk.chunk_type == chunk_type,
        )
    )
    for row in existing_result.scalars():
        # 这里采用整类 chunk 全量替换，避免局部更新后留下旧索引碎片。
        await session.delete(row)
    await session.flush()

    created_rows: list[EventChunk] = []
    for index, chunk in enumerate(chunks):
        row = EventChunk(
            event_id=event_id,
            chunk_index=int(chunk.get("chunk_index", index)),
            chunk_type=chunk_type,
            content=str(chunk["content"]),
            content_hash=str(chunk["content_hash"]),
            source_span=chunk.get("source_span"),
        )
        session.add(row)
        created_rows.append(row)
    await session.flush()
    for row in created_rows:
        await session.refresh(row)
    return created_rows


# ---------------------------------------------------------------------------
# Conversations 兼容视图：只服务聊天展示和旧接口，不是真源层
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# L1 Memory：原子长期记忆的查询、去重、写入和向量状态
# ---------------------------------------------------------------------------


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
    # SQL 先把候选范围缩到同 session + 同 type，再由 Python 做近义判断，兼顾简单性和可控性。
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
    scene_hint: str | None = None,
    scene_reason: str | None = None,
) -> Memory:
    """插入一条新的结构化记忆。"""
    memory = Memory(
        session_id=session_id,
        user_id=user_id,
        memory_type=memory_type,
        content=content,
        scene_hint=scene_hint,
        scene_reason=scene_reason,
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


# ---------------------------------------------------------------------------
# L2 Scenario：场景块 CRUD、合并状态和 operation 审计
# ---------------------------------------------------------------------------


async def list_scenarios_by_user(
    session: AsyncSession,
    user_id: str,
    limit: int = 20,
) -> list[Scenario]:
    """列出某个 user 当前的场景块。"""
    result = await session.execute(
        select(Scenario)
        .where(Scenario.user_id == user_id, Scenario.status == "active")
        .order_by(Scenario.heat.desc(), Scenario.updated_at.desc(), Scenario.id.desc())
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
    scenario_type: str = "general",
) -> Scenario:
    """插入新的场景块。"""
    scenario = Scenario(
        user_id=user_id,
        session_id=session_id,
        title=title,
        summary=summary,
        source_memory_ids=source_memory_ids,
        scenario_type=scenario_type,
        heat=1,
        evidence_count=len(set(source_memory_ids)),
        last_touched_at=datetime.now(),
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
    title: str | None = None,
    scenario_type: str | None = None,
    heat_delta: int = 1,
) -> Scenario:
    """更新已存在场景块的摘要与来源。"""
    if title:
        scenario.title = title
    scenario.summary = summary
    current_ids = scenario.source_memory_ids if isinstance(scenario.source_memory_ids, list) else []
    merged_ids = sorted(set(current_ids + source_memory_ids))
    scenario.source_memory_ids = merged_ids
    scenario.session_id = session_id
    if scenario_type:
        scenario.scenario_type = scenario_type
    scenario.heat = max(1, (scenario.heat or 0) + heat_delta)
    scenario.evidence_count = len(merged_ids)
    scenario.last_touched_at = datetime.now()
    scenario.embedding_status = "pending"
    await session.flush()
    await session.refresh(scenario)
    return scenario


async def mark_scenarios_merged(
    session: AsyncSession,
    *,
    scenario_ids: list[int],
) -> None:
    """把被合并吸收的场景标记为 merged，保留审计痕迹但不再参与 active recall。"""
    if not scenario_ids:
        return
    result = await session.execute(select(Scenario).where(Scenario.id.in_(scenario_ids)))
    for scenario in result.scalars():
        scenario.status = "merged"
        scenario.embedding_status = "pending"
        scenario.last_touched_at = datetime.now()
    await session.flush()


async def insert_scenario_operations(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    records: list[dict[str, Any]],
) -> list[ScenarioOperation]:
    """批量写入 L2 场景操作审计记录。

    `build_l2` 里的 quality_metrics 只能解释“本次任务”发生了什么；
    这里把同一份操作记录正式落表，形成跨任务可查询的场景时间线。
    """
    operations: list[ScenarioOperation] = []
    for record in records:
        operation = ScenarioOperation(
            user_id=user_id,
            session_id=session_id,
            model_action=str(record.get("model_action") or "unknown"),
            effective_action=str(record.get("effective_action") or "unknown"),
            reason=str(record.get("reason") or "unknown"),
            target_scenario_id=record.get("target_scenario_id") if isinstance(record.get("target_scenario_id"), int) else None,
            model_scenario_id=record.get("model_scenario_id") if isinstance(record.get("model_scenario_id"), int) else None,
            source_memory_ids=record.get("source_memory_ids") if isinstance(record.get("source_memory_ids"), list) else [],
            merge_scenario_ids=record.get("merge_scenario_ids") if isinstance(record.get("merge_scenario_ids"), list) else [],
            absorbed_scenario_ids=record.get("absorbed_scenario_ids") if isinstance(record.get("absorbed_scenario_ids"), list) else [],
            operation_payload=record,
        )
        session.add(operation)
        operations.append(operation)
    await session.flush()
    for operation in operations:
        await session.refresh(operation)
    return operations


async def list_scenario_operations(
    session: AsyncSession,
    *,
    user_id: str,
    scenario_id: int | None = None,
    limit: int = 50,
) -> list[ScenarioOperation]:
    """读取某个用户最近的 L2 场景操作时间线。"""
    stmt = select(ScenarioOperation).where(ScenarioOperation.user_id == user_id)
    if scenario_id is not None:
        stmt = stmt.where(ScenarioOperation.target_scenario_id == scenario_id)
    result = await session.execute(stmt.order_by(ScenarioOperation.id.desc()).limit(limit))
    return list(result.scalars())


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


# ---------------------------------------------------------------------------
# L3 Persona：当前画像版本、版本切换和向量状态
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Pipeline State：L1/L2/L3 checkpoint、失败位置和空闲扫描
# ---------------------------------------------------------------------------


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
    last_l1_memory_id: int | None | object = ...,
    last_l2_scenario_id: int | None | object = ...,
    last_persona_id: int | None | object = ...,
    last_l1_event_id: int | None | object = ...,
    last_l1_turn_id: str | None | object = ...,
    last_l2_memory_id: int | None | object = ...,
    last_l3_scenario_id: int | None | object = ...,
    last_failed_stage: str | None | object = ...,
    last_error_message: str | None | object = ...,
) -> MemoPipelineState:
    """更新流水线状态中的计数器、时间戳和 checkpoint 游标。"""
    # 这里用 `...` 作为“保持原值”的哨兵，避免 None 无法区分“清空字段”还是“本次不更新”。
    if pending_conversation_count is not None:
        state.pending_conversation_count = pending_conversation_count
    if last_extract_at is not ...:
        state.last_extract_at = last_extract_at
    if last_l2_at is not ...:
        state.last_l2_at = last_l2_at
    if last_persona_at is not ...:
        state.last_persona_at = last_persona_at
    if last_l1_memory_id is not ...:
        state.last_l1_memory_id = last_l1_memory_id
    if last_l2_scenario_id is not ...:
        state.last_l2_scenario_id = last_l2_scenario_id
    if last_persona_id is not ...:
        state.last_persona_id = last_persona_id
    if last_l1_event_id is not ...:
        state.last_l1_event_id = last_l1_event_id
    if last_l1_turn_id is not ...:
        state.last_l1_turn_id = last_l1_turn_id
    if last_l2_memory_id is not ...:
        state.last_l2_memory_id = last_l2_memory_id
    if last_l3_scenario_id is not ...:
        state.last_l3_scenario_id = last_l3_scenario_id
    if last_failed_stage is not ...:
        state.last_failed_stage = last_failed_stage
    if last_error_message is not ...:
        state.last_error_message = last_error_message
    # pipeline state 是运维视角的共享状态，更新后直接 commit，保证 worker/CLI/host 能立即看到。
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


async def list_idle_pipeline_states(
    session: AsyncSession,
    *,
    idle_before: datetime,
    limit: int = 100,
) -> list[MemoPipelineState]:
    """列出超过空闲阈值、且仍有待提取 turn 的流水线状态。

    这只是 checkpoint 扫描，不直接入队。worker 会拿这些 state 再判断一次
    idle timeout，并在成功入队后清零 pending_conversation_count。
    """
    result = await session.execute(
        select(MemoPipelineState)
        .where(
            MemoPipelineState.pending_conversation_count > 0,
            MemoPipelineState.updated_at <= idle_before,
        )
        .order_by(MemoPipelineState.updated_at.asc(), MemoPipelineState.id.asc())
        .limit(limit)
    )
    return list(result.scalars())


# ---------------------------------------------------------------------------
# MemoTask：RQ 任务在 MySQL 里的状态镜像
# ---------------------------------------------------------------------------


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


async def list_recent_memo_tasks(
    session: AsyncSession,
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    limit: int = 30,
) -> list[MemoTask]:
    """读取最近 memo_tasks，并按 payload 里的 user/session 做轻量过滤。

    memo_tasks 没有独立 user_id/session_id 字段，任务归属保存在 payload 里。
    这里保持查询简单：先按 id 取最近一批，再在 Python 侧过滤，供 pipeline
    状态机解释 summary / embedding / reindex 是否卡住。
    """
    result = await session.execute(select(MemoTask).order_by(desc(MemoTask.id)).limit(limit * 4))
    rows = list(result.scalars())
    filtered: list[MemoTask] = []
    for row in rows:
        payload = row.payload or {}
        matches_user = user_id is None or payload.get("user_id") == user_id
        matches_session = session_id is None or payload.get("session_id") == session_id
        if matches_user and matches_session:
            filtered.append(row)
        if len(filtered) >= limit:
            # 先多取再本地过滤是为了避免给 memo_tasks 单独加冗余 user/session 字段。
            break
    return filtered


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
