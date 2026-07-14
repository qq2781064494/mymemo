"""memo 记忆工具：给外部 agent 主动下钻查询记忆与证据。

这些函数不是 tool runtime，本质是 memo 暴露的上下文查询能力：
- memory_search：查 L1 长期记忆
- conversation_search：查 L0 聊天视图/原文证据
- trace_search：查 recall trace 白盒文件

外部 LangGraph / Agent 可以把它们包装成自己的工具节点；memo 只负责
返回可解释的上下文结果，不接管 agent 的工具调度。

注意：这里属于 ops/debug 查询层，不应承载 L1/L2/L3 生成逻辑。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models.attachment import Attachment
from app.db.models.conversation import Conversation
from app.db.models.event import MemoryEvent
from app.db.models.event_attachment import EventAttachment
from app.db.models.memory import Memory
from app.db.models.persona import Persona
from app.db.models.scenario import Scenario
from app.db.models.scenario_operation import ScenarioOperation
from app.adapters.task_context import drill_down_task_context_node
from app.memo.recall import _rrf_fuse_hits
from app.memo.recall import search_keyword_hits
from app.memo.types import VectorSearchHit
from app.memo.vector_index import search_vectors


def _like_query(column, query: str):
    """构造最小 LIKE 条件；后续可替换成正式 BM25/FTS 而不改工具接口。"""

    cleaned = query.strip()
    if not cleaned:
        return None
    terms = [cleaned[:64]]
    for token in cleaned.replace("，", " ").replace(",", " ").split():
        if 1 < len(token) <= 32 and token not in terms:
            terms.append(token)
    # 这里故意把长 query 拆成多个 term，尽量兼顾整句命中和关键词命中。
    return or_(*[column.like(f"%{term}%") for term in terms])


def _memory_to_tool_item(memory: Memory) -> dict[str, Any]:
    """把 Memory ORM 转成 agent 工具可读的稳定字典。"""

    return {
        "memory_id": memory.id,
        "session_id": memory.session_id,
        "user_id": memory.user_id,
        "memory_type": memory.memory_type,
        "content": memory.content,
        "scene_hint": memory.scene_hint,
        "scene_reason": memory.scene_reason,
        "priority": memory.priority,
        "source_refs": memory.source_refs or {},
        "created_at": memory.created_at.isoformat() if memory.created_at else None,
        "updated_at": memory.updated_at.isoformat() if memory.updated_at else None,
    }


def _scenario_to_tool_item(scenario: Scenario) -> dict[str, Any]:
    """把 L2 Scenario 转成可解释结构，方便 agent 继续沿 source_memory_ids 下钻。"""

    return {
        "scenario_id": scenario.id,
        "user_id": scenario.user_id,
        "session_id": scenario.session_id,
        "title": scenario.title,
        "summary": scenario.summary,
        "source_memory_ids": scenario.source_memory_ids or [],
        "scenario_type": scenario.scenario_type,
        "heat": scenario.heat,
        "evidence_count": scenario.evidence_count,
        "last_touched_at": scenario.last_touched_at.isoformat() if scenario.last_touched_at else None,
        "status": scenario.status,
        "embedding_status": scenario.embedding_status,
        "created_at": scenario.created_at.isoformat() if scenario.created_at else None,
        "updated_at": scenario.updated_at.isoformat() if scenario.updated_at else None,
    }


def _scenario_operation_to_tool_item(operation: ScenarioOperation) -> dict[str, Any]:
    """把 L2 操作审计记录转成 agent / Demo 可读的时间线节点。

    `scenarios` 表只表示“当前场景长什么样”，`scenario_operations` 才解释
    它是怎么 create/update/merge/rollback 到现在的。这个结构对齐 Tencent
    的 scene block 演化审计：能看模型建议、系统纠偏、合并来源和证据 id。
    """
    payload = operation.operation_payload or {}
    model_action = operation.model_action
    effective_action = operation.effective_action
    title = payload.get("title")
    source_memory_ids = operation.source_memory_ids or []
    merge_scenario_ids = operation.merge_scenario_ids or []
    absorbed_scenario_ids = operation.absorbed_scenario_ids or []
    override = bool(payload.get("system_overrode_model_action"))
    transition_summary = _scenario_operation_transition_summary(
        model_action=model_action,
        effective_action=effective_action,
        reason=operation.reason,
        title=title,
        override=override,
    )
    evidence_summary = _scenario_operation_evidence_summary(
        source_memory_ids=source_memory_ids,
        merge_scenario_ids=merge_scenario_ids,
        absorbed_scenario_ids=absorbed_scenario_ids,
        operation_payload=payload,
    )
    return {
        "operation_id": operation.id,
        "user_id": operation.user_id,
        "session_id": operation.session_id,
        "model_action": model_action,
        "effective_action": effective_action,
        "reason": operation.reason,
        "target_scenario_id": operation.target_scenario_id,
        "model_scenario_id": operation.model_scenario_id,
        "title": title,
        "scenario_type": payload.get("scenario_type"),
        "source_memory_ids": source_memory_ids,
        "merge_scenario_ids": merge_scenario_ids,
        "absorbed_scenario_ids": absorbed_scenario_ids,
        "transition_summary": transition_summary,
        "evidence_summary": evidence_summary,
        "drift_hint": _scenario_operation_drift_hint(effective_action, operation.reason, override),
        "operation_payload": payload,
        "created_at": operation.created_at.isoformat() if operation.created_at else None,
    }


def _scenario_operation_transition_summary(
    *,
    model_action: str,
    effective_action: str,
    reason: str,
    title: object,
    override: bool,
) -> str:
    """生成一行人能读懂的 L2 场景演化说明。"""
    title_text = f"《{title}》" if title else "当前场景"
    if effective_action == "create":
        return f"创建新场景 {title_text}，原因：{reason}。"
    if effective_action == "update":
        prefix = f"模型建议 {model_action}，系统改为 update；" if override else "更新已有场景；"
        return f"{prefix}{title_text} 继续吸收同主题证据，原因：{reason}。"
    if effective_action == "merge":
        prefix = f"模型建议 {model_action}，系统执行 merge；" if override else "合并场景；"
        return f"{prefix}{title_text} 与相似场景收敛，原因：{reason}。"
    if effective_action == "rollback":
        return f"从 snapshot 回滚 {title_text}，原因：{reason}。"
    if effective_action in {"rejected", "skipped"}:
        return f"未写入场景 {title_text}，动作={effective_action}，原因：{reason}。"
    return f"场景动作 {model_action}->{effective_action}，原因：{reason}。"


def _scenario_operation_evidence_summary(
    *,
    source_memory_ids: object,
    merge_scenario_ids: object,
    absorbed_scenario_ids: object,
    operation_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """整理本次 L2 操作涉及的证据和被吸收场景，便于下钻。"""

    def _as_int_list(value: object) -> list[int]:
        return [item for item in value if isinstance(item, int)] if isinstance(value, list) else []

    payload = operation_payload or {}
    source_ids = _as_int_list(source_memory_ids)
    merge_ids = _as_int_list(merge_scenario_ids)
    absorbed_ids = _as_int_list(absorbed_scenario_ids)
    absorbed_details = _scenario_operation_absorbed_details(payload)
    explicit_absorbed_source_ids = _as_int_list(payload.get("absorbed_source_memory_ids"))
    absorbed_source_ids = explicit_absorbed_source_ids or sorted(
        {
            memory_id
            for detail in absorbed_details
            for memory_id in detail.get("source_memory_ids", [])
            if isinstance(memory_id, int)
        }
    )
    absorbed_snapshot_paths = payload.get("absorbed_snapshot_paths")
    if not isinstance(absorbed_snapshot_paths, list):
        absorbed_snapshot_paths = []
    return {
        "source_memory_count": len(source_ids),
        "source_memory_ids": source_ids,
        "merge_scenario_ids": merge_ids,
        "absorbed_scenario_ids": absorbed_ids,
        # merge 时只给 absorbed_scenario_ids 还不够：agent 需要知道被吸收
        # 场景旧 summary / source ids / snapshot，才能判断是否误合并。
        "absorbed_source_memory_ids": absorbed_source_ids,
        "absorbed_scenarios": absorbed_details,
        "absorbed_snapshot_paths": absorbed_snapshot_paths,
        "next_drilldown": {
            "memory_ids": sorted(set(source_ids + absorbed_source_ids)),
            "scenario_ids": sorted(set(merge_ids + absorbed_ids)),
        },
    }


def _scenario_operation_absorbed_details(operation_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """从 operation_payload 提取被 merge 吸收的旧场景摘要。

    这里不再回表，而是复用写入 `scenario_operations.operation_payload` 的
    审计快照。这样外部 agent 调用 drill-down 工具时，也能像 Demo 一样
    看到 merge 来源，而不是只看到几个场景 id。
    """

    absorbed = operation_payload.get("absorbed_scenarios")
    if not isinstance(absorbed, list):
        return []
    details: list[dict[str, Any]] = []
    for item in absorbed:
        if not isinstance(item, dict):
            continue
        source_ids = item.get("source_memory_ids")
        normalized_source_ids = [memory_id for memory_id in source_ids if isinstance(memory_id, int)] if isinstance(source_ids, list) else []
        summary = str(item.get("summary") or "")
        details.append(
            {
                "scenario_id": item.get("scenario_id"),
                "title": item.get("title"),
                "summary_preview": summary[:160],
                "source_memory_ids": normalized_source_ids,
                "source_memory_count": len(normalized_source_ids),
                "evidence_count": item.get("evidence_count"),
            }
        )
    return details


def _scenario_operation_drift_hint(effective_action: str, reason: str, override: bool) -> str:
    """给时间线补一条风险提示，帮助判断场景是否在膨胀或抖动。"""
    if effective_action == "create":
        return "如果同主题 create 频繁出现，检查 scene_hint 和相似场景拦截。"
    if effective_action == "merge":
        return "merge 表示场景正在收敛；建议查看 absorbed_scenario_ids 确认没有误合并。"
    if effective_action == "update" and override:
        return "系统把模型动作纠偏为 update，通常说明同主题场景已存在。"
    if effective_action in {"rejected", "skipped"}:
        return "候选未进入 L2，可检查 source_memory_ids 是否太少或场景证据不足。"
    if reason in {"vector_similarity_duplicate", "normalized_title_duplicate", "exact_title_duplicate"}:
        return "重复场景拦截生效，场景碎片化风险较低。"
    return "场景操作正常；需要时继续沿 source_memory_ids 下钻。"


def _persona_to_tool_item(persona: Persona) -> dict[str, Any]:
    """把 L3 Persona 转成可解释结构，保留它依赖的 scenario id。"""

    return {
        "persona_id": persona.id,
        "user_id": persona.user_id,
        "version": persona.version,
        "content": persona.content,
        "source_scenario_ids": persona.source_scenario_ids or [],
        "status": persona.status,
        "embedding_status": persona.embedding_status,
        "created_at": persona.created_at.isoformat() if persona.created_at else None,
        "updated_at": persona.updated_at.isoformat() if persona.updated_at else None,
    }


def _event_to_tool_item(event: MemoryEvent) -> dict[str, Any]:
    """把 L0 Event 真源转成可解释结构；这是下钻链路最重要的回表结果。"""

    return {
        "event_sql_id": event.id,
        "event_id": event.event_id,
        "request_id": event.request_id,
        "user_id": event.user_id,
        "session_id": event.session_id,
        "turn_id": event.turn_id,
        "run_id": event.run_id,
        "parent_event_id": event.parent_event_id,
        "event_type": event.event_type,
        "source": event.source,
        "actor": event.actor,
        "status": event.status,
        "content_text": event.content_text,
        "content_json": event.content_json or {},
        "content_hash": event.content_hash,
        "summary_text": event.summary_text,
        "summary_status": event.summary_status,
        "summary_model": event.summary_model,
        "error_message": event.error_message,
        "dedupe_key": event.dedupe_key,
        "created_at": event.created_at.isoformat() if event.created_at else None,
        "updated_at": event.updated_at.isoformat() if event.updated_at else None,
    }


def _attachment_to_tool_item(attachment: Attachment) -> dict[str, Any]:
    """把附件真源元信息转成可解释结构；文件本体仍以 storage_path 为真源入口。"""

    return {
        "attachment_sql_id": attachment.id,
        "attachment_id": attachment.attachment_id,
        "user_id": attachment.user_id,
        "session_id": attachment.session_id,
        "source_event_id": attachment.source_event_id,
        "file_name": attachment.file_name,
        "file_ext": attachment.file_ext,
        "mime_type": attachment.mime_type,
        "file_size": attachment.file_size,
        "storage_path": attachment.storage_path,
        "content_hash": attachment.content_hash,
        "attachment_type": attachment.attachment_type,
        "parse_status": attachment.parse_status,
        "ocr_status": attachment.ocr_status,
        "created_at": attachment.created_at.isoformat() if attachment.created_at else None,
        "updated_at": attachment.updated_at.isoformat() if attachment.updated_at else None,
    }


def _conversation_to_tool_item(conversation: Conversation) -> dict[str, Any]:
    """把 Conversation 聊天视图转成 agent 工具可读的稳定字典。"""

    attachment_refs = []
    if isinstance(conversation.content_json, dict):
        attachment_refs = conversation.content_json.get("attachment_refs") or []
    return {
        "conversation_id": conversation.id,
        "event_id": conversation.event_id,
        "session_id": conversation.session_id,
        "user_id": conversation.user_id,
        "turn_id": conversation.turn_id,
        "role": conversation.role,
        "content": conversation.content,
        "attachment_refs": attachment_refs,
        "created_at": conversation.created_at.isoformat() if conversation.created_at else None,
    }


def _scalars(result) -> list[Any]:
    """兼容 SQLAlchemy Result 和测试 fake result，统一取出 scalars 列表。"""

    return list(result.scalars())


def _first_scalar(result) -> Any | None:
    """从查询结果里取第一条；没命中时返回 None。"""

    rows = _scalars(result)
    return rows[0] if rows else None


def _normalize_int_ids(value: Any) -> list[int]:
    """把 source_refs 里的 id 列表整理成 int，过滤掉无法回表的脏值。"""

    if not isinstance(value, list):
        return []
    ids: list[int] = []
    for item in value:
        try:
            ids.append(int(item))
        except (TypeError, ValueError):
            # 无法转成 int 的值直接丢弃，避免后续 SQL in_ 查询报错。
            continue
    return list(dict.fromkeys(ids))


def _normalize_attachment_ids(value: Any) -> tuple[list[int], list[str]]:
    """附件 id 可能是 SQL id，也可能是业务 attachment_id，这里拆开查询。"""

    if not isinstance(value, list):
        return [], []
    sql_ids: list[int] = []
    public_ids: list[str] = []
    for item in value:
        if isinstance(item, int):
            sql_ids.append(item)
        elif isinstance(item, str) and item.isdigit():
            sql_ids.append(int(item))
        elif isinstance(item, str) and item.strip():
            public_ids.append(item.strip())
    return list(dict.fromkeys(sql_ids)), list(dict.fromkeys(public_ids))


def _count_by_key(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    """按某个字段计数，用于给时间线生成轻量摘要。"""
    counts: dict[str, int] = {}
    for item in items:
        value = str(item.get(key) or "unknown")
        counts[value] = counts.get(value, 0) + 1
    return counts


def _conversation_limit_by_type(limit: int) -> dict[str, int]:
    """为 L0 对话工具构造 conversation_summary/chunk 的召回预算。"""

    safe_limit = max(1, int(limit))
    return {
        "conversation_summary": max(2, safe_limit),
        "conversation_chunk": max(4, safe_limit * 2),
    }


def _memory_limit_by_type(limit: int) -> dict[str, int]:
    """为 L1 memory 工具构造只查询 memory lane 的召回预算。"""

    safe_limit = max(1, int(limit))
    return {"memory": max(3, safe_limit * 2)}


def _ordered_unique_sql_ids_from_hits(hits: list[VectorSearchHit], *, doc_type: str, limit: int) -> list[int]:
    """按命中顺序抽取某个 doc_type 的唯一 sql_id。"""

    ordered: list[int] = []
    seen: set[int] = set()
    for hit in hits:
        if hit.doc_type != doc_type or hit.sql_id in seen:
            continue
        seen.add(hit.sql_id)
        ordered.append(hit.sql_id)
        if len(ordered) >= limit:
            break
    return ordered


def _ordered_unique_event_ids_from_hits(hits: list[VectorSearchHit], *, limit: int) -> list[str]:
    """按融合后的命中顺序抽取唯一 event_id，用于回表到 conversations。"""

    ordered: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        if hit.doc_type not in {"conversation_summary", "conversation_chunk"}:
            continue
        if not hit.event_id or hit.event_id in seen:
            continue
        seen.add(hit.event_id)
        ordered.append(hit.event_id)
        if len(ordered) >= limit:
            break
    return ordered


async def _load_memories_by_sql_order(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    memory_ids: list[int],
) -> list[Memory]:
    """按 memory id 顺序回表，保留融合后的相关性顺序。"""

    if not memory_ids:
        return []
    conditions = [Memory.user_id == user_id, Memory.id.in_(memory_ids)]
    if session_id:
        conditions.append(or_(Memory.session_id == session_id, Memory.session_id.is_(None)))
    result = await session.execute(select(Memory).where(*conditions))
    rows = list(result.scalars())
    by_id = {row.id: row for row in rows}
    return [by_id[memory_id] for memory_id in memory_ids if memory_id in by_id]


async def _load_conversations_by_event_order(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    event_ids: list[str],
) -> list[Conversation]:
    """按 event_id 顺序回表 Conversation，保留工具侧期望的时间/相关性顺序。"""

    if not event_ids:
        return []
    conditions = [Conversation.user_id == user_id, Conversation.event_id.in_(event_ids)]
    if session_id:
        conditions.append(Conversation.session_id == session_id)
    result = await session.execute(select(Conversation).where(*conditions))
    rows = list(result.scalars())
    by_event_id = {row.event_id: row for row in rows if row.event_id}
    return [by_event_id[event_id] for event_id in event_ids if event_id in by_event_id]


async def _memory_keyword_fallback(
    session: AsyncSession,
    *,
    user_id: str,
    query: str,
    session_id: str | None,
    limit: int,
) -> list[Memory]:
    """兼容无向量命中等场景的 SQL memory 关键词回退。"""

    where_clause = _like_query(Memory.content, query)
    scene_clause = _like_query(Memory.scene_hint, query)
    conditions = [Memory.user_id == user_id]
    if session_id:
        conditions.append(or_(Memory.session_id == session_id, Memory.session_id.is_(None)))
    if where_clause is not None and scene_clause is not None:
        conditions.append(or_(where_clause, scene_clause))
    elif where_clause is not None:
        conditions.append(where_clause)
    elif scene_clause is not None:
        conditions.append(scene_clause)

    result = await session.execute(
        select(Memory)
        .where(*conditions)
        .order_by(Memory.priority.desc(), Memory.updated_at.desc(), Memory.id.desc())
        .limit(limit)
    )
    return list(result.scalars())


async def _conversation_keyword_fallback(
    session: AsyncSession,
    *,
    user_id: str,
    query: str,
    session_id: str | None,
    limit: int,
) -> list[Conversation]:
    """兼容无 session / 无向量命中等场景的 SQL 关键词回退。"""

    where_clause = _like_query(Conversation.content, query)
    conditions = [Conversation.user_id == user_id]
    if session_id:
        conditions.append(Conversation.session_id == session_id)
    if where_clause is not None:
        conditions.append(where_clause)

    result = await session.execute(
        select(Conversation)
        .where(*conditions)
        .order_by(Conversation.id.desc())
        .limit(limit)
    )
    rows = list(result.scalars())
    rows.reverse()
    return rows


async def memory_search(
    session: AsyncSession,
    *,
    user_id: str,
    query: str,
    session_id: str | None = None,
    limit: int = 5,
) -> dict[str, Any]:
    """搜索 L1 结构化长期记忆。

    这是给 agent 下钻用的轻量工具：当自动注入的 L1 不够时，
    agent 可以按关键词再查一次完整 memory，并拿到 source_refs 回源。
    """

    safe_limit = max(1, int(limit))
    limit_by_type = _memory_limit_by_type(safe_limit)
    vector_hits = await search_vectors(
        query,
        user_id=user_id,
        session_id=session_id,
        limit_by_type=limit_by_type,
        top_k=max(10, safe_limit * 4),
    )
    keyword_hits = await search_keyword_hits(
        session,
        query=query,
        user_id=user_id,
        session_id=session_id or "",
        limit_by_type=limit_by_type,
    )
    fused_hits = _rrf_fuse_hits(vector_hits, keyword_hits) if keyword_hits else vector_hits
    memory_ids = _ordered_unique_sql_ids_from_hits(fused_hits, doc_type="memory", limit=safe_limit)
    rows = await _load_memories_by_sql_order(
        session,
        user_id=user_id,
        session_id=session_id,
        memory_ids=memory_ids,
    )
    if not rows:
        rows = await _memory_keyword_fallback(
            session,
            user_id=user_id,
            query=query,
            session_id=session_id,
            limit=safe_limit,
        )

    items = [_memory_to_tool_item(memory) for memory in rows[:safe_limit]]
    return {
        "tool": "memo_memory_search",
        "query": query,
        "user_id": user_id,
        "session_id": session_id,
        "count": len(items),
        "items": items,
    }


async def drill_down_memory(
    session: AsyncSession,
    *,
    user_id: str,
    memory_id: int,
) -> dict[str, Any]:
    """按 L1 memory id 精确下钻到原始 event 和附件真源。

    这个接口服务于“模型说根据某条 memory 回答”之后的白盒解释：
    先回表拿 memory，再沿 source_refs.event_ids / attachment_ids 找证据。
    """

    result = await session.execute(select(Memory).where(Memory.id == memory_id, Memory.user_id == user_id).limit(1))
    memory = _first_scalar(result)
    if not memory:
        return {"tool": "memo_drill_down_memory", "found": False, "memory_id": memory_id, "user_id": user_id}

    source_refs = memory.source_refs if isinstance(memory.source_refs, dict) else {}
    event_ids = _normalize_int_ids(source_refs.get("event_ids"))
    attachment_sql_ids, attachment_public_ids = _normalize_attachment_ids(source_refs.get("attachment_ids"))

    source_events: list[dict[str, Any]] = []
    if event_ids:
        # memory 自己只是 L1 抽象结果；真正的原话和上下文还要沿 source_refs 回到 L0 event。
        event_result = await session.execute(
            select(MemoryEvent).where(MemoryEvent.user_id == user_id, MemoryEvent.id.in_(event_ids))
        )
        source_events = [_event_to_tool_item(event) for event in _scalars(event_result)]

    source_attachments: list[dict[str, Any]] = []
    if attachment_sql_ids or attachment_public_ids:
        # 附件既可能以 SQL id 存，也可能只保留公开 attachment_id；
        # 这里两种都兼容，避免证据链因为导入路径不同而断掉。
        attachment_conditions = []
        if attachment_sql_ids:
            attachment_conditions.append(Attachment.id.in_(attachment_sql_ids))
        if attachment_public_ids:
            attachment_conditions.append(Attachment.attachment_id.in_(attachment_public_ids))
        attachment_result = await session.execute(
            select(Attachment).where(Attachment.user_id == user_id, or_(*attachment_conditions))
        )
        source_attachments = [_attachment_to_tool_item(attachment) for attachment in _scalars(attachment_result)]

    return {
        "tool": "memo_drill_down_memory",
        "found": True,
        "memory": _memory_to_tool_item(memory),
        "source_events": source_events,
        "source_attachments": source_attachments,
        "next_drilldown": {
            "event_ids": [item["event_sql_id"] for item in source_events],
            "attachment_ids": [item["attachment_id"] for item in source_attachments],
        },
    }


async def drill_down_scenario(
    session: AsyncSession,
    *,
    user_id: str,
    scenario_id: int,
) -> dict[str, Any]:
    """按 L2 scenario id 下钻到支撑它的 L1 memories。"""

    result = await session.execute(select(Scenario).where(Scenario.id == scenario_id, Scenario.user_id == user_id).limit(1))
    scenario = _first_scalar(result)
    if not scenario:
        return {"tool": "memo_drill_down_scenario", "found": False, "scenario_id": scenario_id, "user_id": user_id}

    memory_ids = _normalize_int_ids(scenario.source_memory_ids)
    source_memories: list[dict[str, Any]] = []
    if memory_ids:
        # scenario 本身是 L2 聚合结果；真正的事实支撑仍然要回到 L1 memories。
        memory_result = await session.execute(
            select(Memory).where(Memory.user_id == user_id, Memory.id.in_(memory_ids))
        )
        source_memories = [_memory_to_tool_item(memory) for memory in _scalars(memory_result)]

    return {
        "tool": "memo_drill_down_scenario",
        "found": True,
        "scenario": _scenario_to_tool_item(scenario),
        "source_memories": source_memories,
        "next_drilldown": {"memory_ids": [item["memory_id"] for item in source_memories]},
    }


async def scenario_timeline(
    session: AsyncSession,
    *,
    user_id: str,
    scenario_id: int | None = None,
    session_id: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """查询 L2 场景操作时间线。

    这是 `drill_down_scenario` 的治理版补充：前者看当前场景和证据，
    这里看场景历史如何演化，尤其适合排查“为什么没有新建而是更新/合并”。
    """
    conditions = [ScenarioOperation.user_id == user_id]
    if scenario_id is not None:
        conditions.append(ScenarioOperation.target_scenario_id == scenario_id)
    if session_id is not None:
        conditions.append(ScenarioOperation.session_id == session_id)

    result = await session.execute(
        select(ScenarioOperation)
        .where(*conditions)
        .order_by(ScenarioOperation.id.desc())
        .limit(limit)
    )
    operations = [_scenario_operation_to_tool_item(operation) for operation in _scalars(result)]
    # SQL 查询按倒序更容易拿到最近数据，但返回给调用方前改回正序，
    # 这样时间线展示和人工阅读都会更自然。
    operations.reverse()
    return {
        "tool": "memo_scenario_timeline",
        "user_id": user_id,
        "session_id": session_id,
        "scenario_id": scenario_id,
        "count": len(operations),
        "items": operations,
        "summary": {
            # 这里把 effective_action 聚合出来，是为了快速判断当前用户更常见的是
            # create、update 还是 merge，而不是让调用方自己再遍历一遍列表。
            "by_effective_action": _count_by_key(operations, "effective_action"),
            "system_override_count": sum(
                1
                for item in operations
                if isinstance(item.get("operation_payload"), dict)
                and item["operation_payload"].get("system_overrode_model_action")
            ),
        },
        "next_actions": [
            "如果同主题 create 过多，优先检查 L2 prompt 和相似场景拦截。",
            "如果 update/merge 被系统纠偏频繁触发，说明模型场景判断还不够稳定。",
        ],
    }


async def drill_down_persona(
    session: AsyncSession,
    *,
    user_id: str,
    persona_id: int | None = None,
) -> dict[str, Any]:
    """按 L3 persona id 下钻；不传 id 时默认取当前 active persona。"""

    query = select(Persona).where(Persona.user_id == user_id)
    if persona_id is not None:
        query = query.where(Persona.id == persona_id)
    else:
        # 默认取 active persona，符合大多数“解释当前回答依据”的使用场景。
        query = query.where(Persona.status == "active").order_by(Persona.version.desc(), Persona.id.desc())
    result = await session.execute(query.limit(1))
    persona = _first_scalar(result)
    if not persona:
        return {"tool": "memo_drill_down_persona", "found": False, "persona_id": persona_id, "user_id": user_id}

    scenario_ids = _normalize_int_ids(persona.source_scenario_ids)
    source_scenarios: list[dict[str, Any]] = []
    if scenario_ids:
        scenario_result = await session.execute(
            select(Scenario).where(Scenario.user_id == user_id, Scenario.id.in_(scenario_ids))
        )
        source_scenarios = [_scenario_to_tool_item(scenario) for scenario in _scalars(scenario_result)]

    return {
        "tool": "memo_drill_down_persona",
        "found": True,
        "persona": _persona_to_tool_item(persona),
        "source_scenarios": source_scenarios,
        "next_drilldown": {"scenario_ids": [item["scenario_id"] for item in source_scenarios]},
    }


async def drill_down_event(
    session: AsyncSession,
    *,
    user_id: str,
    event_id: int | str,
) -> dict[str, Any]:
    """按 event SQL id 或业务 event_id 下钻到 L0 事件和它关联的附件。"""

    if isinstance(event_id, int) or (isinstance(event_id, str) and event_id.isdigit()):
        query = select(MemoryEvent).where(MemoryEvent.user_id == user_id, MemoryEvent.id == int(event_id))
    else:
        # 同时兼容 SQL 主键和业务 event_id，方便 trace/source_refs 从不同入口回表。
        query = select(MemoryEvent).where(MemoryEvent.user_id == user_id, MemoryEvent.event_id == str(event_id))
    result = await session.execute(query.limit(1))
    event = _first_scalar(result)
    if not event:
        return {"tool": "memo_drill_down_event", "found": False, "event_id": event_id, "user_id": user_id}

    link_result = await session.execute(select(EventAttachment).where(EventAttachment.event_id == event.id))
    attachment_sql_ids = [link.attachment_id for link in _scalars(link_result)]
    attachments: list[dict[str, Any]] = []
    if attachment_sql_ids:
        # 事件和附件的绑定关系走关联表，而不是假设 content_json 一定完整可靠。
        attachment_result = await session.execute(
            select(Attachment).where(Attachment.user_id == user_id, Attachment.id.in_(attachment_sql_ids))
        )
        attachments = [_attachment_to_tool_item(attachment) for attachment in _scalars(attachment_result)]

    return {
        "tool": "memo_drill_down_event",
        "found": True,
        "event": _event_to_tool_item(event),
        "attachments": attachments,
        "next_drilldown": {"attachment_ids": [item["attachment_id"] for item in attachments]},
    }


async def drill_down_attachment(
    session: AsyncSession,
    *,
    user_id: str,
    attachment_id: int | str,
) -> dict[str, Any]:
    """按附件 SQL id 或业务 attachment_id 下钻到附件真源，并尝试回到来源 event。"""

    if isinstance(attachment_id, int) or (isinstance(attachment_id, str) and attachment_id.isdigit()):
        query = select(Attachment).where(Attachment.user_id == user_id, Attachment.id == int(attachment_id))
    else:
        query = select(Attachment).where(Attachment.user_id == user_id, Attachment.attachment_id == str(attachment_id))
    result = await session.execute(query.limit(1))
    attachment = _first_scalar(result)
    if not attachment:
        return {"tool": "memo_drill_down_attachment", "found": False, "attachment_id": attachment_id, "user_id": user_id}

    source_event = None
    if attachment.source_event_id:
        # 能回到 source_event 时，调试者就可以继续沿事件链看这份文件是怎么进入系统的。
        event_result = await session.execute(
            select(MemoryEvent).where(MemoryEvent.user_id == user_id, MemoryEvent.id == attachment.source_event_id).limit(1)
        )
        event = _first_scalar(event_result)
        source_event = _event_to_tool_item(event) if event else None

    return {
        "tool": "memo_drill_down_attachment",
        "found": True,
        "attachment": _attachment_to_tool_item(attachment),
        "source_event": source_event,
        "next_drilldown": {"event_id": source_event["event_sql_id"] if source_event else None},
    }


async def conversation_search(
    session: AsyncSession,
    *,
    user_id: str,
    query: str,
    session_id: str | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """搜索 L0 聊天视图，用于回答“原话/证据/哪一轮说过”。

    默认优先走 hybrid：向量命中 `conversation_chunk/conversation_summary`，
    关键词 lane 复用 recall 的统一后端，再按 event_id 回表到 Conversation。
    没有 session_id 或 hybrid 没命中时，退回 SQL LIKE 兜底，保证工具可用性。
    """

    safe_limit = max(1, int(limit))
    rows: list[Conversation] = []
    if session_id:
        limit_by_type = _conversation_limit_by_type(safe_limit)
        vector_hits = await search_vectors(
            query,
            user_id=user_id,
            session_id=session_id,
            limit_by_type=limit_by_type,
            top_k=max(12, safe_limit * 4),
        )
        keyword_hits = await search_keyword_hits(
            session,
            query=query,
            user_id=user_id,
            session_id=session_id,
            limit_by_type=limit_by_type,
        )
        fused_hits = _rrf_fuse_hits(vector_hits, keyword_hits) if keyword_hits else vector_hits
        event_ids = _ordered_unique_event_ids_from_hits(fused_hits, limit=safe_limit)
        rows = await _load_conversations_by_event_order(
            session,
            user_id=user_id,
            session_id=session_id,
            event_ids=event_ids,
        )
    if not rows:
        rows = await _conversation_keyword_fallback(
            session,
            user_id=user_id,
            query=query,
            session_id=session_id,
            limit=safe_limit,
        )

    items = [_conversation_to_tool_item(conversation) for conversation in rows[:safe_limit]]
    return {
        "tool": "memo_conversation_search",
        "query": query,
        "user_id": user_id,
        "session_id": session_id,
        "count": len(items),
        "items": items,
    }


def trace_search(
    *,
    user_id: str,
    session_id: str,
    limit: int = 3,
) -> dict[str, Any]:
    """读取最近 recall trace Markdown，帮助 agent 或调试面板解释召回过程。"""

    trace_root = Path(get_settings().TARGET_FILE_SANDBOX) / "recall_traces" / user_id / session_id
    if not trace_root.exists():
        return {
            "tool": "memo_trace_search",
            "user_id": user_id,
            "session_id": session_id,
            "count": 0,
            "items": [],
        }

    files = sorted(
        [path for path in trace_root.glob("*.md") if path.is_file()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:limit]
    # 这里只读最近若干 trace 文件的预览，不做全文索引，避免工具层变成第二套检索系统。
    items = [
        {
            "trace_path": str(path),
            "file_name": path.name,
            "preview": path.read_text(encoding="utf-8")[:4000],
        }
        for path in files
    ]
    return {
        "tool": "memo_trace_search",
        "user_id": user_id,
        "session_id": session_id,
        "count": len(items),
        "items": items,
    }


def drill_down_task_node(
    *,
    user_id: str,
    session_id: str,
    node_id: str,
    preview_chars: int = 6000,
) -> dict[str, Any]:
    """按短期上下文 node_id 下钻 refs 文件。

    这是短期 offload 对外暴露的标准工具：agent 平时只看 Mermaid 任务图，
    需要核对工具日志、网页、代码输出时，再用 node_id 取回对应 refs 预览。
    """
    return drill_down_task_context_node(
        user_id=user_id,
        session_id=session_id,
        node_id=node_id,
        preview_chars=preview_chars,
    )
