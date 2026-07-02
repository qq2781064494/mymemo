"""recall 业务入口：以向量检索为主，再按 SQL 主键回表取真内容。"""

from __future__ import annotations

from collections import defaultdict
import re
from types import SimpleNamespace

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.conversation import Conversation
from app.db.models.event import MemoryEvent
from app.db.models.memory import Memory
from app.db.models.scenario import Scenario
from app.memo.dedupe import are_memories_similar
from app.memo.dedupe import extract_memory_topics
from app.memo.prompting import build_conversation_context
from app.memo.prompting import build_memory_context
from app.memo.prompting import build_model_input
from app.memo.prompting import build_persona_context
from app.memo.prompting import build_scenario_context
from app.memo.prompting import build_stable_context
from app.memo.prompting import build_summary_context
from app.memo.storage import get_active_persona
from app.memo.storage import get_memories_by_ids
from app.memo.storage import get_memory_events_by_ids
from app.memo.storage import get_personas_by_ids
from app.memo.storage import get_scenarios_by_ids
from app.memo.storage import list_memories as list_memories_from_store
from app.memo.storage import list_scenarios_by_user
from app.memo.storage import search_memories as search_memories_from_store
from app.memo.types import RecallResult
from app.memo.types import VectorSearchHit
from app.memo.vector_index import MAX_EVENT_CHUNK_CHARS
from app.memo.vector_index import search_vectors


DEFAULT_VECTOR_LIMITS = {
    "persona": 1,
    "scenario": 2,
    "memory": 3,
    "conversation_summary": 3,
    "conversation_chunk": 4,
}


def _extract_query_terms(query: str) -> list[str]:
    """兼容旧检索流程：在向量不可用时，仍可按关键词做 SQL fallback。"""
    normalized = re.sub(r"[^\w\u4e00-\u9fff]+", " ", query)
    terms: list[str] = []
    for raw_term in normalized.split():
        term = raw_term.strip()
        if len(term) >= 2:
            terms.append(term)

    semantic_terms = {
        "偏好": ["偏好", "喜欢", "风格", "习惯"],
        "约束": ["约束", "限制", "不要", "必须", "保留"],
        "目标": ["目标", "计划", "想做", "后续"],
        "事实": ["事实", "信息", "背景"],
        "记忆": ["记忆", "长期"],
        "项目": ["项目", "memo", "LangGraph", "MySQL", "Redis", "SQLite"],
    }
    for trigger, related_terms in semantic_terms.items():
        if trigger in query:
            terms.extend(related_terms)

    unique_terms: list[str] = []
    seen: set[str] = set()
    for term in terms:
        lowered = term.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        unique_terms.append(term)
    return unique_terms


def _dedupe_memories(memories: list[Memory]) -> list[Memory]:
    """按主键去重，避免回表后重复注入。"""
    unique: list[Memory] = []
    seen_ids: set[int] = set()
    for memory in memories:
        if memory.id in seen_ids:
            continue
        seen_ids.add(memory.id)
        unique.append(memory)
    return unique


def _topic_priority(memory: Memory, query: str) -> tuple[int, int, int]:
    """按当前问题意图给记忆主题做优先级排序。"""
    lowered_query = query.lower()
    type_rank = {
        "constraint": 4 if any(term in lowered_query for term in ("约束", "限制", "不要", "必须", "保留")) else 0,
        "goal": 3 if any(term in lowered_query for term in ("目标", "计划", "后续", "想做")) else 0,
        "preference": 2 if any(term in lowered_query for term in ("偏好", "风格", "协作", "注释", "解释")) else 0,
        "fact": 1,
    }
    return (
        type_rank.get(memory.memory_type, 0),
        memory.priority,
        getattr(memory, "id", 0),
    )


def _cluster_memories(memories: list[Memory]) -> list[list[Memory]]:
    """按近义规则把候选记忆聚成簇，避免同主题重复注入。"""
    clusters: list[list[Memory]] = []
    for memory in memories:
        matched_cluster: list[Memory] | None = None
        for cluster in clusters:
            if any(are_memories_similar(memory, existing) for existing in cluster):
                matched_cluster = cluster
                break
        if matched_cluster is None:
            clusters.append([memory])
            continue
        matched_cluster.append(memory)
    return clusters


def _pick_cluster_memories(cluster: list[Memory]) -> list[Memory]:
    """同一主题最多保留 1 条主记忆和 1 条补充记忆。"""
    if not cluster:
        return []
    ordered = sorted(
        cluster,
        key=lambda memory: (memory.priority, memory.updated_at, memory.created_at, memory.id),
        reverse=True,
    )
    selected = [ordered[0]]
    for candidate in ordered[1:]:
        if len(selected) >= 2:
            break
        if candidate.content != selected[0].content:
            selected.append(candidate)
    return selected


def _is_topic_covered_by_stable_layers(memory: Memory, persona_text: str, scenario_text: str) -> bool:
    """如果 persona/scenario 已完整覆盖该主题，则不再重复注入 L1。"""
    combined = f"{persona_text}\n{scenario_text}".lower()
    if not combined.strip():
        return False
    memory_topics = extract_memory_topics(memory.content)
    if not memory_topics:
        return False
    stable_topics = extract_memory_topics(combined)
    return memory_topics.issubset(stable_topics)


def _trim_memories_for_injection(
    memories: list[Memory],
    *,
    query: str,
    persona_text: str,
    scenario_text: str,
    max_items: int = 3,
) -> list[Memory]:
    """对召回候选做主题聚类裁剪，并剔除被稳定层完整覆盖的内容。"""
    if not memories:
        return []
    ordered = sorted(memories, key=lambda memory: _topic_priority(memory, query), reverse=True)
    clusters = _cluster_memories(ordered)
    cluster_candidates = [memory for cluster in clusters for memory in _pick_cluster_memories(cluster)]

    trimmed: list[Memory] = []
    topic_counts: dict[str, int] = defaultdict(int)
    for memory in cluster_candidates:
        if _is_topic_covered_by_stable_layers(memory, persona_text, scenario_text):
            continue
        topics = extract_memory_topics(memory.content) or {f"memory:{memory.id}"}
        if any(topic_counts[topic] >= 2 for topic in topics):
            continue
        trimmed.append(memory)
        for topic in topics:
            topic_counts[topic] += 1
        if len(trimmed) >= max_items:
            break
    return trimmed


def _pick_related_scenarios(
    memories: list[Memory],
    scenarios: list[Scenario],
    max_items: int = 2,
) -> list[Scenario]:
    """优先挑选与命中记忆存在来源关联的场景。"""
    if not scenarios:
        return []
    if not memories:
        return scenarios[:max_items]

    memory_ids = {memory.id for memory in memories}
    related: list[Scenario] = []
    fallback: list[Scenario] = []
    for scenario in scenarios:
        fallback.append(scenario)
        source_ids = scenario.source_memory_ids or []
        if isinstance(source_ids, list) and memory_ids.intersection({item for item in source_ids if isinstance(item, int)}):
            related.append(scenario)
    selected = related or fallback
    return selected[:max_items]


def _select_related_scenarios(memories: list[Memory], scenarios: list[Scenario]) -> list[Scenario]:
    """兼容旧测试名：内部仍复用新的场景挑选实现。"""
    return _pick_related_scenarios(memories, scenarios, max_items=3)


def _extract_ids_by_type(hits: list[VectorSearchHit], doc_type: str) -> list[int]:
    """保持命中顺序地提取某一类型的 SQL 主键。"""
    ids: list[int] = []
    seen: set[int] = set()
    for hit in hits:
        if hit.doc_type != doc_type or hit.sql_id in seen:
            continue
        seen.add(hit.sql_id)
        ids.append(hit.sql_id)
    return ids


def _event_role_label(event: MemoryEvent) -> str:
    """把事件类型映射成注入时更自然的角色。"""
    if event.event_type == "user_message":
        return "user"
    if event.event_type == "assistant_message":
        return "assistant"
    return event.source or event.actor or "event"


def _slice_event_chunk(content: str, chunk_index: int, neighbor_window: int = 1) -> str:
    """从完整原文中按 chunk_index 补出证据片段，并顺带补邻近块。"""
    if not content:
        return ""
    chunks = [content[start : start + MAX_EVENT_CHUNK_CHARS] for start in range(0, len(content), MAX_EVENT_CHUNK_CHARS)]
    if not chunks:
        return ""
    start_index = max(0, chunk_index - neighbor_window)
    end_index = min(len(chunks), chunk_index + neighbor_window + 1)
    return "\n".join(chunks[start_index:end_index]).strip()


def _build_summary_views(events: list[MemoryEvent]) -> list[SimpleNamespace]:
    """把摘要命中事件整理成页面与 prompt 共用的轻视图。"""
    views: list[SimpleNamespace] = []
    for event in events:
        summary_text = (event.summary_text or "").strip()
        if not summary_text:
            continue
        views.append(
            SimpleNamespace(
                id=event.id,
                role=_event_role_label(event),
                content=summary_text,
                raw_content=event.content_text or "",
                summary_text=summary_text,
                event_id=event.event_id,
            )
        )
    return views


def _build_raw_chunk_views(events: list[MemoryEvent], raw_hits: list[VectorSearchHit]) -> list[SimpleNamespace]:
    """把原文 chunk 命中整理成证据视图，避免把整段长文重新塞回模型。"""
    hit_map = {(hit.sql_id, hit.chunk_index): hit for hit in raw_hits if hit.doc_type == "conversation_chunk"}
    views: list[SimpleNamespace] = []
    for event in events:
        candidate_hits = [hit for key, hit in hit_map.items() if key[0] == event.id]
        if not candidate_hits:
            continue
        for hit in sorted(candidate_hits, key=lambda item: item.chunk_index):
            chunk_text = _slice_event_chunk(event.content_text or "", hit.chunk_index, neighbor_window=1)
            if not chunk_text:
                continue
            views.append(
                SimpleNamespace(
                    id=event.id,
                    role=_event_role_label(event),
                    content=chunk_text,
                    raw_content=event.content_text or "",
                    summary_text=event.summary_text,
                    event_id=event.event_id,
                    chunk_index=hit.chunk_index,
                )
            )
    return views[:4]


async def list_memories(session: AsyncSession, session_id: str, limit: int = 20) -> list[Memory]:
    """列出某个 session 的最近记忆。"""
    return await list_memories_from_store(session, session_id=session_id, limit=limit)


async def _fallback_memory_search(
    session: AsyncSession,
    *,
    query: str,
    session_id: str,
    user_id: str,
    limit: int,
) -> list[Memory]:
    """当向量检索不可用时，退回 SQL 模糊检索与当前 session 高优先级记忆。"""
    matches = await search_memories_from_store(
        session,
        query=query,
        session_id=session_id,
        user_id=user_id,
        limit=limit,
    )
    if matches:
        return matches

    keyword_matches: list[Memory] = []
    for term in _extract_query_terms(query):
        term_matches = await search_memories_from_store(
            session,
            query=term,
            session_id=session_id,
            user_id=user_id,
            limit=limit,
        )
        keyword_matches.extend(term_matches)
    if keyword_matches:
        deduped = _dedupe_memories(keyword_matches)
        return deduped[:limit]

    fallback = await list_memories_from_store(session, session_id=session_id, limit=max(limit * 2, 10))
    fallback.sort(key=lambda memory: (memory.priority, memory.updated_at, memory.created_at), reverse=True)
    return fallback[:limit]


async def search_memories(
    session: AsyncSession,
    query: str,
    session_id: str | None = None,
    user_id: str | None = None,
    limit: int = 5,
) -> list[Memory]:
    """兼容旧接口：优先走向量召回，失败时再退回 SQL。"""
    if not user_id:
        return await _fallback_memory_search(
            session,
            query=query,
            session_id=session_id or "",
            user_id="",
            limit=limit,
        )
    try:
        hits = await search_vectors(
            query,
            user_id=user_id,
            session_id=session_id,
            limit_by_type={"memory": limit},
            top_k=max(limit * 2, 8),
        )
        memory_ids = _extract_ids_by_type(hits, "memory")
        if memory_ids:
            return await get_memories_by_ids(session, memory_ids[:limit])
    except Exception:
        pass
    return await _fallback_memory_search(
        session,
        query=query,
        session_id=session_id or user_id,
        user_id=user_id,
        limit=limit,
    )


async def recall_memory_bundle(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str,
    query: str,
    limit: int = 5,
) -> RecallResult:
    """执行分层 recall，并拼出最终给模型的输入。"""
    raw_hits: list[VectorSearchHit] = []
    try:
        raw_hits = await search_vectors(
            query,
            user_id=user_id,
            session_id=session_id,
            limit_by_type=DEFAULT_VECTOR_LIMITS,
            top_k=20,
        )
    except Exception:
        raw_hits = []

    persona_hits = [hit for hit in raw_hits if hit.doc_type == "persona"]
    scenario_hits = [hit for hit in raw_hits if hit.doc_type == "scenario"]
    memory_hits = [hit for hit in raw_hits if hit.doc_type == "memory"]
    summary_hits = [hit for hit in raw_hits if hit.doc_type == "conversation_summary" and hit.event_id]
    chunk_hits = [hit for hit in raw_hits if hit.doc_type == "conversation_chunk" and hit.event_id]

    persona_ids = _extract_ids_by_type(persona_hits, "persona")
    scenario_ids = _extract_ids_by_type(scenario_hits, "scenario")
    memory_ids = _extract_ids_by_type(memory_hits, "memory")
    summary_event_ids = _extract_ids_by_type(summary_hits, "conversation_summary")
    raw_event_ids = _extract_ids_by_type(chunk_hits, "conversation_chunk")

    recalled_persona = (await get_personas_by_ids(session, persona_ids[:1]))[0] if persona_ids else None
    if recalled_persona is None:
        recalled_persona = await get_active_persona(session, user_id=user_id)
        persona_ids = [recalled_persona.id] if recalled_persona else []

    recalled_scenarios = await get_scenarios_by_ids(session, scenario_ids[:2]) if scenario_ids else []
    if not recalled_scenarios:
        recalled_scenarios = await list_scenarios_by_user(session, user_id=user_id, limit=2)
        scenario_ids = [scenario.id for scenario in recalled_scenarios]

    recalled_memories = await get_memories_by_ids(session, memory_ids[: max(limit, 3)]) if memory_ids else []
    if not recalled_memories:
        recalled_memories = await _fallback_memory_search(
            session,
            query=query,
            session_id=session_id,
            user_id=user_id,
            limit=max(limit, 3),
        )
        memory_ids = [memory.id for memory in recalled_memories]

    summary_events = await get_memory_events_by_ids(session, summary_event_ids[:3]) if summary_event_ids else []
    raw_events = await get_memory_events_by_ids(session, raw_event_ids[:4]) if raw_event_ids else []

    summary_views = _build_summary_views(summary_events)
    raw_chunk_views = _build_raw_chunk_views(raw_events, chunk_hits)

    persona_context_text = build_persona_context(recalled_persona.content if recalled_persona else "")
    recalled_scenarios = _pick_related_scenarios(recalled_memories, recalled_scenarios, max_items=2)
    scenario_context_text = build_scenario_context(recalled_scenarios)
    trimmed_memories = _trim_memories_for_injection(
        _dedupe_memories(recalled_memories),
        query=query,
        persona_text=persona_context_text,
        scenario_text=scenario_context_text,
        max_items=3,
    )
    memory_context_text = build_memory_context(trimmed_memories, max_items=3)
    summary_context_text = build_summary_context(summary_views, max_items=3)
    raw_chunk_context_text = build_conversation_context(raw_chunk_views, max_items=4)
    stable_context_text = build_stable_context(persona_context_text, scenario_context_text)
    model_input = build_model_input(
        query,
        persona_context=persona_context_text,
        scenario_context=scenario_context_text,
        memory_context=memory_context_text,
        summary_context=summary_context_text,
        conversation_context=raw_chunk_context_text,
    )
    return RecallResult(
        ephemeral_memories=trimmed_memories,
        recalled_memories=trimmed_memories,
        recalled_scenarios=recalled_scenarios,
        recalled_persona=recalled_persona,
        recalled_conversations=raw_chunk_views,
        recalled_summary_event_ids=[event.id for event in summary_events],
        recalled_memory_ids=[memory.id for memory in trimmed_memories],
        recalled_scenario_ids=[scenario.id for scenario in recalled_scenarios],
        recalled_persona_ids=[recalled_persona.id] if recalled_persona else [],
        recalled_conversation_ids=[event.id for event in raw_events],
        vector_hits=raw_hits,
        summary_vector_hits=summary_hits,
        raw_vector_hits=chunk_hits,
        memory_context_text=memory_context_text,
        persona_context_text=persona_context_text,
        scenario_context_text=scenario_context_text,
        summary_context_text=summary_context_text,
        raw_chunk_context_text=raw_chunk_context_text,
        conversation_context_text=raw_chunk_context_text,
        stable_context_text=stable_context_text,
        model_input=model_input,
    )
