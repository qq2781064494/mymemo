"""Recall 层：分层召回、融合、裁剪并生成最终模型上下文。

本文件负责：
- 按 query 检索 persona / scenario / memory / summary / raw chunk
- 将 Milvus 命中的向量 metadata 回表到 MySQL 真源
- 按 L3 -> L2 -> L1 -> L0 组装上下文
- 裁剪高层已覆盖的重复 L1
- 生成 model_input 和 recall trace，解释为什么命中、为什么裁掉、如何下钻

不负责：
- 写入新的 L1/L2/L3
- 修改真源事件
- demo 展示
"""

from __future__ import annotations

from collections import defaultdict
import math
import re
from types import SimpleNamespace
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.dialects.mysql import match
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models.conversation import Conversation
from app.db.models.event import MemoryEvent
from app.db.models.event_chunk import EventChunk
from app.db.models.memory import Memory
from app.db.models.persona import Persona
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
from app.memo.storage import get_event_chunks
from app.memo.storage import get_memories_by_ids
from app.memo.storage import get_memory_events_by_ids
from app.memo.storage import get_personas_by_ids
from app.memo.storage import get_recent_extractable_events
from app.memo.storage import get_scenarios_by_ids
from app.memo.storage import list_attachments_by_event_ids
from app.memo.storage import list_scenarios_by_user
from app.memo.recall_trace import _build_recall_drilldown_map
from app.memo.recall_trace import _build_recall_evidence_chain_summary
from app.memo.recall_trace import _build_recall_projection_paths
from app.memo.recall_trace import _collect_attachment_ids_from_views
from app.memo.recall_trace import _write_recall_trace_markdown
from app.memo.types import RecallPlan
from app.memo.types import RecallQuality
from app.memo.types import RecallResult
from app.memo.types import VectorSearchHit
from app.memo.vector_index import search_vectors


ROUTE_KEYWORDS = {
    "evidence_query": ("原话", "原文", "证据", "具体", "哪一句", "出处", "证明"),
    "scenario_query": ("约束", "限制", "必须", "不要", "保留", "项目", "背景"),
    "persona_query": ("偏好", "风格", "习惯", "喜欢", "协作", "注释", "解释"),
    "fact_query": ("事实", "结论", "记得", "总结", "信息", "之前说"),
}

ROUTE_LIMITS: dict[str, dict[str, int]] = {
    "persona_query": {"persona": 1, "scenario": 1, "memory": 2, "conversation_summary": 1, "conversation_chunk": 0},
    "scenario_query": {"persona": 1, "scenario": 2, "memory": 3, "conversation_summary": 2, "conversation_chunk": 1},
    "fact_query": {"persona": 0, "scenario": 1, "memory": 3, "conversation_summary": 2, "conversation_chunk": 2},
    "evidence_query": {"persona": 0, "scenario": 1, "memory": 2, "conversation_summary": 2, "conversation_chunk": 4},
}

ROUTE_PRIORITY = {
    "evidence_query": 4,
    "scenario_query": 3,
    "persona_query": 2,
    "fact_query": 1,
}

SESSION_BONUS_BY_TYPE = {
    "memory": 0.04,
    "conversation_summary": 0.06,
    "conversation_chunk": 0.08,
}
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75

# 轻量字符预算比例：先用字符近似 token，避免新增 tokenizer 依赖。
# 高层 persona/scenario 更稳定，预算更“硬”；raw/task 是可下钻证据，超预算时优先裁剪。
CONTEXT_LAYER_KEYS = {
    "persona": "persona_context_text",
    "scenario": "scenario_context_text",
    "memory": "memory_context_text",
    "summary": "summary_context_text",
    "raw_chunk": "raw_chunk_context_text",
    "task_context": "task_context_text",
}
CONTEXT_LAYER_BUDGET_RATIOS = {
    "persona": 0.18,
    "scenario": 0.22,
    "memory": 0.20,
    "summary": 0.18,
    "raw_chunk": 0.12,
    "task_context": 0.10,
}


# ---------------------------------------------------------------------------
# Recall 路由与层级预算：先判断该走 persona/scenario/fact/evidence 哪条路
# ---------------------------------------------------------------------------


def _default_recall_limits() -> dict[str, int]:
    """从 Settings 读取默认召回预算。

    TencentDB-Agent-Memory 的 recall top-k 是配置项；这里也避免把各层预算
    写死在 recall 主链里，后续可以只改 `.env` 调试注入强度。
    """
    return dict(get_settings().recall_default_limits)


def build_recall_plan(query: str) -> RecallPlan:
    """根据当前 query 的意图，决定 recall 路由和各层预算。"""
    lowered_query = query.lower()
    scores = {route: 0 for route in ROUTE_KEYWORDS}
    matches: dict[str, list[str]] = {route: [] for route in ROUTE_KEYWORDS}
    for route, keywords in ROUTE_KEYWORDS.items():
        matched_keywords = [keyword for keyword in keywords if keyword in lowered_query]
        matches[route] = matched_keywords
        scores[route] = len(matched_keywords)

    # “记得吗/总结一下”这类表达更偏高层画像或场景，而不是直接打到底层原文。
    if "记得" in lowered_query or "总结" in lowered_query:
        scores["persona_query"] += 1
        scores["scenario_query"] += 1
        matches["persona_query"].append("记得/总结")
        matches["scenario_query"].append("记得/总结")

    if not any(scores.values()):
        # 没有明显路由信号时默认走 fact_query，优先返回可复用事实而不是强行上原文证据。
        route = "fact_query"
    else:
        # 同分时由 ROUTE_PRIORITY 决定，更具体的 evidence/scenario 路线优先级更高。
        route = max(scores, key=lambda item: (scores[item], ROUTE_PRIORITY[item]))
    limit_by_type = _default_recall_limits()
    limit_by_type.update(ROUTE_LIMITS[route])
    return RecallPlan(
        route=route,  # type: ignore[arg-type]
        use_persona=limit_by_type["persona"] > 0,
        use_scenario=limit_by_type["scenario"] > 0,
        use_memory=limit_by_type["memory"] > 0,
        use_summary=limit_by_type["conversation_summary"] > 0,
        use_raw_chunk=limit_by_type["conversation_chunk"] > 0,
        need_evidence=route == "evidence_query",
        limit_by_type=limit_by_type,
        route_scores=dict(scores),
        route_matches={key: value for key, value in matches.items() if value},
    )


def _sort_hits_for_lane(hits: list[VectorSearchHit], *, route: str, session_id: str) -> list[VectorSearchHit]:
    """对单条 lane 的命中做轻量重排。"""
    del route
    # 当前只用 session bonus 和 chunk_index 做轻量排序，真正的层级裁剪仍在主流程后面完成。
    return sorted(
        hits,
        key=lambda hit: (
            hit.score + (SESSION_BONUS_BY_TYPE.get(hit.doc_type, 0.0) if hit.session_id == session_id else 0.0),
            hit.chunk_index * -1,
        ),
        reverse=True,
    )


def _query_terms(query: str) -> list[str]:
    """把自然语言 query 转成关键词召回用的轻量 term 列表。

    SQL 侧仍用 LIKE 做候选召回，候选排序则走 `_bm25_scores`。后续如果切到
    MySQL FULLTEXT、Whoosh、Tantivy 或独立 BM25 服务，主链可以保持不变。
    """
    terms: list[str] = []
    lowered_query = query.lower().strip()
    for keywords in ROUTE_KEYWORDS.values():
        for keyword in keywords:
            if keyword in lowered_query and keyword not in terms:
                terms.append(keyword)
    for token in re.findall(r"[A-Za-z0-9_]{2,}|[\u4e00-\u9fff]{2,}", query):
        if len(token) <= 12 and token not in terms:
            terms.append(token)
    if lowered_query and lowered_query not in terms:
        terms.append(lowered_query[:32])
    return terms[:12]


# ---------------------------------------------------------------------------
# Keyword lane：MySQL LIKE/BM25 或 FULLTEXT，输出统一 VectorSearchHit
# ---------------------------------------------------------------------------


def _like_any(column, terms: list[str]):
    """构造多个 LIKE 条件；terms 为空时返回 None 方便调用方跳过 SQL。"""
    if not terms:
        return None
    return or_(*[column.like(f"%{term}%") for term in terms])


def _fulltext_query(query: str, terms: list[str]) -> str:
    """构造 MySQL FULLTEXT 使用的查询文本。

    MySQL 的分词能力由库配置决定，尤其中文场景可能需要 ngram parser。
    这里尽量保留原 query，同时把路由关键词补进去，让 `MATCH AGAINST`
    能拿到比单个短词更稳定的查询串。
    """
    parts: list[str] = []
    normalized_query = query.strip()
    if normalized_query:
        parts.append(normalized_query)
    for term in terms:
        if term and term not in parts:
            parts.append(term)
    return " ".join(parts)[:512]


def _fulltext_score_expr(*columns, query: str):
    """返回 MySQL `MATCH (...) AGAINST (...)` 分数表达式。

    这层只封装 SQLAlchemy 的 MySQL 方言表达式，方便 keyword lane 在
    `LIKE/BM25` 和 `FULLTEXT` 之间切换，不影响 recall 后面的 RRF 融合。
    """
    return match(*columns, against=query, in_boolean_mode=False)


def _bm25_doc_length(text: str) -> int:
    """估算文档长度，用于 BM25 长度归一化。

    中文没有空格分词时，先按连续中文片段/英文词粗切；这不是完美分词，
    但已经比“命中一次就同分”更稳定，后续可以无缝替换成 jieba/Tantivy。
    """
    tokens = re.findall(r"[A-Za-z0-9_]{2,}|[\u4e00-\u9fff]{1,}", text.lower())
    return max(1, sum(len(token) if re.fullmatch(r"[\u4e00-\u9fff]+", token) else 1 for token in tokens))


def _bm25_scores(texts: list[str], terms: list[str]) -> list[float]:
    """对一批候选文本计算轻量 BM25 分数。

    这里的 BM25 是 keyword lane 的本地 scorer：SQL 负责把候选拿出来，
    这个函数负责按词频、文档长度和 term 稀有度重排，避免长文本或重复词
    直接把“是否命中”这种粗糙分数污染 recall。
    """
    normalized_terms = [term.lower() for term in terms if term.strip()]
    if not texts or not normalized_terms:
        return [0.0 for _ in texts]

    lowered_texts = [(text or "").lower() for text in texts]
    doc_lengths = [_bm25_doc_length(text) for text in lowered_texts]
    avg_doc_length = sum(doc_lengths) / max(1, len(doc_lengths))
    scores: list[float] = []
    for doc_index, text in enumerate(lowered_texts):
        score = 0.0
        doc_length = doc_lengths[doc_index]
        for term in normalized_terms:
            term_frequency = text.count(term)
            if term_frequency <= 0:
                continue
            doc_frequency = sum(1 for candidate in lowered_texts if term in candidate)
            # doc_frequency / idf 在当前候选集内部计算，目标是做本地重排，而不是全库精确 BM25。
            idf = max(0.0, math.log(1 + (len(lowered_texts) - doc_frequency + 0.5) / (doc_frequency + 0.5)))
            denominator = term_frequency + BM25_K1 * (1 - BM25_B + BM25_B * doc_length / max(1.0, avg_doc_length))
            score += idf * (term_frequency * (BM25_K1 + 1)) / max(denominator, 1e-9)
        scores.append(score)
    return scores


async def _like_bm25_persona_hits(
    session: AsyncSession,
    *,
    terms: list[str],
    user_id: str,
    limit: int,
) -> list[VectorSearchHit]:
    """LIKE/BM25 检索 L3 persona。

    Persona 是最高层画像，数量很少，所以这里只取 active 版本并给 BM25 分。
    """
    where_clause = _like_any(Persona.content, terms)
    if where_clause is None or limit <= 0:
        return []

    result = await session.execute(
        select(Persona)
        .where(Persona.user_id == user_id, Persona.status == "active", where_clause)
        .order_by(Persona.version.desc(), Persona.id.desc())
        .limit(max(1, limit * 2))
    )
    rows = list(result.scalars())
    scores = _bm25_scores([row.content for row in rows], terms)
    return [
        VectorSearchHit(
            doc_type="persona",
            sql_id=row.id,
            event_id=None,
            user_id=row.user_id,
            session_id=None,
            chunk_index=0,
            role=None,
            score=bm25_score,
            content_hash=f"keyword:persona:{row.id}",
        )
        for row, bm25_score in zip(rows, scores, strict=False)
        if bm25_score > 0
    ]


async def _like_bm25_scenario_hits(
    session: AsyncSession,
    *,
    terms: list[str],
    user_id: str,
    limit: int,
) -> list[VectorSearchHit]:
    """LIKE/BM25 检索 L2 scenario，标题和摘要都参与候选召回。"""
    if limit <= 0:
        return []

    scenario_where = or_(*[condition for condition in [_like_any(Scenario.title, terms), _like_any(Scenario.summary, terms)] if condition is not None])
    result = await session.execute(
        select(Scenario)
        .where(Scenario.user_id == user_id, Scenario.status == "active", scenario_where)
        .order_by(Scenario.heat.desc(), Scenario.updated_at.desc(), Scenario.id.desc())
        .limit(max(2, limit * 3))
    )
    rows = list(result.scalars())
    texts = [f"{row.title}\n{row.summary}\n{getattr(row, 'scenario_type', '')}" for row in rows]
    scores = _bm25_scores(texts, terms)
    return [
        VectorSearchHit(
            doc_type="scenario",
            sql_id=row.id,
            event_id=None,
            user_id=row.user_id,
            session_id=row.session_id,
            chunk_index=0,
            role=None,
            score=bm25_score + (row.heat or 0) * 0.01,
            content_hash=f"keyword:scenario:{row.id}",
        )
        for row, bm25_score in zip(rows, scores, strict=False)
        if bm25_score > 0
    ]


async def _like_bm25_memory_hits(
    session: AsyncSession,
    *,
    terms: list[str],
    user_id: str,
    limit: int,
) -> list[VectorSearchHit]:
    """LIKE/BM25 检索 L1 memory，并用 priority 做轻量加权。"""
    if limit <= 0:
        return []

    memory_where = or_(*[condition for condition in [_like_any(Memory.content, terms), _like_any(Memory.scene_hint, terms)] if condition is not None])
    result = await session.execute(
        select(Memory)
        .where(Memory.user_id == user_id, memory_where)
        .order_by(Memory.priority.desc(), Memory.updated_at.desc(), Memory.id.desc())
        .limit(max(3, limit * 4))
    )
    rows = list(result.scalars())
    texts = [f"{row.content}\n{getattr(row, 'scene_hint', '')}" for row in rows]
    scores = _bm25_scores(texts, terms)
    return [
        VectorSearchHit(
            doc_type="memory",
            sql_id=row.id,
            event_id=None,
            user_id=row.user_id,
            session_id=row.session_id,
            chunk_index=0,
            role=None,
            score=bm25_score + row.priority * 0.005,
            content_hash=f"keyword:memory:{row.id}",
        )
        for row, bm25_score in zip(rows, scores, strict=False)
        if bm25_score > 0
    ]


async def _like_bm25_event_hits(
    session: AsyncSession,
    *,
    terms: list[str],
    user_id: str,
    session_id: str,
    limit: int,
    doc_type: str,
) -> list[VectorSearchHit]:
    """LIKE/BM25 检索 L0 事件摘要或原文 chunk。

    摘要和原文共用同一张 `memory_events` 真源表，只是 doc_type 和候选字段不同。
    """
    if limit <= 0:
        return []

    event_where = or_(*[condition for condition in [_like_any(MemoryEvent.content_text, terms), _like_any(MemoryEvent.summary_text, terms)] if condition is not None])
    is_summary = doc_type == "conversation_summary"
    result = await session.execute(
        select(MemoryEvent)
        .where(
            MemoryEvent.user_id == user_id,
            MemoryEvent.session_id == session_id,
            *( [MemoryEvent.summary_text.is_not(None)] if is_summary else [] ),
            event_where,
        )
        .order_by(MemoryEvent.id.desc())
        .limit(max(2 if is_summary else 4, limit * 3))
    )
    rows = list(result.scalars())
    texts = [f"{row.summary_text}\n{row.content_text}" if is_summary else (row.content_text or "") for row in rows]
    scores = _bm25_scores(texts, terms)
    hash_prefix = "summary" if is_summary else "chunk"
    return [
        VectorSearchHit(
            doc_type=doc_type,
            sql_id=row.id,
            event_id=row.event_id,
            user_id=row.user_id,
            session_id=row.session_id,
            chunk_index=0,
            role=_event_role_label(row),
            score=bm25_score,
            content_hash=f"keyword:{hash_prefix}:{row.id}",
        )
        for row, bm25_score in zip(rows, scores, strict=False)
        if bm25_score > 0
    ]


async def _search_keyword_hits_like_bm25(
    session: AsyncSession,
    *,
    terms: list[str],
    user_id: str,
    session_id: str,
    limit_by_type: dict[str, int],
) -> list[VectorSearchHit]:
    """使用 LIKE 取候选，再用本地 BM25 重排。

    这是开发期最稳的关键词兜底实现：不要求数据库有 FULLTEXT 索引，
    也不依赖 MySQL 分词配置。正式线上可通过 `mysql_fulltext` 后端升级。
    """
    hits: list[VectorSearchHit] = []
    # 各层统一输出 VectorSearchHit，后面的 RRF、回表和 trace 就不必区分关键词后端实现。
    hits.extend(await _like_bm25_persona_hits(session, terms=terms, user_id=user_id, limit=limit_by_type.get("persona", 0)))
    hits.extend(await _like_bm25_scenario_hits(session, terms=terms, user_id=user_id, limit=limit_by_type.get("scenario", 0)))
    hits.extend(await _like_bm25_memory_hits(session, terms=terms, user_id=user_id, limit=limit_by_type.get("memory", 0)))
    hits.extend(
        await _like_bm25_event_hits(
            session,
            terms=terms,
            user_id=user_id,
            session_id=session_id,
            limit=limit_by_type.get("conversation_summary", 0),
            doc_type="conversation_summary",
        )
    )
    hits.extend(
        await _like_bm25_event_hits(
            session,
            terms=terms,
            user_id=user_id,
            session_id=session_id,
            limit=limit_by_type.get("conversation_chunk", 0),
            doc_type="conversation_chunk",
        )
    )
    return hits


async def _fulltext_persona_hits(
    session: AsyncSession,
    *,
    fulltext_query: str,
    terms: list[str],
    user_id: str,
    limit: int,
) -> list[VectorSearchHit]:
    """MySQL FULLTEXT 检索 L3 persona。"""
    if limit <= 0:
        return []

    score_expr = _fulltext_score_expr(Persona.content, query=fulltext_query)
    result = await session.execute(
        select(Persona, score_expr.label("keyword_score"))
        .where(Persona.user_id == user_id, Persona.status == "active", score_expr > 0)
        .order_by(score_expr.desc(), Persona.version.desc(), Persona.id.desc())
        .limit(max(1, limit * 2))
    )
    rows = list(result.all())
    bm25_scores = _bm25_scores([row.content for row, _ in rows], terms)
    return [
        VectorSearchHit(
            doc_type="persona",
            sql_id=row.id,
            event_id=None,
            user_id=row.user_id,
            session_id=None,
            chunk_index=0,
            role=None,
            score=float(fulltext_score or 0.0) + bm25_score * 0.2,
            content_hash=f"keyword:mysql_fulltext:persona:{row.id}",
        )
        for (row, fulltext_score), bm25_score in zip(rows, bm25_scores, strict=False)
        if float(fulltext_score or 0.0) + bm25_score * 0.2 > 0
    ]


async def _fulltext_scenario_hits(
    session: AsyncSession,
    *,
    fulltext_query: str,
    terms: list[str],
    user_id: str,
    limit: int,
) -> list[VectorSearchHit]:
    """MySQL FULLTEXT 检索 L2 scenario。"""
    if limit <= 0:
        return []

    score_expr = _fulltext_score_expr(Scenario.title, Scenario.summary, query=fulltext_query)
    result = await session.execute(
        select(Scenario, score_expr.label("keyword_score"))
        .where(Scenario.user_id == user_id, Scenario.status == "active", score_expr > 0)
        .order_by(score_expr.desc(), Scenario.heat.desc(), Scenario.updated_at.desc(), Scenario.id.desc())
        .limit(max(2, limit * 3))
    )
    rows = list(result.all())
    texts = [f"{row.title}\n{row.summary}\n{getattr(row, 'scenario_type', '')}" for row, _ in rows]
    bm25_scores = _bm25_scores(texts, terms)
    return [
        VectorSearchHit(
            doc_type="scenario",
            sql_id=row.id,
            event_id=None,
            user_id=row.user_id,
            session_id=row.session_id,
            chunk_index=0,
            role=None,
            score=float(fulltext_score or 0.0) + bm25_score * 0.2 + (row.heat or 0) * 0.01,
            content_hash=f"keyword:mysql_fulltext:scenario:{row.id}",
        )
        for (row, fulltext_score), bm25_score in zip(rows, bm25_scores, strict=False)
        if float(fulltext_score or 0.0) + bm25_score * 0.2 > 0
    ]


async def _fulltext_memory_hits(
    session: AsyncSession,
    *,
    fulltext_query: str,
    terms: list[str],
    user_id: str,
    limit: int,
) -> list[VectorSearchHit]:
    """MySQL FULLTEXT 检索 L1 memory，并保留 priority 加权。"""
    if limit <= 0:
        return []

    score_expr = _fulltext_score_expr(Memory.content, Memory.scene_hint, query=fulltext_query)
    result = await session.execute(
        select(Memory, score_expr.label("keyword_score"))
        .where(Memory.user_id == user_id, score_expr > 0)
        .order_by(score_expr.desc(), Memory.priority.desc(), Memory.updated_at.desc(), Memory.id.desc())
        .limit(max(3, limit * 4))
    )
    rows = list(result.all())
    texts = [f"{row.content}\n{getattr(row, 'scene_hint', '')}" for row, _ in rows]
    bm25_scores = _bm25_scores(texts, terms)
    return [
        VectorSearchHit(
            doc_type="memory",
            sql_id=row.id,
            event_id=None,
            user_id=row.user_id,
            session_id=row.session_id,
            chunk_index=0,
            role=None,
            score=float(fulltext_score or 0.0) + bm25_score * 0.2 + row.priority * 0.005,
            content_hash=f"keyword:mysql_fulltext:memory:{row.id}",
        )
        for (row, fulltext_score), bm25_score in zip(rows, bm25_scores, strict=False)
        if float(fulltext_score or 0.0) + bm25_score * 0.2 > 0
    ]


async def _fulltext_event_hits(
    session: AsyncSession,
    *,
    fulltext_query: str,
    terms: list[str],
    user_id: str,
    session_id: str,
    limit: int,
    doc_type: str,
) -> list[VectorSearchHit]:
    """MySQL FULLTEXT 检索 L0 摘要或原文事件。"""
    if limit <= 0:
        return []

    is_summary = doc_type == "conversation_summary"
    event_score_expr = _fulltext_score_expr(MemoryEvent.content_text, MemoryEvent.summary_text, query=fulltext_query)
    result = await session.execute(
        select(MemoryEvent, event_score_expr.label("keyword_score"))
        .where(
            MemoryEvent.user_id == user_id,
            MemoryEvent.session_id == session_id,
            *( [MemoryEvent.summary_text.is_not(None)] if is_summary else [] ),
            event_score_expr > 0,
        )
        .order_by(event_score_expr.desc(), MemoryEvent.id.desc())
        .limit(max(2 if is_summary else 4, limit * 3))
    )
    rows = list(result.all())
    texts = [f"{row.summary_text}\n{row.content_text}" if is_summary else (row.content_text or "") for row, _ in rows]
    bm25_scores = _bm25_scores(texts, terms)
    hash_prefix = "summary" if is_summary else "chunk"
    return [
        VectorSearchHit(
            doc_type=doc_type,
            sql_id=row.id,
            event_id=row.event_id,
            user_id=row.user_id,
            session_id=row.session_id,
            chunk_index=0,
            role=_event_role_label(row),
            score=float(fulltext_score or 0.0) + bm25_score * 0.2,
            content_hash=f"keyword:mysql_fulltext:{hash_prefix}:{row.id}",
        )
        for (row, fulltext_score), bm25_score in zip(rows, bm25_scores, strict=False)
        if float(fulltext_score or 0.0) + bm25_score * 0.2 > 0
    ]


async def _search_keyword_hits_mysql_fulltext(
    session: AsyncSession,
    *,
    query: str,
    terms: list[str],
    user_id: str,
    session_id: str,
    limit_by_type: dict[str, int],
) -> list[VectorSearchHit]:
    """使用 MySQL FULLTEXT 做正式关键词 lane。

    FULLTEXT 负责候选召回和基础相关性分数，本地 BM25 只作为同分/短文本场景的
    辅助补强。这样能更贴近 TencentDB-Agent-Memory 的 keyword lane，而不是
    永远停留在 `LIKE` 扫描。
    """
    fulltext_query = _fulltext_query(query, terms)
    if not fulltext_query:
        return []

    hits: list[VectorSearchHit] = []
    hits.extend(await _fulltext_persona_hits(session, fulltext_query=fulltext_query, terms=terms, user_id=user_id, limit=limit_by_type.get("persona", 0)))
    hits.extend(await _fulltext_scenario_hits(session, fulltext_query=fulltext_query, terms=terms, user_id=user_id, limit=limit_by_type.get("scenario", 0)))
    hits.extend(await _fulltext_memory_hits(session, fulltext_query=fulltext_query, terms=terms, user_id=user_id, limit=limit_by_type.get("memory", 0)))
    hits.extend(
        await _fulltext_event_hits(
            session,
            fulltext_query=fulltext_query,
            terms=terms,
            user_id=user_id,
            session_id=session_id,
            limit=limit_by_type.get("conversation_summary", 0),
            doc_type="conversation_summary",
        )
    )
    hits.extend(
        await _fulltext_event_hits(
            session,
            fulltext_query=fulltext_query,
            terms=terms,
            user_id=user_id,
            session_id=session_id,
            limit=limit_by_type.get("conversation_chunk", 0),
            doc_type="conversation_chunk",
        )
    )
    return hits


async def _search_keyword_hits_external_bm25(
    *,
    query: str,
    user_id: str,
    session_id: str,
    limit_by_type: dict[str, int],
) -> list[VectorSearchHit]:
    """调用独立 BM25 索引，作为 recall keyword lane。"""
    settings = get_settings()
    return _search_external_bm25_index(
        query,
        user_id=user_id,
        session_id=session_id,
        limit_by_type=limit_by_type,
        top_k=max(1, int(settings.BM25_TOP_K)),
    )


def _search_external_bm25_index(
    query: str,
    *,
    user_id: str,
    session_id: str | None,
    limit_by_type: dict[str, int],
    top_k: int,
) -> list[VectorSearchHit]:
    """延迟导入独立 BM25 索引，避免 app.memo 初始化循环。"""
    from app.integrations.keyword_index import search as keyword_search

    return keyword_search(
        query,
        user_id=user_id,
        session_id=session_id,
        limit_by_type=limit_by_type,
        top_k=top_k,
    )


async def search_keyword_hits(
    session: AsyncSession,
    *,
    query: str,
    user_id: str,
    session_id: str,
    limit_by_type: dict[str, int],
) -> list[VectorSearchHit]:
    """用 MySQL 关键词检索补齐 recall lane。

    根据 `RECALL_KEYWORD_BACKEND` 切换后端：
    - `like_bm25`：LIKE 拿候选，本地 BM25 重排，适合开发兜底。
    - `mysql_fulltext`：MySQL MATCH AGAINST 正式关键词 lane。
    - `external_bm25`：独立 SQLite BM25 索引。
    返回结构始终和向量命中保持一致，后面的 RRF / 回表 / 注入不用关心后端。
    """
    terms = _query_terms(query)
    if not terms:
        # 查询里没有可用关键词时，直接跳过 keyword lane，
        # 避免为了空 terms 做一轮没有意义的 SQL。
        return []

    backend = get_settings().recall_keyword_backend
    if backend == "disabled":
        # 允许部署侧显式关闭关键词检索，只保留向量 lane。
        return []
    if backend == "external_bm25":
        return await _search_keyword_hits_external_bm25(
            query=query,
            user_id=user_id,
            session_id=session_id,
            limit_by_type=limit_by_type,
        )
    if backend == "mysql_fulltext":
        # FULLTEXT 是线上优先方案：候选和初排都在 MySQL 内完成，
        # 再和向量 lane 做统一融合。
        return await _search_keyword_hits_mysql_fulltext(
            session,
            query=query,
            terms=terms,
            user_id=user_id,
            session_id=session_id,
            limit_by_type=limit_by_type,
        )
    # 默认退回 like_bm25：不依赖额外索引，适合本地开发和兼容环境。
    return await _search_keyword_hits_like_bm25(
        session,
        terms=terms,
        user_id=user_id,
        session_id=session_id,
        limit_by_type=limit_by_type,
    )


# ---------------------------------------------------------------------------
# Hybrid fusion：向量 lane 与关键词 lane 用 RRF 合并，后续主链不关心来源
# ---------------------------------------------------------------------------


def _rrf_fuse_hits(vector_hits: list[VectorSearchHit], keyword_hits: list[VectorSearchHit]) -> list[VectorSearchHit]:
    """用 RRF 融合向量 lane 和关键词 lane，避免单一路径偏科。"""
    best_hits: dict[tuple[str, int, int], VectorSearchHit] = {}
    scores: dict[tuple[str, int, int], float] = defaultdict(float)
    for lane_weight, hits in ((1.0, vector_hits), (0.9, keyword_hits)):
        # 当前轻微偏向向量 lane；关键词 lane 作为互补证据，而不是完全等权覆盖。
        for rank, hit in enumerate(hits, start=1):
            key = (hit.doc_type, hit.sql_id, hit.chunk_index)
            scores[key] += lane_weight / (RRF_K + rank)
            current = best_hits.get(key)
            if current is None or hit.score > current.score:
                best_hits[key] = hit
    fused: list[VectorSearchHit] = []
    for key, hit in best_hits.items():
        fused.append(
            VectorSearchHit(
                doc_type=hit.doc_type,
                sql_id=hit.sql_id,
                event_id=hit.event_id,
                user_id=hit.user_id,
                session_id=hit.session_id,
                chunk_index=hit.chunk_index,
                role=hit.role,
                score=scores[key],
                content_hash=hit.content_hash,
            )
        )
    return sorted(fused, key=lambda hit: hit.score, reverse=True)


# ---------------------------------------------------------------------------
# L1 memory 裁剪：同义聚类、高层覆盖判断、L1 只做补充
# ---------------------------------------------------------------------------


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


def _memory_layer_topics(memory: Memory) -> set[str]:
    """抽取一条 L1 在 recall 裁剪阶段可代表的主题。

    L1 的 `scene_hint / scene_reason` 是提前给 L2 的场景线索。Tencent 风格的
    分层 recall 不能只看 atom 正文，否则“正文较泛、场景线索很准”的记忆仍会
    被重复注入；这里把三者合并成同一组主题，用于判断高层是否已经覆盖。
    """
    topic_text = "\n".join(
        part
        for part in [
            getattr(memory, "content", "") or "",
            getattr(memory, "scene_hint", "") or "",
            getattr(memory, "scene_reason", "") or "",
        ]
        if part
    )
    return extract_memory_topics(topic_text)


def _is_topic_covered_by_stable_layers(memory: Memory, persona_text: str, scenario_text: str) -> bool:
    """如果 persona/scenario 已完整覆盖该主题，则不再重复注入 L1。"""
    return bool(_memory_stable_layer_coverage(memory, persona_text, scenario_text).get("covered_by_stable_layers"))


def _memory_stable_layer_coverage(memory: Memory, persona_text: str, scenario_text: str) -> dict[str, Any]:
    """解释一条 L1 是否已被 persona/scenario 稳定层覆盖。

    分层 recall 的关键不是简单少塞 L1，而是要能说明“为什么高层已经够了”：
    是 L3 persona 吸收了，L2 scenario 吸收了，还是两层合起来覆盖了这个 atom。
    """
    combined = f"{persona_text}\n{scenario_text}"
    persona_topics = extract_memory_topics(persona_text)
    scenario_topics = extract_memory_topics(scenario_text)
    if not combined.strip():
        persona_topics = set()
        scenario_topics = set()
    memory_topics = _memory_layer_topics(memory)
    stable_topics = persona_topics.union(scenario_topics)
    covered_by_persona = bool(memory_topics) and memory_topics.issubset(persona_topics)
    covered_by_scenario = bool(memory_topics) and memory_topics.issubset(scenario_topics)
    covered_by_stable = bool(memory_topics) and memory_topics.issubset(stable_topics)
    if covered_by_persona and covered_by_scenario:
        coverage_layer = "persona_and_scenario"
    elif covered_by_persona:
        coverage_layer = "persona"
    elif covered_by_scenario:
        coverage_layer = "scenario"
    elif covered_by_stable:
        coverage_layer = "combined_stable_layers"
    else:
        coverage_layer = "none"
    return {
        "covered_by_stable_layers": covered_by_stable,
        "covered_by_persona": covered_by_persona,
        "covered_by_scenario": covered_by_scenario,
        "coverage_layer": coverage_layer,
        "memory_topics": sorted(memory_topics),
        "persona_topics": sorted(persona_topics),
        "scenario_topics": sorted(scenario_topics),
        "covered_topics": sorted(memory_topics.intersection(stable_topics)),
    }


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
    # 先按 query 相关度排序，再做聚类，避免后续“每簇只取少量代表”时把高相关
    # 的 atom 排到后面。
    ordered = sorted(memories, key=lambda memory: _topic_priority(memory, query), reverse=True)
    clusters = _cluster_memories(ordered)
    # 每个主题簇先挑代表，再统一进入预算裁剪，这样既保留多样性，也不至于被
    # 某一个高频主题完全挤占注入位。
    cluster_candidates = [memory for cluster in clusters for memory in _pick_cluster_memories(cluster)]

    trimmed: list[Memory] = []
    topic_counts: dict[str, int] = defaultdict(int)
    for memory in cluster_candidates:
        # persona/scenario 已覆盖时直接跳过，避免 L1 与稳定层重复表述同一事实。
        if _is_topic_covered_by_stable_layers(memory, persona_text, scenario_text):
            continue
        # 主题预算同样使用正文 + scene_hint + scene_reason，避免同一 L2 场景下的
        # 多条 atom 只因正文措辞不同而绕过裁剪。
        topics = _memory_layer_topics(memory) or {f"memory:{memory.id}"}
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


def _pick_scenarios_by_scene_hint(
    memories: list[Memory],
    scenarios: list[Scenario],
    max_items: int = 2,
) -> list[Scenario]:
    """用 L1 的 scene_hint 反向补选 L2 场景。

    向量/关键词命中 memory 后，memory 里的 scene_hint 是 L1 阶段提前给 L2
    的主题线索。这里用它去匹配已有 scenario，避免“命中了原子记忆，却没有
    带出对应场景块”的断链问题。
    """
    if not memories or not scenarios:
        return []

    hints = [(getattr(memory, "scene_hint", None) or "").strip() for memory in memories]
    hints = [hint for hint in hints if hint]
    if not hints:
        return []

    matched: list[Scenario] = []
    for scenario in scenarios:
        # L2 场景匹配同时看标题、摘要和类型，尽量兼容短标题、长摘要、分类名
        # 三种不同建模风格。
        scenario_text = " ".join(
            [
                str(getattr(scenario, "title", "") or ""),
                str(getattr(scenario, "summary", "") or ""),
                str(getattr(scenario, "scenario_type", "") or ""),
            ]
        ).lower()
        scenario_topics = extract_memory_topics(scenario_text)
        for hint in hints:
            normalized_hint = hint.lower()
            hint_topics = extract_memory_topics(normalized_hint)
            # 先做直接包含判断，覆盖“同一句话只是长度不同”的轻量命中；再退化
            # 到 topic 交集，兼容 scene_hint 与场景摘要措辞不完全一致的情况。
            if normalized_hint and (normalized_hint in scenario_text or scenario_text in normalized_hint):
                matched.append(scenario)
                break
            if hint_topics and scenario_topics and hint_topics.intersection(scenario_topics):
                matched.append(scenario)
                break

    unique: list[Scenario] = []
    seen_ids: set[int] = set()
    for scenario in matched:
        if scenario.id in seen_ids:
            continue
        seen_ids.add(scenario.id)
        unique.append(scenario)
        if len(unique) >= max_items:
            break
    return unique


def build_scene_hint_bridge_summary(
    *,
    memories: list[Memory],
    matched_scenarios: list[Scenario],
    scenario_pool_count: int,
) -> dict[str, Any]:
    """解释 L1 scene_hint 如何把本轮 recall 桥接到 L2 scenario。

    Tencent 风格的 L1 atom 会提前带场景线索。我们这里不仅要“用它补出
    scenario”，还要把桥接过程写进 trace：哪些 memory 带了 hint、命中了
    哪些 scenario、没命中时下一步该检查 L1 还是 L2。
    """
    hint_rows: list[dict[str, Any]] = []
    seen_hints: set[str] = set()
    for memory in memories:
        hint = (getattr(memory, "scene_hint", None) or "").strip()
        if not hint:
            continue
        seen_hints.add(hint)
        hint_rows.append(
            {
                "memory_id": getattr(memory, "id", None),
                "scene_hint": hint,
                "scene_reason": getattr(memory, "scene_reason", None),
                "content_preview": str(getattr(memory, "content", "") or "")[:80],
            }
        )

    bridged_scenarios = [
        {
            "scenario_id": getattr(scenario, "id", None),
            "title": getattr(scenario, "title", None),
            "scenario_type": getattr(scenario, "scenario_type", None),
            "source_memory_ids": getattr(scenario, "source_memory_ids", None) or [],
        }
        for scenario in matched_scenarios
    ]

    if not memories:
        status = "no_memory_candidates"
        next_action = "check_memory_lane_or_query_route"
    elif not hint_rows:
        status = "no_scene_hint"
        next_action = "improve_l1_extraction_scene_hint_coverage"
    elif bridged_scenarios:
        status = "bridged"
        next_action = "use_bridged_scenario_before_injecting_more_l1"
    elif scenario_pool_count <= 0:
        status = "no_scenario_pool"
        next_action = "build_l2_scenarios_from_scene_hints"
    else:
        status = "no_matching_scenario"
        next_action = "check_l2_scene_titles_or_merge_similar_scene_blocks"

    return {
        "status": status,
        "next_action": next_action,
        "scene_hint_count": len(seen_hints),
        "memory_count_with_scene_hint": len(hint_rows),
        "scenario_pool_count": scenario_pool_count,
        "bridged_scenario_count": len(bridged_scenarios),
        "scene_hints": sorted(seen_hints),
        "memory_hints": hint_rows,
        "bridged_scenarios": bridged_scenarios,
        "bridged_scenario_ids": [item["scenario_id"] for item in bridged_scenarios if item.get("scenario_id") is not None],
    }


def _merge_scenario_candidates(*groups: list[Scenario], max_items: int = 2) -> list[Scenario]:
    """合并多路 scenario 候选，保持前序来源优先且按 id 去重。"""
    merged: list[Scenario] = []
    seen_ids: set[int] = set()
    for group in groups:
        for scenario in group:
            if scenario.id in seen_ids:
                continue
            seen_ids.add(scenario.id)
            merged.append(scenario)
            if len(merged) >= max_items:
                return merged
    return merged


def _collect_topics(*texts: str) -> list[str]:
    """从多段文本里抽出主题词，供覆盖分析和调试展示。"""
    topics: set[str] = set()
    for text in texts:
        topics.update(extract_memory_topics(text))
    return sorted(topic for topic in topics if topic)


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


def _extract_chunk_keys(hits: list[VectorSearchHit]) -> list[str]:
    """把 raw chunk 命中转换成稳定 key，便于裁剪对比。"""
    keys: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        if hit.doc_type != "conversation_chunk":
            continue
        key = f"{hit.sql_id}:{hit.chunk_index}"
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
    return keys


# ---------------------------------------------------------------------------
# L0 回表视图：把 summary/raw chunk 命中还原成可注入、可解释的证据块
# ---------------------------------------------------------------------------


def _event_role_label(event: MemoryEvent) -> str:
    """把事件类型映射成注入时更自然的角色。"""
    if event.event_type == "user_message":
        return "user"
    if event.event_type == "assistant_message":
        return "assistant"
    return event.source or event.actor or "event"


def _attachment_ref_map(
    event_ids: list[int],
    attachments_by_event_id: dict[int, list[Any]],
) -> dict[int, list[dict[str, Any]]]:
    """把附件 ORM 对象整理成更稳定的引用结构。"""
    result: dict[int, list[dict[str, Any]]] = {}
    for event_id in event_ids:
        refs: list[dict[str, Any]] = []
        for attachment in attachments_by_event_id.get(event_id, []):
            refs.append(
                {
                    "attachment_id": attachment.attachment_id,
                    "file_name": attachment.file_name,
                    "file_ext": attachment.file_ext,
                    "mime_type": attachment.mime_type,
                    "file_size": attachment.file_size,
                    "storage_path": attachment.storage_path,
                    "content_hash": attachment.content_hash,
                    "attachment_type": attachment.attachment_type,
                }
            )
        result[event_id] = refs
    return result


def _build_summary_views(
    events: list[MemoryEvent],
    summary_chunks_by_event_id: dict[int, list[EventChunk]],
    attachment_refs_by_event_id: dict[int, list[dict[str, Any]]],
) -> list[SimpleNamespace]:
    """把摘要命中事件整理成页面与 prompt 共用的轻视图。

    这里展示的是“派生摘要表示”，但会继续保留 event_id 和附件引用，
    让页面能解释：这段摘要到底来自哪条原始事件。
    """
    views: list[SimpleNamespace] = []
    for event in events:
        chunk_rows = summary_chunks_by_event_id.get(event.id, [])
        # 优先使用已切块摘要，确保注入文本与向量索引看到的摘要内容一致；只有在
        # 没有摘要 chunk 时才退回事件表上的 summary_text。
        summary_text = "\n".join(chunk.content for chunk in chunk_rows).strip() or (event.summary_text or "").strip()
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
                attachment_refs=attachment_refs_by_event_id.get(event.id, []),
            )
        )
    return views


def _build_raw_chunk_views(
    events: list[MemoryEvent],
    raw_hits: list[VectorSearchHit],
    raw_chunks_by_event_id: dict[int, list[EventChunk]],
    attachment_refs_by_event_id: dict[int, list[dict[str, Any]]],
) -> list[SimpleNamespace]:
    """把原文 chunk 命中整理成证据视图，避免把整段长文重新塞回模型。

    这一步属于“原文补证据”链路：主召回仍然优先摘要，原文 chunk 只在需要时
    回补少量事实片段，并把附件引用一并带上。
    """
    hit_map = {(hit.sql_id, hit.chunk_index): hit for hit in raw_hits if hit.doc_type == "conversation_chunk"}
    views: list[SimpleNamespace] = []
    for event in events:
        candidate_hits = [hit for key, hit in hit_map.items() if key[0] == event.id]
        chunk_rows = raw_chunks_by_event_id.get(event.id, [])
        # 某些 fallback 路径没有精确 chunk 命中，此时退回事件下的原文块集合，
        # 但仍只构造一个“从 chunk 0 开始”的轻视图，避免把整段长文本全量塞回去。
        if not candidate_hits and chunk_rows:
            candidate_hits = [SimpleNamespace(sql_id=event.id, chunk_index=0, doc_type="conversation_chunk")]
        if not candidate_hits:
            continue
        for hit in sorted(candidate_hits, key=lambda item: item.chunk_index):
            matched_index = hit.chunk_index
            # 命中原文 chunk 时顺带拼接前后各一个块，兼顾局部上下文，减少单个句子
            # 证据不足的问题。
            chunk_text = "\n".join(
                row.content
                for row in chunk_rows
                if max(0, matched_index - 1) <= row.chunk_index <= matched_index + 1
            ).strip()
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
                    attachment_refs=attachment_refs_by_event_id.get(event.id, []),
                )
            )
    return views[:4]


async def _build_l0_recall_views(
    session: AsyncSession,
    *,
    summary_events: list[MemoryEvent],
    raw_events: list[MemoryEvent],
    chunk_hits: list[VectorSearchHit],
) -> tuple[list[SimpleNamespace], list[SimpleNamespace]]:
    """把 L0 真源事件回表成 recall 可用的摘要视图和原文证据视图。

    执行步骤：
    1. 收集摘要命中和原文 chunk 命中的 event id。
    2. 回表读取附件引用，保证“消息带附件”在 recall trace 中仍可解释。
    3. 回表读取已持久化的 summary/raw chunk，避免主流程临时切块。
    4. 生成两类轻视图：摘要优先注入，原文 chunk 只做证据补充。
    """
    all_event_ids = [event.id for event in summary_events + raw_events]
    attachments_by_event_id = await list_attachments_by_event_ids(session, all_event_ids)
    attachment_refs_by_event_id = _attachment_ref_map(all_event_ids, attachments_by_event_id)

    summary_chunk_rows = await get_event_chunks(
        session,
        event_ids=[event.id for event in summary_events],
        chunk_type="summary",
    )
    raw_chunk_rows = await get_event_chunks(
        session,
        event_ids=[event.id for event in raw_events],
        chunk_type="raw",
    )

    summary_chunks_by_event_id: dict[int, list[EventChunk]] = defaultdict(list)
    for row in summary_chunk_rows:
        summary_chunks_by_event_id[row.event_id].append(row)
    raw_chunks_by_event_id: dict[int, list[EventChunk]] = defaultdict(list)
    for row in raw_chunk_rows:
        raw_chunks_by_event_id[row.event_id].append(row)

    summary_views = _build_summary_views(summary_events, summary_chunks_by_event_id, attachment_refs_by_event_id)
    raw_chunk_views = _build_raw_chunk_views(raw_events, chunk_hits, raw_chunks_by_event_id, attachment_refs_by_event_id)
    return summary_views, raw_chunk_views


def _prune_raw_chunk_views(
    raw_chunk_views: list[SimpleNamespace],
    *,
    need_evidence: bool,
    max_items: int,
) -> tuple[list[SimpleNamespace], list[str]]:
    """按证据需求裁剪原文片段。"""
    if not raw_chunk_views:
        return [], []
    # 非证据型问题也保留至多 1 条原文片段，方便 trace 展示“可向下钻取”，但不让
    # 原文证据挤掉 persona/scenario/L1 这些更高层的注入空间。
    allowed = max_items if need_evidence else min(max_items, 1)
    selected = raw_chunk_views[:allowed]
    selected_keys = {
        f"{getattr(item, 'id', 'unknown')}:{getattr(item, 'chunk_index', 0)}"
        for item in selected
    }
    dropped = []
    for item in raw_chunk_views[allowed:]:
        dropped.append(f"{getattr(item, 'id', 'unknown')}:{getattr(item, 'chunk_index', 0)}")
    return selected, dropped


def _build_dropped_memory_reasons(
    original_memories: list[Memory],
    selected_memories: list[Memory],
    *,
    persona_text: str,
    scenario_text: str,
) -> list[dict[str, Any]]:
    """解释 L1 为什么没有进入最终注入。

    Tencent 风格的 recall trace 重点不是只列出“裁掉了谁”，还要解释裁剪原因。
    这里先做可稳定测试的轻量原因：稳定层已覆盖，或被主题/预算裁剪。
    """
    selected_ids = {memory.id for memory in selected_memories}
    reasons: list[dict[str, Any]] = []
    for memory in original_memories:
        if memory.id in selected_ids:
            continue
        stable_coverage = _memory_stable_layer_coverage(memory, persona_text, scenario_text)
        # 优先把“被高层吸收”与“被预算裁掉”区分开，trace 才能解释是 recall 不足，
        # 还是系统主动减少冗余。
        if stable_coverage["covered_by_stable_layers"]:
            reason = "covered_by_persona_or_scenario"
        else:
            reason = "trimmed_by_topic_or_budget"
        memory_topics = sorted(_memory_layer_topics(memory))
        reasons.append(
            {
                "memory_id": memory.id,
                "reason": reason,
                "memory_type": getattr(memory, "memory_type", ""),
                "scene_hint": getattr(memory, "scene_hint", None),
                "topics": memory_topics,
                "stable_coverage": stable_coverage,
                "coverage_layer": stable_coverage.get("coverage_layer"),
                "content_preview": str(getattr(memory, "content", ""))[:160],
            }
        )
    return reasons


def _aggregate_memory_trim_drops(drop_reasons: list[dict[str, Any]]) -> SimpleNamespace:
    """聚合被裁掉的 L1 atom：按原因、覆盖层、主题和 scene_hint 统计。"""
    dropped_by_reason: dict[str, list[int]] = defaultdict(list)
    dropped_by_coverage_layer: dict[str, list[int]] = defaultdict(list)
    dropped_scene_hints: set[str] = set()
    dropped_topics: set[str] = set()
    for item in drop_reasons:
        reason = str(item.get("reason") or "unknown")
        memory_id = item.get("memory_id")
        if isinstance(memory_id, int):
            dropped_by_reason[reason].append(memory_id)
            # 只有“被稳定层覆盖”这一路才有 coverage_layer 的分析价值，预算裁剪则
            # 继续归在 topic/budget 维度里即可。
            if reason == "covered_by_persona_or_scenario":
                dropped_by_coverage_layer[str(item.get("coverage_layer") or "none")].append(memory_id)
        scene_hint = item.get("scene_hint")
        if isinstance(scene_hint, str) and scene_hint.strip():
            dropped_scene_hints.add(scene_hint.strip())
        topics = item.get("topics")
        if isinstance(topics, list):
            dropped_topics.update(str(topic) for topic in topics if topic)
    return SimpleNamespace(
        dropped_by_reason=dropped_by_reason,
        dropped_by_coverage_layer=dropped_by_coverage_layer,
        dropped_scene_hints=dropped_scene_hints,
        dropped_topics=dropped_topics,
    )


def _memory_trim_status(*, original_count: int, covered_count: int, topic_budget_count: int) -> tuple[str, str]:
    """把 L1 裁剪统计翻译成 trace 可读状态和建议。"""
    if not original_count:
        return "no_l1_candidates", "no_memory_layer_needed"
    if covered_count and not topic_budget_count:
        return "stable_layers_covered_l1", "trust_persona_scenario_and_drill_down_only_if_needed"
    if topic_budget_count and not covered_count:
        return "topic_budget_trimmed_l1", "inspect_dropped_memory_topics_if_answer_lacks_detail"
    if covered_count and topic_budget_count:
        return "mixed_trimmed_l1", "check_stable_coverage_first_then_topic_budget"
    return "no_l1_trim", "selected_l1_can_be_injected"


def _build_memory_trim_policy_summary(
    original_memories: list[Memory],
    selected_memories: list[Memory],
    *,
    drop_reasons: list[dict[str, Any]],
    persona_text: str,
    scenario_text: str,
) -> dict[str, Any]:
    """汇总 L1 裁剪策略，专门解释“为什么少注入 L1”。

    Tencent 风格 recall 是高层先注入、底层按需下钻。这里把稳定层覆盖、
    主题预算裁剪、最终保留的 L1 都整理成一个白盒摘要，方便 Demo 和
    `recall_trace.md` 直接回答：哪些 atom 被 persona/scenario 吸收了。
    """

    selected_ids = [memory.id for memory in selected_memories]
    drop_stats = _aggregate_memory_trim_drops(drop_reasons)
    dropped_by_reason = drop_stats.dropped_by_reason
    dropped_by_coverage_layer = drop_stats.dropped_by_coverage_layer
    covered_count = len(dropped_by_reason.get("covered_by_persona_or_scenario", []))
    topic_budget_count = len(dropped_by_reason.get("trimmed_by_topic_or_budget", []))
    status, next_action = _memory_trim_status(
        original_count=len(original_memories),
        covered_count=covered_count,
        topic_budget_count=topic_budget_count,
    )

    # stable_topics 直接从 persona + scenario 提取，作为“高层当前已经稳定表达了
    # 哪些主题”的白盒证据，便于和 dropped_topics 做对照。
    stable_topics = sorted(extract_memory_topics(f"{persona_text}\n{scenario_text}"))
    return {
        "status": status,
        "next_action": next_action,
        "candidate_memory_count": len(original_memories),
        "selected_memory_count": len(selected_memories),
        "dropped_memory_count": len(drop_reasons),
        "covered_by_stable_count": covered_count,
        "topic_or_budget_trimmed_count": topic_budget_count,
        "selected_memory_ids": selected_ids,
        "dropped_by_reason": {reason: ids for reason, ids in sorted(dropped_by_reason.items())},
        "dropped_by_coverage_layer": {
            layer: ids for layer, ids in sorted(dropped_by_coverage_layer.items())
        },
        "covered_by_persona_count": len(dropped_by_coverage_layer.get("persona", []))
        + len(dropped_by_coverage_layer.get("persona_and_scenario", [])),
        "covered_by_scenario_count": len(dropped_by_coverage_layer.get("scenario", []))
        + len(dropped_by_coverage_layer.get("persona_and_scenario", [])),
        "covered_by_combined_stable_layers_count": len(dropped_by_coverage_layer.get("combined_stable_layers", [])),
        "stable_topics": stable_topics,
        "dropped_topics": sorted(drop_stats.dropped_topics),
        "dropped_scene_hints": sorted(drop_stats.dropped_scene_hints),
    }


def _build_dropped_summary_reasons(summary_event_ids: list[int], summary_views: list[SimpleNamespace]) -> list[dict[str, Any]]:
    """解释摘要 lane 中哪些事件没有进入注入。"""
    selected_ids = {int(getattr(view, "id", 0)) for view in summary_views}
    # 这里不再细分“没有 chunk”还是“summary_text 为空”，统一按摘要不可用处理，
    # 保持 trace 稳定，详细原因再去查事件/切块明细。
    return [
        {
            "event_id": event_id,
            "reason": "empty_summary_text_or_missing_summary_chunk",
        }
        for event_id in summary_event_ids
        if event_id not in selected_ids
    ]


def _build_dropped_raw_chunk_reasons(dropped_raw_chunk_keys: list[str], *, need_evidence: bool) -> list[dict[str, Any]]:
    """解释原文 chunk 为什么被裁掉。"""
    # 用户问事实细节时，裁剪原因更偏预算限制；普通问题则明确告诉前端/trace：
    # 系统是主动最小化原文证据注入，而不是没有命中。
    reason = "raw_evidence_budget_limit" if need_evidence else "raw_chunk_minimized_because_query_does_not_need_evidence"
    return [{"chunk_key": key, "reason": reason} for key in dropped_raw_chunk_keys]


# ---------------------------------------------------------------------------
# Recall 质量和 trace 摘要：解释路由、命中、裁剪和下钻原因
# ---------------------------------------------------------------------------


def _assess_recall_quality(
    *,
    persona_text: str,
    scenario_text: str,
    memory_count: int,
    summary_count: int,
    raw_count: int,
) -> RecallQuality:
    """根据最终可注入结果评估 recall 强弱。"""
    score = 0
    if persona_text.strip():
        score += 2
    if scenario_text.strip():
        score += 2
    score += min(memory_count, 2)
    score += min(summary_count, 2)
    score += 1 if raw_count > 0 else 0
    if score >= 5:
        return "strong"
    if score >= 3:
        return "medium"
    if score >= 1:
        return "weak"
    return "empty"


def _hit_to_dict(hit: VectorSearchHit, *, lane: str | None = None) -> dict[str, Any]:
    """把召回命中转成 trace/debug 可读字典。

    `score` 是兼容旧页面的统一分数字段；`vector_score / keyword_score /
    rrf_score / fallback_score` 是给诊断看的 lane 专用字段。这样用户能清楚
    分辨：这条命中是向量相似度高、关键词命中高，还是 RRF 融合后排上来的。
    """
    score = round(hit.score, 6)
    data = {
        "doc_type": hit.doc_type,
        "sql_id": hit.sql_id,
        # 单元测试或兼容路径里可能传入 SimpleNamespace，旧命中对象不一定带 event_id。
        "event_id": getattr(hit, "event_id", None),
        "user_id": hit.user_id,
        "session_id": hit.session_id,
        "chunk_index": hit.chunk_index,
        "role": hit.role,
        "score": score,
        "content_hash": hit.content_hash,
    }
    if lane == "vector":
        data["vector_score"] = score
    elif lane == "keyword":
        data["keyword_score"] = score
    elif lane == "fused":
        data["rrf_score"] = score
    elif lane == "fallback":
        data["fallback_score"] = score
    return data


def _fallback_hits_from_events(events: list[MemoryEvent], *, doc_type: str) -> list[VectorSearchHit]:
    """把最近事件兜底结果转换成 trace 可读的命中对象。

    fallback 不是向量命中，也不是关键词命中，但它仍然是 recall 决策的一部分。
    显式记录这批命中，页面和 trace 才能回答“正常召回失败后，系统到底拿了
    哪些最近事件来兜底”。
    """
    hits: list[VectorSearchHit] = []
    seen_ids: set[int] = set()
    for event in events:
        if event.id in seen_ids:
            continue
        seen_ids.add(event.id)
        hits.append(
                VectorSearchHit(
                    doc_type=doc_type,
                    sql_id=event.id,
                    event_id=event.event_id,
                    user_id=getattr(event, "user_id", ""),
                    session_id=getattr(event, "session_id", None),
                chunk_index=0,
                role=_event_role_label(event),
                score=0.0,
                content_hash=f"fallback:{doc_type}:{event.id}",
            )
        )
    return hits


def build_recall_decision_summary(
    *,
    plan: RecallPlan,
    strategy: str,
    vector_hits: list[VectorSearchHit],
    keyword_hits: list[VectorSearchHit],
    fused_hits: list[VectorSearchHit],
    fallback_hits: list[VectorSearchHit] | None = None,
    fallback_reasons: list[str] | None = None,
    used_fallback: bool,
    recall_quality: RecallQuality | str | None = None,
) -> dict[str, Any]:
    """生成本轮 recall 路由决策摘要。

    TencentDB-Agent-Memory 的 recall 不是“搜几条文本”，而是先决定路线、
    再决定是否下钻证据。这里把这次路线、各层预算、每条 lane 命中量和
    fallback 状态写进 trace，方便排查“为什么模型拿到了这些上下文”。
    """
    lane_counts = {
        "vector": len(vector_hits),
        "keyword": len(keyword_hits),
        "fused": len(fused_hits),
    }
    doc_type_counts: dict[str, int] = {}
    for hit in fused_hits:
        doc_type_counts[hit.doc_type] = doc_type_counts.get(hit.doc_type, 0) + 1
    fallback_doc_type_counts: dict[str, int] = {}
    for hit in fallback_hits or []:
        fallback_doc_type_counts[hit.doc_type] = fallback_doc_type_counts.get(hit.doc_type, 0) + 1

    drill_down_reason = "route_requires_raw_evidence" if plan.need_evidence else "high_level_first"
    if not plan.use_raw_chunk:
        drill_down_reason = "raw_chunk_disabled_by_route_budget"
    elif used_fallback and fallback_reasons and "evidence_route_missing_raw_chunk" in fallback_reasons:
        drill_down_reason = "evidence_route_filled_from_recent_events"
    elif used_fallback:
        drill_down_reason = "fallback_recent_events"

    return {
        "strategy": strategy,
        "route": plan.route,
        "recall_quality": str(recall_quality or ""),
        "route_scores": dict(plan.route_scores or {}),
        "route_matches": dict(plan.route_matches or {}),
        "use_layers": {
            "persona": plan.use_persona,
            "scenario": plan.use_scenario,
            "memory": plan.use_memory,
            "summary": plan.use_summary,
            "raw_chunk": plan.use_raw_chunk,
        },
        "limit_by_type": dict(plan.limit_by_type),
        "lane_counts": lane_counts,
        "fused_doc_type_counts": dict(sorted(doc_type_counts.items())),
        "fallback_count": len(fallback_hits or []),
        "fallback_doc_type_counts": dict(sorted(fallback_doc_type_counts.items())),
        "fallback_reasons": list(fallback_reasons or []),
        "need_evidence": plan.need_evidence,
        "drill_down_reason": drill_down_reason,
        "used_fallback": used_fallback,
    }


def build_context_budget_summary(
    selected_context: dict[str, str],
    *,
    model_input: str,
    max_chars: int | None = None,
    trim_actions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """统计本轮最终上下文预算花在哪些层。

    TencentDB-Agent-Memory 的 recall/offload 思路很强调 token-aware：高层先注入，
    原文只下钻。这里先用字符数做轻量预算近似，记录 persona/scenario/L1/
    summary/raw/task 各层占比，方便 Demo 和 trace 判断是不是某一层挤爆上下文。
    """
    total_chars = len(model_input or "")
    layers: dict[str, dict[str, Any]] = {}
    budget_limit = max_chars if max_chars is not None else total_chars
    for layer_name, context_key in CONTEXT_LAYER_KEYS.items():
        text = selected_context.get(context_key, "") or ""
        char_count = len(text)
        layer_budget = int(max(0, budget_limit) * CONTEXT_LAYER_BUDGET_RATIOS.get(layer_name, 0))
        layers[layer_name] = {
            "chars": char_count,
            "ratio": round(char_count / max(1, total_chars), 4),
            "enabled": bool(text.strip()),
            "budget_chars": layer_budget,
            "over_budget_chars": max(0, char_count - layer_budget) if layer_budget else 0,
        }
    sorted_layers = sorted(layers.items(), key=lambda item: item[1]["chars"], reverse=True)
    return {
        "total_model_input_chars": total_chars,
        "budget_limit_chars": max_chars,
        "budget_ratios": CONTEXT_LAYER_BUDGET_RATIOS,
        "layers": layers,
        "largest_layer": sorted_layers[0][0] if sorted_layers and sorted_layers[0][1]["chars"] > 0 else None,
        "high_level_chars": layers["persona"]["chars"] + layers["scenario"]["chars"] + layers["memory"]["chars"],
        "evidence_chars": layers["summary"]["chars"] + layers["raw_chunk"]["chars"] + layers["task_context"]["chars"],
        "trim_actions": trim_actions or [],
    }


def build_layer_policy_summary(
    *,
    decision_summary: dict[str, Any],
    context_budget_summary: dict[str, Any],
) -> dict[str, Any]:
    """判断本轮 recall 是否符合“高层先注入、证据再下钻”的策略。

    TencentDB-Agent-Memory 的重点不是把所有命中都塞进上下文，而是先给
    persona/scenario 这类稳定高层，再在需要证据时下钻 summary/raw chunk。
    这个摘要给 Demo 和 trace 一个一眼可读的状态灯，避免用户只能看裸 JSON。
    """
    layers = context_budget_summary.get("layers") if isinstance(context_budget_summary.get("layers"), dict) else {}
    persona_enabled = bool((layers.get("persona") or {}).get("enabled"))
    scenario_enabled = bool((layers.get("scenario") or {}).get("enabled"))
    memory_enabled = bool((layers.get("memory") or {}).get("enabled"))
    summary_enabled = bool((layers.get("summary") or {}).get("enabled"))
    raw_chunk_enabled = bool((layers.get("raw_chunk") or {}).get("enabled"))
    task_context_enabled = bool((layers.get("task_context") or {}).get("enabled"))
    high_level_present = persona_enabled or scenario_enabled or memory_enabled
    evidence_present = summary_enabled or raw_chunk_enabled or task_context_enabled
    need_evidence = bool(decision_summary.get("need_evidence"))
    used_fallback = bool(decision_summary.get("used_fallback"))
    drill_down_reason = str(decision_summary.get("drill_down_reason") or "")

    if need_evidence and raw_chunk_enabled:
        status = "drilldown_ready"
        next_action = "answer_with_evidence_and_keep_raw_chunk_refs"
    elif need_evidence and evidence_present:
        status = "summary_evidence_only"
        next_action = "answer_with_summary_and_offer_raw_drilldown"
    elif need_evidence:
        status = "missing_evidence"
        next_action = "fallback_or_ask_for_more_source_context"
    elif high_level_present and not raw_chunk_enabled:
        status = "high_level_first"
        next_action = "answer_from_persona_scenario_memory"
    elif high_level_present and raw_chunk_enabled:
        status = "high_level_with_supporting_raw"
        next_action = "consider_trimming_raw_chunk_if_redundant"
    elif evidence_present:
        status = "low_level_only"
        next_action = "consider_building_l1_l2_from_evidence"
    else:
        status = "empty"
        next_action = "capture_more_context_or_check_recall_index"

    return {
        "status": status,
        "next_action": next_action,
        "high_level_present": high_level_present,
        "evidence_present": evidence_present,
        "need_evidence": need_evidence,
        "used_fallback": used_fallback,
        "drill_down_reason": drill_down_reason,
        "enabled_layers": [
            layer_name
            for layer_name, enabled in {
                "persona": persona_enabled,
                "scenario": scenario_enabled,
                "memory": memory_enabled,
                "summary": summary_enabled,
                "raw_chunk": raw_chunk_enabled,
                "task_context": task_context_enabled,
            }.items()
            if enabled
        ],
    }


_CONTEXT_KEY_BY_RECALL_LAYER = {
    "persona": "persona_context_text",
    "scenario": "scenario_context_text",
    "memory": "memory_context_text",
    "summary": "summary_context_text",
    "raw_chunk": "raw_chunk_context_text",
    "task_context": "task_context_text",
}


def _is_recall_layer_enabled(name: str, *, layers: dict[str, Any], selected_context: dict[str, Any]) -> bool:
    """判断某层是否真的进入模型上下文，优先使用预算器结果，缺失时回退到文本检查。"""
    info = layers.get(name)
    if isinstance(info, dict):
        return bool(info.get("enabled"))
    context_key = _CONTEXT_KEY_BY_RECALL_LAYER.get(name, "")
    return bool(str(selected_context.get(context_key, "")).strip())


def _collect_recall_selected_ids(trace: dict[str, Any]) -> dict[str, list[Any]]:
    """收集本轮真正参与注入或证据下钻的对象 id，用于页面解释和 projection。"""
    selected_ids = {
        "persona": list(trace.get("selected_persona_ids") or []),
        "scenario": list(trace.get("selected_scenario_ids") or []),
        "memory": list(trace.get("selected_memory_ids") or []),
        "summary_event": list(trace.get("selected_summary_event_ids") or []),
        "raw_event": list(trace.get("selected_raw_event_ids") or []),
        "attachment": list(trace.get("selected_attachment_ids") or []),
    }
    return selected_ids


def _classify_recall_layers(*, layers: dict[str, Any], selected_context: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """把注入层拆成稳定层和证据层，保持 L3/L2 优先、L0 下钻的语义清楚。"""
    enabled_layers = [
        name
        for name in ["persona", "scenario", "memory", "summary", "raw_chunk", "task_context"]
        if _is_recall_layer_enabled(name, layers=layers, selected_context=selected_context)
    ]
    stable_layers = [
        name
        for name in ["persona", "scenario"]
        if _is_recall_layer_enabled(name, layers=layers, selected_context=selected_context)
    ]
    evidence_layers = [
        name
        for name in ["summary", "raw_chunk", "task_context"]
        if _is_recall_layer_enabled(name, layers=layers, selected_context=selected_context)
    ]
    return enabled_layers, stable_layers, evidence_layers


def _derive_l1_injection_role(*, memory_count: int, stable_first: bool, stable_covered_count: int) -> tuple[bool, str]:
    """说明 L1 本轮是补充层还是临时主语义层，避免未成熟 recall 被误读。"""
    # L1 只有在 persona/scenario 已经先行注入时才算“补充层”。
    # 如果本轮没有高层稳定记忆，L1 是临时主语义层，不能在 trace 里伪装成 Tencent 风格的高层优先。
    l1_as_supplement = memory_count <= 3 and stable_first
    if memory_count <= 0:
        l1_role = "none"
    elif stable_first and stable_covered_count > 0:
        l1_role = "supplement_after_stable_coverage"
    elif stable_first:
        l1_role = "supplement_after_stable_layers"
    else:
        l1_role = "primary_until_l2_l3_ready"
    return l1_as_supplement, l1_role


def _derive_layer_injection_status(
    *,
    enabled_layers: list[str],
    stable_first: bool,
    evidence_layers: list[str],
    raw_as_evidence_only: bool,
    memory_count: int,
    duplicate_risk: bool,
) -> tuple[str, str]:
    """根据最终注入层组合，给出页面可读的状态和下一步建议。"""
    if not enabled_layers:
        status = "empty"
        next_action = "capture_more_context_or_check_recall_index"
    elif stable_first and evidence_layers and raw_as_evidence_only:
        status = "stable_with_evidence_drilldown"
        next_action = "answer_from_stable_layers_and_use_evidence_refs_only_when_needed"
    elif stable_first and not evidence_layers:
        status = "stable_only"
        next_action = "answer_from_persona_and_scenarios"
    elif not stable_first and memory_count:
        status = "l1_only"
        next_action = "consider_building_l2_l3_for_recurring_topics"
    elif evidence_layers:
        status = "evidence_only"
        next_action = "answer_carefully_and_consider_distilling_l1"
    else:
        status = "mixed"
        next_action = "inspect_selected_layers_before_answering"

    if duplicate_risk:
        status = "possible_duplicate_l1_injection"
        next_action = "check_if_persona_or_scenario_should_cover_selected_l1"
    return status, next_action


def build_layer_injection_summary(
    *,
    trace: dict[str, Any],
    context_budget_summary: dict[str, Any],
    layer_policy_summary: dict[str, Any],
    memory_trim_policy_summary: dict[str, Any],
) -> dict[str, Any]:
    """汇总最终真正注入模型的层级结构。

    执行步骤：
    1. 读取 recall trace 中最终选中的上下文和对象 id。
    2. 按 L3/L2 稳定层、L1 补充层、L0 证据层分类。
    3. 判断 L1 是否只是补充，以及 raw chunk 是否只是证据下钻。
    4. 输出页面和 projection 可读的状态、风险和下一步建议。
    """

    selected_context = trace.get("selected_context") if isinstance(trace.get("selected_context"), dict) else {}
    layers = context_budget_summary.get("layers") if isinstance(context_budget_summary.get("layers"), dict) else {}
    selected_ids = _collect_recall_selected_ids(trace)
    selected_counts = {name: len(ids) for name, ids in selected_ids.items()}
    enabled_layers, stable_layers, evidence_layers = _classify_recall_layers(
        layers=layers,
        selected_context=selected_context,
    )
    memory_count = selected_counts["memory"]
    raw_count = selected_counts["raw_event"]
    stable_covered_count = int(memory_trim_policy_summary.get("covered_by_stable_count") or 0)

    stable_first = bool(stable_layers)
    l1_as_supplement, l1_role = _derive_l1_injection_role(
        memory_count=memory_count,
        stable_first=stable_first,
        stable_covered_count=stable_covered_count,
    )
    raw_as_evidence_only = raw_count <= 1 or bool(layer_policy_summary.get("need_evidence"))
    duplicate_risk = bool(
        stable_first
        and memory_count > 0
        and stable_covered_count == 0
        and memory_trim_policy_summary.get("status") not in {"stable_layers_covered_l1", "mixed_trimmed_l1"}
    )
    status, next_action = _derive_layer_injection_status(
        enabled_layers=enabled_layers,
        stable_first=stable_first,
        evidence_layers=evidence_layers,
        raw_as_evidence_only=raw_as_evidence_only,
        memory_count=memory_count,
        duplicate_risk=duplicate_risk,
    )

    return {
        "status": status,
        "next_action": next_action,
        "enabled_layers": enabled_layers,
        "stable_layers": stable_layers,
        "evidence_layers": evidence_layers,
        "selected_counts": selected_counts,
        "selected_ids": selected_ids,
        "stable_first": stable_first,
        "l1_as_supplement": l1_as_supplement,
        "l1_role": l1_role,
        "high_level_covers_l1": stable_covered_count > 0,
        "raw_as_evidence_only": raw_as_evidence_only,
        "duplicate_l1_injection_risk": duplicate_risk,
        "stable_covered_l1_count": stable_covered_count,
        "memory_trim_status": memory_trim_policy_summary.get("status"),
        "layer_policy_status": layer_policy_summary.get("status"),
    }


def _trim_context_text(text: str, max_chars: int) -> tuple[str, int]:
    """按字符预算裁剪单个上下文块，并尽量保留块标题。

    这里不做 token 级精算，先用字符数近似。裁剪时优先保留标题和前段高价值信息，
    让模型仍能知道这块内容属于哪一层，而不是得到一段没来源的残片。
    """
    if not text or len(text) <= max_chars:
        return text, 0
    if max_chars <= 0:
        return "", len(text)

    marker = "\n...[已按上下文预算裁剪]"
    if max_chars <= len(marker) + 8:
        return text[:max_chars], len(text) - max_chars

    lines = text.splitlines()
    header = lines[0] if lines else ""
    body = "\n".join(lines[1:]).strip()
    prefix = f"{header}\n" if header.startswith("[") else ""
    available = max_chars - len(prefix) - len(marker)
    if available <= 0:
        trimmed = text[: max(0, max_chars - len(marker))] + marker
    else:
        trimmed = f"{prefix}{body[:available].rstrip()}{marker}"
    return trimmed, max(0, len(text) - len(trimmed))


# ---------------------------------------------------------------------------
# Context budget：高层尽量保留，raw/task/summary 作为可裁剪证据层
# ---------------------------------------------------------------------------


def _context_model_input_length(context: dict[str, str], *, user_input: str) -> int:
    """按当前上下文重新生成 model_input，并返回字符长度。"""
    return len(
        build_model_input(
            user_input,
            persona_context=context.get("persona_context_text", ""),
            scenario_context=context.get("scenario_context_text", ""),
            memory_context=context.get("memory_context_text", ""),
            summary_context=context.get("summary_context_text", ""),
            task_context=context.get("task_context_text", ""),
            conversation_context=context.get("raw_chunk_context_text", ""),
        )
    )


def _apply_layer_budget_limits(
    trimmed_context: dict[str, str],
    *,
    max_chars: int,
) -> list[dict[str, Any]]:
    """先按层级比例裁剪，防止某一层证据文本挤掉稳定上下文。"""
    trim_actions: list[dict[str, Any]] = []
    if max_chars < 1000:
        return trim_actions

    for layer_name, context_key in CONTEXT_LAYER_KEYS.items():
        original_text = trimmed_context.get(context_key, "") or ""
        if not original_text.strip():
            continue
        layer_max_chars = int(max_chars * CONTEXT_LAYER_BUDGET_RATIOS.get(layer_name, 0))
        if layer_max_chars <= 0 or len(original_text) <= layer_max_chars:
            continue
        new_text, removed_chars = _trim_context_text(original_text, layer_max_chars)
        trimmed_context[context_key] = new_text
        trim_actions.append(
            {
                "layer": layer_name,
                "context_key": context_key,
                "original_chars": len(original_text),
                "trimmed_chars": len(new_text),
                "removed_chars": removed_chars,
                "reason": "layer_budget_limit",
                "budget_chars": layer_max_chars,
            }
        )
    return trim_actions


def _apply_total_context_budget(
    trimmed_context: dict[str, str],
    *,
    user_input: str,
    max_chars: int,
) -> list[dict[str, Any]]:
    """按总预算裁剪；从 raw/task/summary 这类可回表证据层开始收缩。"""
    trim_actions: list[dict[str, Any]] = []
    trim_order = [
        ("raw_chunk", CONTEXT_LAYER_KEYS["raw_chunk"]),
        ("task_context", CONTEXT_LAYER_KEYS["task_context"]),
        ("summary", CONTEXT_LAYER_KEYS["summary"]),
        ("memory", CONTEXT_LAYER_KEYS["memory"]),
        ("scenario", CONTEXT_LAYER_KEYS["scenario"]),
        ("persona", CONTEXT_LAYER_KEYS["persona"]),
    ]
    for layer_name, context_key in trim_order:
        over_by = _context_model_input_length(trimmed_context, user_input=user_input) - max_chars
        if over_by <= 0:
            break
        original_text = trimmed_context.get(context_key, "") or ""
        if not original_text.strip():
            continue
        target_chars = max(0, len(original_text) - over_by)
        new_text, removed_chars = _trim_context_text(original_text, target_chars)
        if new_text == original_text:
            continue
        trimmed_context[context_key] = new_text
        trim_actions.append(
            {
                "layer": layer_name,
                "context_key": context_key,
                "original_chars": len(original_text),
                "trimmed_chars": len(new_text),
                "removed_chars": removed_chars,
                "reason": "context_budget_limit",
            }
        )
    return trim_actions


def apply_context_budget(
    selected_context: dict[str, str],
    *,
    user_input: str,
    max_chars: int,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """对最终注入上下文做预算裁剪。

    TencentDB-Agent-Memory 的关键原则是“高层先注入，细节再下钻”。所以这里
    不是平均裁剪，而是按层级优先级处理：persona/scenario 尽量保留，超预算时
    先收缩 raw chunk、task context、summary，再动 L1 memory，最后才动稳定层。
    """
    if max_chars <= 0:
        return dict(selected_context), []

    trimmed_context = dict(selected_context)
    trim_actions = _apply_layer_budget_limits(trimmed_context, max_chars=max_chars)
    trim_actions.extend(
        _apply_total_context_budget(
            trimmed_context,
            user_input=user_input,
            max_chars=max_chars,
        )
    )

    return trimmed_context, trim_actions


async def _search_vector_recall_lane(
    *,
    query: str,
    user_id: str,
    session_id: str,
    plan: RecallPlan,
    settings: Any,
    recall_strategy: str,
) -> list[VectorSearchHit]:
    """执行向量召回 lane；失败时返回空列表，让 keyword/fallback 接管。"""
    if recall_strategy not in {"embedding", "hybrid"}:
        return []
    try:
        return await search_vectors(
            query,
            user_id=user_id,
            session_id=session_id,
            limit_by_type=plan.limit_by_type,
            top_k=settings.RECALL_VECTOR_TOP_K,
        )
    except Exception:
        return []


async def _search_keyword_recall_lane(
    session: AsyncSession,
    *,
    query: str,
    user_id: str,
    session_id: str,
    plan: RecallPlan,
    recall_strategy: str,
) -> list[VectorSearchHit]:
    """执行关键词召回 lane；只在 keyword/hybrid 策略下启用。"""
    if recall_strategy not in {"keyword", "hybrid"}:
        return []
    try:
        return await search_keyword_hits(
            session,
            query=query,
            user_id=user_id,
            session_id=session_id,
            limit_by_type=plan.limit_by_type,
        )
    except Exception:
        return []


def _fuse_recall_lanes(
    *,
    recall_strategy: str,
    vector_hits: list[VectorSearchHit],
    keyword_hits: list[VectorSearchHit],
) -> list[VectorSearchHit]:
    """按当前策略融合向量和关键词结果。"""
    if recall_strategy == "hybrid" and keyword_hits:
        return _rrf_fuse_hits(vector_hits, keyword_hits)
    if recall_strategy == "keyword":
        return keyword_hits
    return vector_hits


def _split_recall_hits_by_layer(
    raw_hits: list[VectorSearchHit],
    *,
    plan: RecallPlan,
    session_id: str,
    limit: int,
) -> SimpleNamespace:
    """把融合后的命中按 L3/L2/L1/L0 lane 切分，并输出各层 SQL ids。"""
    persona_hits = _sort_hits_for_lane([hit for hit in raw_hits if hit.doc_type == "persona"], route=plan.route, session_id=session_id)
    scenario_hits = _sort_hits_for_lane([hit for hit in raw_hits if hit.doc_type == "scenario"], route=plan.route, session_id=session_id)
    memory_hits = _sort_hits_for_lane([hit for hit in raw_hits if hit.doc_type == "memory"], route=plan.route, session_id=session_id)
    summary_hits = _sort_hits_for_lane(
        [hit for hit in raw_hits if hit.doc_type == "conversation_summary" and hit.event_id],
        route=plan.route,
        session_id=session_id,
    )
    chunk_hits = _sort_hits_for_lane(
        [hit for hit in raw_hits if hit.doc_type == "conversation_chunk" and hit.event_id],
        route=plan.route,
        session_id=session_id,
    )
    return SimpleNamespace(
        summary_hits=summary_hits,
        chunk_hits=chunk_hits,
        persona_ids=_extract_ids_by_type(persona_hits, "persona")[: plan.limit_by_type["persona"]],
        scenario_ids=_extract_ids_by_type(scenario_hits, "scenario")[: plan.limit_by_type["scenario"]],
        memory_ids=_extract_ids_by_type(memory_hits, "memory")[: max(limit, plan.limit_by_type["memory"])],
        summary_event_ids=_extract_ids_by_type(summary_hits, "conversation_summary")[: plan.limit_by_type["conversation_summary"]],
        raw_event_ids=_extract_ids_by_type(chunk_hits, "conversation_chunk")[: plan.limit_by_type["conversation_chunk"]],
    )


def _exclude_current_turn_events(events: list[MemoryEvent], exclude_turn_id: str | None) -> list[MemoryEvent]:
    """过滤本轮刚写入的 L0 事件，避免“当前问题检索到当前问题”。

    HostAdapter 会先 capture 当前 user_message，再执行 recall。这样做有利于审计和
    后续提取，但 recall 的 L0 证据层不能把同一 turn 的原话当历史证据使用。
    L1/L2/L3 不走这里，因为它们是已经沉淀的长期记忆。
    """

    if not exclude_turn_id:
        return events
    return [event for event in events if getattr(event, "turn_id", None) != exclude_turn_id]


def _filter_l0_hits_by_allowed_events(
    hits: list[VectorSearchHit],
    *,
    summary_event_ids: set[int],
    raw_event_ids: set[int],
) -> list[VectorSearchHit]:
    """同步过滤 L0 命中列表，避免 debug 面板继续显示本轮自我命中。

    当前 turn 的 user_message 可能已经写入 MySQL 和 Milvus。回表阶段会按
    `turn_id` 把它排除；这里再把对应的 summary/raw chunk 命中从 trace 用
    hit 列表里移除，保证“最终注入”和“召回命中面板”的语义一致。
    """

    filtered: list[VectorSearchHit] = []
    for hit in hits:
        if hit.doc_type == "conversation_summary" and hit.sql_id not in summary_event_ids:
            continue
        if hit.doc_type == "conversation_chunk" and hit.sql_id not in raw_event_ids:
            continue
        filtered.append(hit)
    return filtered


async def _collect_recall_candidates(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    query: str,
    limit: int,
) -> SimpleNamespace:
    """执行 recall 的候选召回阶段。

    这里集中处理：
    1. 根据 query 生成 RecallPlan。
    2. 分别调用向量 lane 和关键词 lane。
    3. 按配置做 hybrid RRF 融合。
    4. 按 doc_type 切出 persona/scenario/memory/summary/raw chunk 的候选 ids。

    它只负责“找候选”，不做 SQL 回表、不组装上下文、不裁剪注入内容。
    这样 `recall_memory_bundle()` 主流程可以保持为：候选召回 -> 回表 -> 裁剪 -> 注入。
    """

    settings = get_settings()
    recall_strategy = settings.recall_strategy
    plan = build_recall_plan(query)
    vector_hits = await _search_vector_recall_lane(
        query=query,
        user_id=user_id,
        session_id=session_id,
        plan=plan,
        settings=settings,
        recall_strategy=recall_strategy,
    )
    keyword_hits = await _search_keyword_recall_lane(
        session,
        query=query,
        user_id=user_id,
        session_id=session_id,
        plan=plan,
        recall_strategy=recall_strategy,
    )
    raw_hits = _fuse_recall_lanes(
        recall_strategy=recall_strategy,
        vector_hits=vector_hits,
        keyword_hits=keyword_hits,
    )
    lanes = _split_recall_hits_by_layer(raw_hits, plan=plan, session_id=session_id, limit=limit)

    return SimpleNamespace(
        settings=settings,
        recall_strategy=recall_strategy,
        plan=plan,
        vector_hits=vector_hits,
        keyword_hits=keyword_hits,
        raw_hits=raw_hits,
        summary_hits=lanes.summary_hits,
        chunk_hits=lanes.chunk_hits,
        persona_ids=lanes.persona_ids,
        scenario_ids=lanes.scenario_ids,
        memory_ids=lanes.memory_ids,
        summary_event_ids=lanes.summary_event_ids,
        raw_event_ids=lanes.raw_event_ids,
    )


async def _load_stable_recall_layers(
    session: AsyncSession,
    *,
    user_id: str,
    limit: int,
    plan: RecallPlan,
    persona_ids: list[int],
    scenario_ids: list[int],
    memory_ids: list[int],
) -> SimpleNamespace:
    """回表加载 L3/L2/L1 稳定层，并用 L1 的 scene_hint 补强 L2。

    执行步骤：
    1. 按 recall plan 回表 persona、scenario、memory。
    2. 如果 L1 带有 scene_hint，再从用户已有场景里找同主题 L2。
    3. 将 scene_hint 命中的 L2 合并到原始 L2 候选前面。

    这样主 recall 流程只消费“稳定层结果”，不用关心 scene_hint 桥接细节；
    trace 仍会保留命中的 scene_hint_scenarios，方便页面解释为什么该 L2 被注入。
    """
    recalled_persona = (await get_personas_by_ids(session, persona_ids[:1]))[0] if persona_ids and plan.use_persona else None
    recalled_scenarios = await get_scenarios_by_ids(session, scenario_ids[:2]) if scenario_ids and plan.use_scenario else []
    recalled_memories = await get_memories_by_ids(session, memory_ids[: max(limit, plan.limit_by_type["memory"])]) if memory_ids and plan.use_memory else []

    scene_hint_scenarios: list[Scenario] = []
    scene_hint_scenario_pool_count = len(recalled_scenarios)
    has_scene_hint = any((getattr(memory, "scene_hint", None) or "").strip() for memory in recalled_memories)
    if plan.use_scenario and recalled_memories and has_scene_hint:
        try:
            scenario_pool = _merge_scenario_candidates(
                recalled_scenarios,
                await list_scenarios_by_user(session, user_id=user_id, limit=20),
                max_items=20,
            )
        except Exception:
            scenario_pool = recalled_scenarios
        scene_hint_scenario_pool_count = len(scenario_pool)
        scene_hint_scenarios = _pick_scenarios_by_scene_hint(recalled_memories, scenario_pool, max_items=2)
        recalled_scenarios = _merge_scenario_candidates(scene_hint_scenarios, recalled_scenarios, max_items=2)

    return SimpleNamespace(
        recalled_persona=recalled_persona,
        recalled_scenarios=recalled_scenarios,
        recalled_memories=recalled_memories,
        scene_hint_scenarios=scene_hint_scenarios,
        scene_hint_scenario_pool_count=scene_hint_scenario_pool_count,
    )


async def _apply_l0_recall_fallback(
    session: AsyncSession,
    *,
    session_id: str,
    plan: RecallPlan,
    exclude_turn_id: str | None,
    recalled_memories: list[Memory],
    summary_events: list[MemoryEvent],
    raw_events: list[MemoryEvent],
    summary_event_ids: list[int],
    raw_hits: list[VectorSearchHit],
) -> SimpleNamespace:
    """在主召回为空或证据不足时，用最近 L0 事件做兜底补偿。

    这不是常规召回主路径，只解决一种情况：
    query 明确要证据，但 raw chunk 没有命中。

    普通问题即使没有命中高层记忆，也不再拿最近原话凑上下文，避免把当前
    用户输入回声式注入模型。fallback 只补最近可提取事件，并在 trace 里
    显式记录原因，避免它伪装成正常向量召回结果。
    """
    used_fallback = False
    fallback_hits: list[VectorSearchHit] = []
    fallback_reasons: list[str] = []
    needs_evidence_fallback = plan.need_evidence and plan.use_raw_chunk and not raw_events

    if needs_evidence_fallback:
        fallback_events = await get_recent_extractable_events(session, session_id=session_id, limit=4)
        fallback_events = _exclude_current_turn_events(fallback_events, exclude_turn_id)
        if fallback_events:
            used_fallback = True
            fallback_reasons.append("evidence_route_missing_raw_chunk")
            if plan.use_summary and not summary_events:
                summary_events = [event for event in fallback_events if (event.summary_text or "").strip()][: plan.limit_by_type["conversation_summary"]]
                fallback_hits.extend(_fallback_hits_from_events(summary_events, doc_type="conversation_summary"))
            if plan.use_raw_chunk and (plan.need_evidence or not summary_events):
                raw_events = fallback_events[: plan.limit_by_type["conversation_chunk"]]
                fallback_hits.extend(_fallback_hits_from_events(raw_events, doc_type="conversation_chunk"))
            summary_event_ids = [event.id for event in summary_events]
            raw_hits = raw_hits + fallback_hits

    return SimpleNamespace(
        summary_events=summary_events,
        raw_events=raw_events,
        summary_event_ids=summary_event_ids,
        raw_hits=raw_hits,
        fallback_hits=fallback_hits,
        fallback_reasons=fallback_reasons,
        used_fallback=used_fallback,
    )


def _build_stable_layer_context(
    *,
    recalled_persona: Persona | None,
    recalled_scenarios: list[Scenario],
    recalled_memories: list[Memory],
) -> SimpleNamespace:
    """生成 L3 persona 和 L2 scenario 稳定上下文。"""
    persona_context_text = build_persona_context(recalled_persona.content if recalled_persona else "")
    selected_scenarios = _pick_related_scenarios(recalled_memories, recalled_scenarios, max_items=2)
    return SimpleNamespace(
        recalled_scenarios=selected_scenarios,
        persona_context_text=persona_context_text,
        scenario_context_text=build_scenario_context(selected_scenarios),
    )


def _build_l1_layer_context(
    *,
    query: str,
    recalled_memories: list[Memory],
    persona_context_text: str,
    scenario_context_text: str,
) -> SimpleNamespace:
    """生成 L1 atom 上下文，并裁掉已被稳定层覆盖的重复记忆。"""
    original_memories = _dedupe_memories(recalled_memories)
    trimmed_memories = _trim_memories_for_injection(
        original_memories,
        query=query,
        persona_text=persona_context_text,
        scenario_text=scenario_context_text,
        max_items=3,
    )
    return SimpleNamespace(
        original_memories=original_memories,
        original_memory_ids=[memory.id for memory in original_memories],
        trimmed_memories=trimmed_memories,
        memory_context_text=build_memory_context(trimmed_memories, max_items=3),
    )


def _build_l0_evidence_context(
    *,
    plan: RecallPlan,
    summary_views: list[SimpleNamespace],
    raw_chunk_views: list[SimpleNamespace],
) -> SimpleNamespace:
    """生成 L0 摘要和原文证据上下文；raw chunk 只作为少量证据补充。"""
    raw_chunk_views, dropped_raw_chunk_keys = _prune_raw_chunk_views(
        raw_chunk_views,
        need_evidence=plan.need_evidence,
        max_items=plan.limit_by_type["conversation_chunk"],
    )
    return SimpleNamespace(
        raw_chunk_views=raw_chunk_views,
        dropped_raw_chunk_keys=dropped_raw_chunk_keys,
        summary_context_text=build_summary_context(summary_views, max_items=3),
        raw_chunk_context_text=build_conversation_context(raw_chunk_views, max_items=plan.limit_by_type["conversation_chunk"]),
    )


def _recall_selected_context_dict(
    *,
    stable: SimpleNamespace,
    l1: SimpleNamespace,
    l0: SimpleNamespace,
    task_context_text: str,
) -> dict[str, str]:
    """把各层上下文合并成预算裁剪函数需要的稳定字段名。"""
    return {
        "persona_context_text": stable.persona_context_text,
        "scenario_context_text": stable.scenario_context_text,
        "memory_context_text": l1.memory_context_text,
        "summary_context_text": l0.summary_context_text,
        "raw_chunk_context_text": l0.raw_chunk_context_text,
        "task_context_text": task_context_text,
    }


def _finalize_recall_model_input(*, query: str, selected_context: dict[str, str]) -> SimpleNamespace:
    """根据预算后的上下文字段生成 stable_context 和最终 model_input。"""
    stable_context_text = build_stable_context(
        selected_context["persona_context_text"],
        selected_context["scenario_context_text"],
    )
    model_input = build_model_input(
        query,
        persona_context=selected_context["persona_context_text"],
        scenario_context=selected_context["scenario_context_text"],
        memory_context=selected_context["memory_context_text"],
        summary_context=selected_context["summary_context_text"],
        task_context=selected_context["task_context_text"],
        conversation_context=selected_context["raw_chunk_context_text"],
        # memo 内核只负责注入上下文；工具策略由宿主 agent 的 system prompt / tool schema 管。
        include_memory_tools_guide=False,
    )
    return SimpleNamespace(stable_context_text=stable_context_text, model_input=model_input)


def _build_recall_injection_namespace(
    *,
    stable: SimpleNamespace,
    l1: SimpleNamespace,
    l0: SimpleNamespace,
    selected_context: dict[str, str],
    context_budget_actions: list[dict[str, Any]],
    finalized: SimpleNamespace,
    task_context_refs: list[dict[str, Any]],
) -> SimpleNamespace:
    """把各层装配结果打包成旧调用方使用的稳定字段集合。"""
    return SimpleNamespace(
        recalled_scenarios=stable.recalled_scenarios,
        original_memories=l1.original_memories,
        original_memory_ids=l1.original_memory_ids,
        trimmed_memories=l1.trimmed_memories,
        raw_chunk_views=l0.raw_chunk_views,
        dropped_raw_chunk_keys=l0.dropped_raw_chunk_keys,
        persona_context_text=selected_context["persona_context_text"],
        scenario_context_text=selected_context["scenario_context_text"],
        memory_context_text=selected_context["memory_context_text"],
        summary_context_text=selected_context["summary_context_text"],
        raw_chunk_context_text=selected_context["raw_chunk_context_text"],
        task_context_text=selected_context["task_context_text"],
        task_context_refs=task_context_refs,
        selected_context=selected_context,
        context_budget_actions=context_budget_actions,
        stable_context_text=finalized.stable_context_text,
        model_input=finalized.model_input,
    )


def _assemble_recall_injection_context(
    *,
    query: str,
    plan: RecallPlan,
    recalled_persona: Persona | None,
    recalled_scenarios: list[Scenario],
    recalled_memories: list[Memory],
    summary_views: list[SimpleNamespace],
    raw_chunk_views: list[SimpleNamespace],
    max_context_chars: int,
) -> SimpleNamespace:
    """把已回表的 L3/L2/L1/L0 结果裁剪成最终注入文本。

    执行步骤：
    1. 先生成稳定层 persona/scenario 文本。
    2. 再裁剪 L1，避免和稳定层重复表达。
    3. raw chunk 按“是否需要证据”裁剪，只保留少量原文片段。
    4. 对所有层执行总上下文预算控制。
    5. 拼成最终 `model_input`。

    这个函数只负责“注入装配”，不做检索、不回表、不写库。
    """
    stable = _build_stable_layer_context(
        recalled_persona=recalled_persona,
        recalled_scenarios=recalled_scenarios,
        recalled_memories=recalled_memories,
    )
    l1 = _build_l1_layer_context(
        query=query,
        recalled_memories=recalled_memories,
        persona_context_text=stable.persona_context_text,
        scenario_context_text=stable.scenario_context_text,
    )
    l0 = _build_l0_evidence_context(
        plan=plan,
        summary_views=summary_views,
        raw_chunk_views=raw_chunk_views,
    )
    # memo 主链只负责长期记忆召回，不反向读取 adapters 的短期工具上下文。
    # 保留空字段是为了兼容 RecallResult、Demo trace 和旧测试数据结构。
    task_context_text = ""
    task_context_refs: list[dict[str, Any]] = []
    selected_context = _recall_selected_context_dict(
        stable=stable,
        l1=l1,
        l0=l0,
        task_context_text=task_context_text,
    )
    selected_context, context_budget_actions = apply_context_budget(
        selected_context,
        user_input=query,
        max_chars=max_context_chars,
    )
    finalized = _finalize_recall_model_input(query=query, selected_context=selected_context)

    return _build_recall_injection_namespace(
        stable=stable,
        l1=l1,
        l0=l0,
        selected_context=selected_context,
        context_budget_actions=context_budget_actions,
        finalized=finalized,
        task_context_refs=task_context_refs,
    )


def _build_recall_trace_decision_section(
    *,
    settings: Any,
    plan: RecallPlan,
    recall_strategy: str,
    vector_hits: list[VectorHit],
    keyword_hits: list[VectorHit],
    raw_hits: list[VectorHit],
    fallback_hits: list[VectorHit],
    fallback_reasons: list[str],
    used_fallback: bool,
    recall_quality: dict[str, Any],
    covered_topics: list[str],
) -> dict[str, Any]:
    """构造 trace 的策略决策区，解释这次 recall 为什么走这条路。"""
    return {
        "recall_strategy": recall_strategy,
        "recall_config": settings.recall_config_snapshot,
        "recall_route": plan.route,
        "route_scores": dict(plan.route_scores or {}),
        "route_matches": dict(plan.route_matches or {}),
        "recall_quality": recall_quality,
        "used_fallback": used_fallback,
        "covered_topics": covered_topics,
        "decision_summary": build_recall_decision_summary(
            plan=plan,
            strategy=recall_strategy,
            vector_hits=vector_hits,
            keyword_hits=keyword_hits,
            fused_hits=raw_hits,
            fallback_hits=fallback_hits,
            fallback_reasons=fallback_reasons,
            used_fallback=used_fallback,
            recall_quality=recall_quality,
        ),
    }


def _build_recall_trace_hit_section(
    *,
    vector_hits: list[VectorHit],
    keyword_hits: list[VectorHit],
    raw_hits: list[VectorHit],
    fallback_hits: list[VectorHit],
    fallback_reasons: list[str],
) -> dict[str, Any]:
    """构造 trace 的命中列表区，保留向量、关键词、融合和兜底四条 lane。"""
    return {
        "vector_hits": [_hit_to_dict(hit, lane="vector") for hit in vector_hits],
        "keyword_hits": [_hit_to_dict(hit, lane="keyword") for hit in keyword_hits],
        "fused_hits": [_hit_to_dict(hit, lane="fused") for hit in raw_hits],
        "fallback_hits": [_hit_to_dict(hit, lane="fallback") for hit in fallback_hits],
        "fallback_reasons": fallback_reasons,
    }


def _build_recall_trace_selection_section(
    *,
    user_id: str,
    session_id: str,
    recalled_memories: list[Memory],
    trimmed_memories: list[Memory],
    recalled_scenarios: list[Scenario],
    scene_hint_scenarios: list[Scenario],
    scene_hint_scenario_pool_count: int,
    recalled_persona: Persona | None,
    summary_events: list[MemoryEvent],
    raw_events: list[MemoryEvent],
    selected_attachment_ids: list[str],
    task_context_refs: list[dict[str, Any]],
    dropped_memory_ids: list[int],
    dropped_summary_event_ids: list[int],
    dropped_raw_chunk_keys: list[str],
    drop_reasons: dict[str, Any],
    memory_trim_policy_summary: dict[str, Any],
    selected_context: dict[str, Any],
    model_input: str,
) -> dict[str, Any]:
    """构造 trace 的最终选择区，说明哪些对象真正进入注入或被裁剪。"""
    return {
        "selected_memory_ids": [memory.id for memory in trimmed_memories],
        "selected_scenario_ids": [scenario.id for scenario in recalled_scenarios],
        "scene_hint_scenario_ids": [scenario.id for scenario in scene_hint_scenarios],
        "scene_hint_bridge_summary": build_scene_hint_bridge_summary(
            memories=recalled_memories,
            matched_scenarios=scene_hint_scenarios,
            scenario_pool_count=scene_hint_scenario_pool_count,
        ),
        "selected_persona_ids": [recalled_persona.id] if recalled_persona else [],
        "selected_summary_event_ids": [event.id for event in summary_events],
        "selected_raw_event_ids": [event.id for event in raw_events],
        "selected_attachment_ids": selected_attachment_ids,
        "selected_task_context_refs": task_context_refs,
        "dropped_memory_ids": dropped_memory_ids,
        "dropped_summary_event_ids": dropped_summary_event_ids,
        "dropped_raw_chunk_keys": dropped_raw_chunk_keys,
        "drop_reasons": drop_reasons,
        "memory_trim_policy_summary": memory_trim_policy_summary,
        "selected_context": selected_context,
        "projection_paths": _build_recall_projection_paths(
            user_id=user_id,
            session_id=session_id,
            persona=recalled_persona,
            scenarios=recalled_scenarios,
        ),
        "model_input": model_input,
    }


def _attach_recall_trace_summaries(
    recall_trace: dict[str, Any],
    *,
    settings: Any,
    model_input: str,
    context_budget_actions: list[dict[str, Any]],
) -> dict[str, Any]:
    """追加预算、层级策略和下钻图，这些都是 trace 派生解释，不参与 recall 决策。"""
    recall_trace["drilldown_map"] = _build_recall_drilldown_map(recall_trace)
    recall_trace["evidence_chain_summary"] = _build_recall_evidence_chain_summary(recall_trace)
    recall_trace["context_budget_summary"] = build_context_budget_summary(
        recall_trace["selected_context"],
        model_input=model_input,
        max_chars=getattr(settings, "RECALL_CONTEXT_BUDGET_CHARS", 6000),
        trim_actions=context_budget_actions,
    )
    recall_trace["layer_policy_summary"] = build_layer_policy_summary(
        decision_summary=recall_trace["decision_summary"],
        context_budget_summary=recall_trace["context_budget_summary"],
    )
    recall_trace["layer_injection_summary"] = build_layer_injection_summary(
        trace=recall_trace,
        context_budget_summary=recall_trace["context_budget_summary"],
        layer_policy_summary=recall_trace["layer_policy_summary"],
        memory_trim_policy_summary=recall_trace["memory_trim_policy_summary"],
    )
    return recall_trace


def _build_recall_trace_payload(
    *,
    user_id: str,
    session_id: str,
    candidates: SimpleNamespace,
    backtable: SimpleNamespace,
    injection: SimpleNamespace,
    decision: SimpleNamespace,
) -> dict[str, Any]:
    """生成 recall trace，让“为什么这么召回”可审计。

    主 recall 流程只负责检索、回表和注入；trace 是调试投影，所以集中在
    这里组装，避免 `recall_memory_bundle()` 被大段 JSON 字典淹没。
    """
    recall_trace: dict[str, Any] = {}
    recall_trace.update(
        _build_recall_trace_decision_section(
            settings=candidates.settings,
            plan=candidates.plan,
            recall_strategy=candidates.recall_strategy,
            vector_hits=candidates.vector_hits,
            keyword_hits=candidates.keyword_hits,
            raw_hits=backtable.raw_hits,
            fallback_hits=backtable.fallback_hits,
            fallback_reasons=backtable.fallback_reasons,
            used_fallback=backtable.used_fallback,
            recall_quality=decision.recall_quality,
            covered_topics=decision.covered_topics,
        )
    )
    recall_trace.update(
        _build_recall_trace_hit_section(
            vector_hits=candidates.vector_hits,
            keyword_hits=candidates.keyword_hits,
            raw_hits=backtable.raw_hits,
            fallback_hits=backtable.fallback_hits,
            fallback_reasons=backtable.fallback_reasons,
        )
    )
    recall_trace.update(
        _build_recall_trace_selection_section(
            user_id=user_id,
            session_id=session_id,
            recalled_memories=backtable.recalled_memories,
            trimmed_memories=injection.trimmed_memories,
            recalled_scenarios=injection.recalled_scenarios,
            scene_hint_scenarios=backtable.scene_hint_scenarios,
            scene_hint_scenario_pool_count=backtable.scene_hint_scenario_pool_count,
            recalled_persona=backtable.recalled_persona,
            summary_events=backtable.summary_events,
            raw_events=backtable.raw_events,
            selected_attachment_ids=decision.selected_attachment_ids,
            task_context_refs=injection.task_context_refs,
            dropped_memory_ids=decision.dropped_memory_ids,
            dropped_summary_event_ids=decision.dropped_summary_event_ids,
            dropped_raw_chunk_keys=injection.dropped_raw_chunk_keys,
            drop_reasons=decision.drop_reasons,
            memory_trim_policy_summary=decision.memory_trim_policy_summary,
            selected_context=injection.selected_context,
            model_input=injection.model_input,
        )
    )
    return _attach_recall_trace_summaries(
        recall_trace,
        settings=candidates.settings,
        model_input=injection.model_input,
        context_budget_actions=injection.context_budget_actions,
    )


def _build_recall_decision_artifacts(
    *,
    plan: RecallPlan,
    original_memories: list[Memory],
    original_memory_ids: list[int],
    trimmed_memories: list[Memory],
    summary_event_ids: list[int],
    summary_views: list[Any],
    raw_chunk_views: list[Any],
    dropped_raw_chunk_keys: list[str],
    persona_context_text: str,
    scenario_context_text: str,
    memory_context_text: str,
    summary_context_text: str,
    context_budget_actions: list[dict[str, Any]],
) -> SimpleNamespace:
    """整理 recall 的裁剪解释、覆盖主题和质量摘要。

    这些字段服务 debug / trace / demo，不改变召回结果本身；单独放在这里能让
    `recall_memory_bundle()` 保持“检索、回表、注入、返回”的主线。
    """
    dropped_memory_ids = [memory_id for memory_id in original_memory_ids if memory_id not in {memory.id for memory in trimmed_memories}]
    used_summary_ids = [item.id for item in summary_views]
    dropped_summary_event_ids = [event_id for event_id in summary_event_ids if event_id not in used_summary_ids]
    selected_attachment_ids = _collect_attachment_ids_from_views(summary_views, raw_chunk_views)
    drop_reasons = {
        "memories": _build_dropped_memory_reasons(
            original_memories,
            trimmed_memories,
            persona_text=persona_context_text,
            scenario_text=scenario_context_text,
        ),
        "summaries": _build_dropped_summary_reasons(summary_event_ids, summary_views),
        "raw_chunks": _build_dropped_raw_chunk_reasons(dropped_raw_chunk_keys, need_evidence=plan.need_evidence),
        "context_budget": context_budget_actions,
    }
    memory_trim_policy_summary = _build_memory_trim_policy_summary(
        original_memories,
        trimmed_memories,
        drop_reasons=drop_reasons["memories"],
        persona_text=persona_context_text,
        scenario_text=scenario_context_text,
    )
    covered_topics = _collect_topics(
        persona_context_text,
        scenario_context_text,
        memory_context_text,
        summary_context_text,
    )
    recall_quality = _assess_recall_quality(
        persona_text=persona_context_text,
        scenario_text=scenario_context_text,
        memory_count=len(trimmed_memories),
        summary_count=len(summary_views),
        raw_count=len(raw_chunk_views),
    )
    return SimpleNamespace(
        dropped_memory_ids=dropped_memory_ids,
        dropped_summary_event_ids=dropped_summary_event_ids,
        selected_attachment_ids=selected_attachment_ids,
        drop_reasons=drop_reasons,
        memory_trim_policy_summary=memory_trim_policy_summary,
        covered_topics=covered_topics,
        recall_quality=recall_quality,
    )


def _build_recall_result(
    *,
    candidates: SimpleNamespace,
    backtable: SimpleNamespace,
    injection: SimpleNamespace,
    decision: SimpleNamespace,
    recall_trace: dict[str, Any],
    recall_trace_path: str | None,
) -> RecallResult:
    """把 recall 主流程已经算好的结果打包成稳定返回对象。

    这里不做任何新的检索、裁剪或回表；它只是字段映射层。这样主流程不用
    被几十个返回字段淹没，读起来更像 Tencent 主干里的“召回流水线”。
    """
    return RecallResult(
        recall_route=candidates.plan.route,
        recall_quality=decision.recall_quality,
        used_fallback=backtable.used_fallback,
        covered_topics=decision.covered_topics,
        dropped_memory_ids=decision.dropped_memory_ids,
        dropped_summary_event_ids=decision.dropped_summary_event_ids,
        dropped_raw_chunk_keys=injection.dropped_raw_chunk_keys,
        ephemeral_memories=injection.trimmed_memories,
        recalled_memories=injection.trimmed_memories,
        recalled_scenarios=injection.recalled_scenarios,
        recalled_persona=backtable.recalled_persona,
        recalled_summaries=backtable.summary_views,
        recalled_conversations=injection.raw_chunk_views,
        recalled_summary_event_ids=[event.id for event in backtable.summary_events],
        recalled_memory_ids=[memory.id for memory in injection.trimmed_memories],
        recalled_scenario_ids=[scenario.id for scenario in injection.recalled_scenarios],
        recalled_persona_ids=[backtable.recalled_persona.id] if backtable.recalled_persona else [],
        recalled_conversation_ids=[event.id for event in backtable.raw_events],
        vector_hits=candidates.vector_hits,
        summary_vector_hits=candidates.summary_hits,
        raw_vector_hits=candidates.chunk_hits,
        memory_context_text=injection.memory_context_text,
        persona_context_text=injection.persona_context_text,
        scenario_context_text=injection.scenario_context_text,
        summary_context_text=injection.summary_context_text,
        task_context_text=injection.task_context_text,
        task_context_refs=injection.task_context_refs,
        raw_chunk_context_text=injection.raw_chunk_context_text,
        conversation_context_text=injection.raw_chunk_context_text,
        stable_context_text=injection.stable_context_text,
        model_input=injection.model_input,
        keyword_hits=candidates.keyword_hits,
        fused_hits=backtable.raw_hits,
        recall_trace=recall_trace,
        recall_trace_path=recall_trace_path,
    )


# ---------------------------------------------------------------------------
# Recall 主流程：检索 -> 回表 -> 分层裁剪 -> 注入 -> trace
# ---------------------------------------------------------------------------


async def _load_recall_backtable_context(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    limit: int,
    candidates: SimpleNamespace,
    exclude_turn_id: str | None = None,
) -> SimpleNamespace:
    """把候选命中回表成稳定层和 L0 证据层。

    执行步骤：
    1. 根据候选 id 回表读取 L3/L2/L1。
    2. 回表读取 summary/raw event。
    3. 如果主召回为空或证据不足，执行 L0 fallback。
    4. 把 L0 event 转成可注入、可解释的 summary/raw 视图。
    """
    plan = candidates.plan
    stable_layers = await _load_stable_recall_layers(
        session,
        user_id=user_id,
        limit=limit,
        plan=plan,
        persona_ids=candidates.persona_ids,
        scenario_ids=candidates.scenario_ids,
        memory_ids=candidates.memory_ids,
    )
    summary_events = (
        await get_memory_events_by_ids(session, candidates.summary_event_ids[:3])
        if candidates.summary_event_ids and plan.use_summary
        else []
    )
    summary_events = _exclude_current_turn_events(summary_events, exclude_turn_id)
    raw_events = (
        await get_memory_events_by_ids(session, candidates.raw_event_ids[:4])
        if candidates.raw_event_ids and plan.use_raw_chunk
        else []
    )
    raw_events = _exclude_current_turn_events(raw_events, exclude_turn_id)
    fallback_result = await _apply_l0_recall_fallback(
        session,
        session_id=session_id,
        plan=plan,
        exclude_turn_id=exclude_turn_id,
        recalled_memories=stable_layers.recalled_memories,
        summary_events=summary_events,
        raw_events=raw_events,
        summary_event_ids=candidates.summary_event_ids,
        raw_hits=candidates.raw_hits,
    )
    allowed_summary_event_ids = {event.id for event in fallback_result.summary_events}
    allowed_raw_event_ids = {event.id for event in fallback_result.raw_events}
    filtered_summary_hits = _filter_l0_hits_by_allowed_events(
        candidates.summary_hits,
        summary_event_ids=allowed_summary_event_ids,
        raw_event_ids=allowed_raw_event_ids,
    )
    filtered_chunk_hits = _filter_l0_hits_by_allowed_events(
        candidates.chunk_hits,
        summary_event_ids=allowed_summary_event_ids,
        raw_event_ids=allowed_raw_event_ids,
    )
    filtered_raw_hits = _filter_l0_hits_by_allowed_events(
        fallback_result.raw_hits,
        summary_event_ids=allowed_summary_event_ids,
        raw_event_ids=allowed_raw_event_ids,
    )
    # candidates 会继续进入 RecallResult 和 trace；这里同步裁掉当前 turn 的 L0
    # hit，避免页面显示“命中当前问题”，但不影响 L1/L2/L3 高层记忆召回。
    candidates.summary_hits = filtered_summary_hits
    candidates.chunk_hits = filtered_chunk_hits
    candidates.summary_event_ids = [event.id for event in fallback_result.summary_events]
    candidates.raw_event_ids = [event.id for event in fallback_result.raw_events]
    candidates.vector_hits = _filter_l0_hits_by_allowed_events(
        candidates.vector_hits,
        summary_event_ids=allowed_summary_event_ids,
        raw_event_ids=allowed_raw_event_ids,
    )
    candidates.keyword_hits = _filter_l0_hits_by_allowed_events(
        candidates.keyword_hits,
        summary_event_ids=allowed_summary_event_ids,
        raw_event_ids=allowed_raw_event_ids,
    )
    candidates.raw_hits = filtered_raw_hits
    summary_views, raw_chunk_views = await _build_l0_recall_views(
        session,
        summary_events=fallback_result.summary_events,
        raw_events=fallback_result.raw_events,
        chunk_hits=filtered_chunk_hits,
    )
    return SimpleNamespace(
        recalled_persona=stable_layers.recalled_persona,
        recalled_scenarios=stable_layers.recalled_scenarios,
        recalled_memories=stable_layers.recalled_memories,
        scene_hint_scenarios=stable_layers.scene_hint_scenarios,
        scene_hint_scenario_pool_count=stable_layers.scene_hint_scenario_pool_count,
        summary_events=fallback_result.summary_events,
        raw_events=fallback_result.raw_events,
        summary_event_ids=candidates.summary_event_ids,
        raw_hits=filtered_raw_hits,
        fallback_hits=fallback_result.fallback_hits,
        fallback_reasons=fallback_result.fallback_reasons,
        used_fallback=fallback_result.used_fallback,
        summary_views=summary_views,
        raw_chunk_views=raw_chunk_views,
    )


def _build_recall_trace_for_output(
    *,
    user_id: str,
    session_id: str,
    candidates: SimpleNamespace,
    backtable: SimpleNamespace,
    injection: SimpleNamespace,
) -> tuple[dict[str, Any], SimpleNamespace]:
    """生成 recall trace，并返回同一批裁剪/质量决策供 `RecallResult` 复用。"""
    decision = _build_recall_decision_artifacts(
        plan=candidates.plan,
        original_memories=injection.original_memories,
        original_memory_ids=injection.original_memory_ids,
        trimmed_memories=injection.trimmed_memories,
        summary_event_ids=backtable.summary_event_ids,
        summary_views=backtable.summary_views,
        raw_chunk_views=injection.raw_chunk_views,
        dropped_raw_chunk_keys=injection.dropped_raw_chunk_keys,
        persona_context_text=injection.persona_context_text,
        scenario_context_text=injection.scenario_context_text,
        memory_context_text=injection.memory_context_text,
        summary_context_text=injection.summary_context_text,
        context_budget_actions=injection.context_budget_actions,
    )
    recall_trace = _build_recall_trace_payload(
        user_id=user_id,
        session_id=session_id,
        candidates=candidates,
        backtable=backtable,
        injection=injection,
        decision=decision,
    )
    return recall_trace, decision


def _write_recall_trace_if_enabled(
    *,
    user_id: str,
    session_id: str,
    query: str,
    settings: Any,
    recall_trace: dict[str, Any],
) -> str | None:
    """按配置写 recall trace Markdown；关闭时不产生旁路文件。"""
    recall_trace_path = (
        _write_recall_trace_markdown(
            user_id=user_id,
            session_id=session_id,
            query=query,
            trace=recall_trace,
        )
        if settings.RECALL_TRACE_ENABLED
        else None
    )
    return recall_trace_path


def _build_recall_output(
    *,
    user_id: str,
    session_id: str,
    query: str,
    candidates: SimpleNamespace,
    backtable: SimpleNamespace,
    injection: SimpleNamespace,
) -> RecallResult:
    """把注入结果整理成 trace 和稳定 `RecallResult`。

    这里不做新的检索或回表，只负责：
    1. 生成裁剪/质量/覆盖主题等决策说明。
    2. 生成 recall trace 和可选 Markdown 投影。
    3. 把所有字段封装成 `RecallResult`。
    """
    recall_trace, decision = _build_recall_trace_for_output(
        user_id=user_id,
        session_id=session_id,
        candidates=candidates,
        backtable=backtable,
        injection=injection,
    )
    recall_trace_path = _write_recall_trace_if_enabled(
        user_id=user_id,
        session_id=session_id,
        query=query,
        settings=candidates.settings,
        recall_trace=recall_trace,
    )
    return _build_recall_result(
        candidates=candidates,
        backtable=backtable,
        injection=injection,
        decision=decision,
        recall_trace=recall_trace,
        recall_trace_path=recall_trace_path,
    )


async def recall_memory_bundle(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str,
    query: str,
    limit: int = 5,
    exclude_turn_id: str | None = None,
) -> RecallResult:
    """执行分层 recall，并拼出最终给模型的输入。

    执行步骤：
    1. 根据 query 制定召回计划。
    2. 走向量/关键词/混合召回。
    3. 按 doc_type 回表获取 persona、scenario、memory、summary、raw event。
    4. 对同主题内容做分层裁剪，避免 L1/L2/L3 重复注入。
    5. 生成 model_input 和 trace，供模型调用和调试面板使用。
    """
    candidates = await _collect_recall_candidates(
        session,
        user_id=user_id,
        session_id=session_id,
        query=query,
        limit=limit,
    )
    # 候选阶段只处理“命中了什么”；真正给模型的正文、摘要、证据原文
    # 还需要回表拿到 SQL 真源和场景/画像对象。
    backtable = await _load_recall_backtable_context(
        session,
        user_id=user_id,
        session_id=session_id,
        limit=limit,
        candidates=candidates,
        exclude_turn_id=exclude_turn_id,
    )
    # injection 阶段会把 L3/L2/L1/L0 分层裁剪后拼成最终上下文，
    # 同时记录哪些内容被保留、哪些被裁掉以及原因。
    injection = _assemble_recall_injection_context(
        query=query,
        plan=candidates.plan,
        recalled_persona=backtable.recalled_persona,
        recalled_scenarios=backtable.recalled_scenarios,
        recalled_memories=backtable.recalled_memories,
        summary_views=backtable.summary_views,
        raw_chunk_views=backtable.raw_chunk_views,
        max_context_chars=getattr(candidates.settings, "RECALL_CONTEXT_BUDGET_CHARS", 6000),
    )
    # 最后统一组装输出对象，让调用方既能拿到 model_input，
    # 也能拿到 trace、命中 id、覆盖主题和质量指标做调试。
    return _build_recall_output(
        user_id=user_id,
        session_id=session_id,
        query=query,
        candidates=candidates,
        backtable=backtable,
        injection=injection,
    )
