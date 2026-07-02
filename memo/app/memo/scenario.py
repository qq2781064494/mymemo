"""L2 场景聚合逻辑：把多条 L1 记忆归并成长期主题场景。"""

from __future__ import annotations

import json

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.memo.dedupe import extract_memory_topics
from app.integrations.llm import get_text_model_client
from app.integrations.llm import get_text_model_config
from app.memo.prompting import build_l2_scenario_messages
from app.memo.storage import get_scenario_by_id
from app.memo.storage import find_duplicate_scenario
from app.memo.storage import insert_scenario
from app.memo.storage import list_memories
from app.memo.storage import list_memories_by_user
from app.memo.storage import update_scenario
from app.memo.types import ScenarioBuildResult
from app.memo.types import ScenarioPayload
from app.memo.vector_index import search_similar_documents


def _strip_json_fence(raw_text: str) -> str:
    """剥掉模型偶发返回的 fenced markdown 包装。"""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _parse_scenarios(raw_text: str) -> list[ScenarioPayload]:
    """把模型输出解析成结构化场景对象列表。"""
    payload = json.loads(_strip_json_fence(raw_text))
    if not isinstance(payload, list):
        raise ValueError("场景聚合结果必须是 JSON 数组。")

    scenarios: list[ScenarioPayload] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        title = item.get("title")
        summary = item.get("summary")
        source_memory_ids = item.get("source_memory_ids") or []
        if not isinstance(title, str) or not title.strip():
            continue
        if not isinstance(summary, str) or not summary.strip():
            continue
        if not isinstance(source_memory_ids, list):
            continue
        normalized_memory_ids = [memory_id for memory_id in source_memory_ids if isinstance(memory_id, int)]
        if len(normalized_memory_ids) < 2:
            continue
        scenarios.append(
            ScenarioPayload(
                title=title.strip(),
                summary=summary.strip(),
                source_memory_ids=normalized_memory_ids,
            )
        )
    return scenarios


async def build_l2_scenarios_for_user(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None = None,
) -> ScenarioBuildResult:
    """对某个 user 执行一次 L2 场景聚合。"""
    memories = await (list_memories(session, session_id=session_id, limit=20) if session_id else list_memories_by_user(session, user_id=user_id, limit=20))
    if len(memories) < 2:
        return ScenarioBuildResult(
            user_id=user_id,
            session_id=session_id,
            source_memory_count=len(memories),
            built_count=0,
            updated_count=0,
            status="not_enough_memories",
        )

    client = get_text_model_client("scenario")
    model_config = get_text_model_config("scenario")
    response = await client.chat.completions.create(
        model=model_config.model,
        temperature=0,
        messages=build_l2_scenario_messages(user_id=user_id, session_id=session_id, memories=memories),
    )
    content = response.choices[0].message.content or "[]"
    parsed = _parse_scenarios(content)

    built_count = 0
    updated_count = 0
    built_scenario_ids: list[int] = []
    updated_scenario_ids: list[int] = []
    for item in parsed:
        # L2 只承载长期主题簇，不接受单个原子记忆的简单复述。
        if len(item.source_memory_ids) < 2:
            continue
        topic_union = set()
        for memory in memories:
            if memory.id in item.source_memory_ids:
                topic_union.update(extract_memory_topics(memory.content))
        if not topic_union:
            continue
        existing = None
        try:
            hits = await search_similar_documents(
                f"{item.title}\n{item.summary}",
                doc_type="scenario",
                user_id=user_id,
                top_k=3,
            )
            matched_hit = next(
                (
                    hit
                    for hit in hits
                    if hit.doc_type == "scenario"
                    and hit.score >= get_settings().VECTOR_DEDUPE_SCENARIO_THRESHOLD
                ),
                None,
            )
            if matched_hit is not None:
                existing = await get_scenario_by_id(session, matched_hit.sql_id)
        except Exception:
            existing = None

        if existing is None:
            existing = await find_duplicate_scenario(session, user_id=user_id, title=item.title)
        if existing:
            updated = await update_scenario(
                session,
                existing,
                summary=item.summary,
                source_memory_ids=item.source_memory_ids,
                session_id=session_id,
            )
            updated_count += 1
            updated_scenario_ids.append(updated.id)
            continue
        created = await insert_scenario(
            session,
            user_id=user_id,
            session_id=session_id,
            title=item.title,
            summary=item.summary,
            source_memory_ids=item.source_memory_ids,
        )
        built_count += 1
        built_scenario_ids.append(created.id)

    await session.commit()
    return ScenarioBuildResult(
        user_id=user_id,
        session_id=session_id,
        source_memory_count=len(memories),
        built_count=built_count,
        updated_count=updated_count,
        status="done",
        built_scenario_ids=built_scenario_ids,
        updated_scenario_ids=updated_scenario_ids,
    )
