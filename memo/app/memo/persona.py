"""Persona 刷新逻辑：从 L2 场景与高优先级 L1 记忆生成稳定画像。"""

from __future__ import annotations

import re

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.integrations.llm import get_text_model_client
from app.integrations.llm import get_text_model_config
from app.memo.prompting import build_persona_refresh_messages
from app.memo.storage import deactivate_active_personas
from app.memo.storage import get_active_persona
from app.memo.storage import insert_persona
from app.memo.storage import list_memories_by_user
from app.memo.storage import list_scenarios_by_user
from app.memo.types import PersonaRefreshResult
from app.memo.vector_index import search_similar_documents


def _clean_persona_text(persona_content: str, scenarios: list, memories: list) -> str:
    """对 persona 做轻量后处理，减少与 scenario/L1 的原文重复。"""
    cleaned = persona_content.strip()
    for scenario in scenarios:
        if scenario.title and scenario.title in cleaned:
            cleaned = cleaned.replace(scenario.title, "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


async def refresh_persona_for_user(
    session: AsyncSession,
    *,
    user_id: str,
) -> PersonaRefreshResult:
    """对某个 user 生成一个新的 persona 版本。"""
    scenarios = await list_scenarios_by_user(session, user_id=user_id, limit=10)
    memories = await list_memories_by_user(session, user_id=user_id, limit=10)
    if not scenarios and not memories:
        return PersonaRefreshResult(
            user_id=user_id,
            source_scenario_count=0,
            source_memory_count=0,
            version=0,
            status="no_source_data",
        )

    client = get_text_model_client("persona")
    model_config = get_text_model_config("persona")
    response = await client.chat.completions.create(
        model=model_config.model,
        temperature=0,
        messages=build_persona_refresh_messages(user_id=user_id, scenarios=scenarios, memories=memories),
    )
    persona_content = _clean_persona_text((response.choices[0].message.content or "").strip(), scenarios, memories)
    if not persona_content:
        return PersonaRefreshResult(
            user_id=user_id,
            source_scenario_count=len(scenarios),
            source_memory_count=len(memories),
            version=0,
            status="empty_persona",
            persona_id=None,
        )

    current = await get_active_persona(session, user_id=user_id)
    try:
        hits = await search_similar_documents(
            persona_content,
            doc_type="persona",
            user_id=user_id,
            top_k=1,
        )
        if hits and hits[0].score >= get_settings().VECTOR_DEDUPE_PERSONA_THRESHOLD and current is not None:
            return PersonaRefreshResult(
                user_id=user_id,
                source_scenario_count=len(scenarios),
                source_memory_count=len(memories),
                version=current.version,
                status="skipped_similar",
                persona_id=current.id,
            )
    except Exception:
        pass

    next_version = 1 if current is None else current.version + 1
    await deactivate_active_personas(session, user_id=user_id)
    persona = await insert_persona(
        session,
        user_id=user_id,
        version=next_version,
        content=persona_content,
        source_scenario_ids=[scenario.id for scenario in scenarios],
    )
    await session.commit()
    return PersonaRefreshResult(
        user_id=user_id,
        source_scenario_count=len(scenarios),
        source_memory_count=len(memories),
        version=next_version,
        status="done",
        persona_id=persona.id,
    )
