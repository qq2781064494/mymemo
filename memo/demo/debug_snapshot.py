"""Demo 观察面板查询层：专门为 Streamlit 页面读取调试信息。"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from functools import lru_cache
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy import desc
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.db.models.conversation import Conversation
from app.db.models.event import MemoryEvent
from app.db.models.memory import Memory
from app.db.models.persona import Persona
from app.db.models.pipeline_state import MemoPipelineState
from app.db.models.scenario import Scenario
from app.db.models.task import MemoTask
from app.integrations.llm import get_all_text_model_configs
from app.integrations.milvus import get_milvus_index
from app.memo.long_text_summary import get_long_text_summary_budget_snapshot


def _serialize_datetime(value: datetime | None) -> str | None:
    """把 datetime 转成页面更易读的字符串。"""
    if value is None:
        return None
    return value.strftime("%Y-%m-%d %H:%M:%S")


def _serialize_rows(rows: Iterable[Any], fields: list[str]) -> list[dict[str, Any]]:
    """把 ORM 行对象裁剪成页面展示用字典。"""
    serialized: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {}
        for field in fields:
            value = getattr(row, field)
            item[field] = _serialize_datetime(value) if isinstance(value, datetime) else value
        serialized.append(item)
    return serialized


@lru_cache(maxsize=1)
def _get_session_factory() -> sessionmaker[Session]:
    """创建供 Demo 读取用的同步 SQLAlchemy 会话工厂。"""
    engine = create_engine(get_settings().database_url_sync, future=True)
    return sessionmaker(bind=engine, future=True)


def list_recent_conversations_for_debug(session_id: str, limit: int = 10) -> list[dict[str, Any]]:
    """读取某个 session 最近的对话原文。"""
    session_factory = _get_session_factory()
    with session_factory() as db:
        rows = db.execute(
            select(Conversation)
            .where(Conversation.session_id == session_id)
            .order_by(desc(Conversation.id))
            .limit(limit)
        ).scalars().all()
    return _serialize_rows(rows, ["id", "session_id", "user_id", "role", "content", "embedding_status", "created_at"])


def list_recent_events_for_debug(session_id: str, user_id: str, limit: int = 30) -> list[dict[str, Any]]:
    """读取当前会话最近的原始 capture 事件流。"""
    session_factory = _get_session_factory()
    with session_factory() as db:
        rows = db.execute(
            select(MemoryEvent)
            .where(MemoryEvent.session_id == session_id, MemoryEvent.user_id == user_id)
            .order_by(desc(MemoryEvent.id))
            .limit(limit)
        ).scalars().all()
    return _serialize_rows(
        rows,
        [
            "id",
            "event_id",
            "request_id",
            "session_id",
            "user_id",
            "turn_id",
            "run_id",
            "parent_event_id",
            "event_type",
            "source",
            "actor",
            "status",
            "content_text",
            "content_json",
            "summary_status",
            "summary_text",
            "summary_model",
            "error_message",
            "dedupe_key",
            "created_at",
        ],
    )


def list_chat_messages_for_session(session_id: str, limit: int = 200) -> list[dict[str, Any]]:
    """按聊天展示顺序读取某个 session 的完整消息列表。"""
    session_factory = _get_session_factory()
    with session_factory() as db:
        rows = db.execute(
            select(Conversation)
            .where(Conversation.session_id == session_id)
            .order_by(Conversation.id.asc())
            .limit(limit)
        ).scalars().all()
    return _serialize_rows(rows, ["id", "session_id", "user_id", "role", "content", "embedding_status", "created_at"])


def list_sessions_for_user(user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    """按用户聚合最近会话，供侧边栏切换 session 使用。"""
    session_factory = _get_session_factory()
    with session_factory() as db:
        rows = db.execute(
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(desc(Conversation.id))
            .limit(limit * 20)
        ).scalars().all()

    sessions: list[dict[str, Any]] = []
    seen_session_ids: set[str] = set()
    for row in rows:
        if row.session_id in seen_session_ids:
            continue
        seen_session_ids.add(row.session_id)
        preview = row.content.strip().replace("\n", " ")
        sessions.append(
            {
                "session_id": row.session_id,
                "updated_at": _serialize_datetime(row.created_at),
                "preview": preview[:28] + ("..." if len(preview) > 28 else ""),
            }
        )
        if len(sessions) >= limit:
            break
    return sessions


def list_recent_memories_for_debug(user_id: str, session_id: str, limit: int = 10) -> list[dict[str, Any]]:
    """读取当前 user/session 相关的 L1 长期记忆。"""
    session_factory = _get_session_factory()
    with session_factory() as db:
        rows = db.execute(
            select(Memory)
            .where(Memory.user_id == user_id, Memory.session_id == session_id)
            .order_by(desc(Memory.id))
            .limit(limit)
        ).scalars().all()
    return _serialize_rows(
        rows,
        ["id", "session_id", "user_id", "memory_type", "content", "priority", "source_refs", "embedding_status", "updated_at"],
    )


def list_recent_scenarios_for_debug(user_id: str, limit: int = 10) -> list[dict[str, Any]]:
    """读取当前 user 的 L2 场景块。"""
    session_factory = _get_session_factory()
    with session_factory() as db:
        rows = db.execute(
            select(Scenario)
            .where(Scenario.user_id == user_id)
            .order_by(desc(Scenario.id))
            .limit(limit)
        ).scalars().all()
    return _serialize_rows(rows, ["id", "user_id", "session_id", "title", "summary", "source_memory_ids", "embedding_status", "updated_at"])


def get_active_persona_for_debug(user_id: str) -> dict[str, Any] | None:
    """读取当前 user 正在生效的 persona。"""
    session_factory = _get_session_factory()
    with session_factory() as db:
        row = db.execute(
            select(Persona)
            .where(Persona.user_id == user_id, Persona.status == "active")
            .order_by(desc(Persona.version), desc(Persona.id))
            .limit(1)
        ).scalar_one_or_none()
    if row is None:
        return None
    return _serialize_rows([row], ["id", "user_id", "version", "content", "source_scenario_ids", "embedding_status", "updated_at"])[0]


def list_recent_tasks_for_debug(session_id: str, user_id: str, limit: int = 10) -> list[dict[str, Any]]:
    """读取和当前对话相关的后台任务。"""
    session_factory = _get_session_factory()
    with session_factory() as db:
        rows = db.execute(
            select(MemoTask)
            .order_by(desc(MemoTask.id))
            .limit(limit * 3)
        ).scalars().all()

    filtered: list[MemoTask] = []
    for row in rows:
        payload = row.payload or {}
        if payload.get("session_id") == session_id or payload.get("user_id") == user_id:
            filtered.append(row)
        if len(filtered) >= limit:
            break
    return _serialize_rows(filtered, ["id", "task_type", "status", "payload", "error_message", "updated_at"])


def get_pipeline_state_for_debug(session_id: str, user_id: str) -> dict[str, Any] | None:
    """读取当前对话的流水线状态。"""
    session_factory = _get_session_factory()
    with session_factory() as db:
        row = db.execute(
            select(MemoPipelineState)
            .where(
                MemoPipelineState.session_id == session_id,
                MemoPipelineState.user_id == user_id,
            )
            .limit(1)
        ).scalar_one_or_none()
    if row is None:
        return None
    return _serialize_rows(
        [row],
        [
            "id",
            "session_id",
            "user_id",
            "conversation_count",
            "pending_conversation_count",
            "last_extract_at",
            "last_l2_at",
            "last_persona_at",
            "updated_at",
        ],
    )[0]


def build_debug_snapshot(session_id: str, user_id: str) -> dict[str, Any]:
    """一次性读取页面右侧所有调试面板需要的数据。"""
    return {
        "model_routes": get_all_text_model_configs(),
        "long_text_summary_budget": get_long_text_summary_budget_snapshot(),
        "vector_documents": get_milvus_index().list_documents(user_id=user_id, session_id=session_id, limit=50),
        "events": list_recent_events_for_debug(session_id=session_id, user_id=user_id),
        "conversations": list_recent_conversations_for_debug(session_id=session_id),
        "memories": list_recent_memories_for_debug(user_id=user_id, session_id=session_id),
        "scenarios": list_recent_scenarios_for_debug(user_id=user_id),
        "persona": get_active_persona_for_debug(user_id=user_id),
        "tasks": list_recent_tasks_for_debug(session_id=session_id, user_id=user_id),
        "pipeline_state": get_pipeline_state_for_debug(session_id=session_id, user_id=user_id),
    }
