"""Demo 观察面板查询层：专门为 Streamlit 页面读取调试信息。"""

from __future__ import annotations

import difflib
import json
from collections.abc import Iterable
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy import desc
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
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
from app.integrations.llm import get_all_text_model_configs
from app.integrations.milvus import get_milvus_index
from app.memo.long_text_summary import get_long_text_summary_budget_snapshot
from app.memo.pipeline import build_pipeline_stage_snapshot
from app.memo.pipeline import build_pipeline_schedule_snapshot
from app.memo.pipeline import build_pipeline_task_stage_snapshot
from app.memo.pipeline import build_pipeline_recovery_plan
from app.memo.pipeline import summarize_pipeline_checkpoint_outcomes
from app.memo.scenario import build_scenario_inflation_diagnostics
from app.adapters.task_context import build_task_context_summary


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
    return _serialize_rows(rows, ["id", "session_id", "user_id", "role", "content", "content_json", "embedding_status", "created_at"])


def list_recent_events_for_debug(session_id: str, user_id: str, limit: int = 30) -> list[dict[str, Any]]:
    """读取当前会话最近的原始 capture 事件流。

    这里展示的是事实真源层，不是聊天视图，也不是记忆层。
    """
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
            "content_hash",
            "summary_status",
            "summary_text",
            "summary_model",
            "error_message",
            "dedupe_key",
            "created_at",
        ],
    )


def list_recent_attachments_for_debug(session_id: str, user_id: str, limit: int = 30) -> list[dict[str, Any]]:
    """读取当前会话最近的附件真源对象。"""
    session_factory = _get_session_factory()
    with session_factory() as db:
        rows = db.execute(
            select(Attachment)
            .where(Attachment.session_id == session_id, Attachment.user_id == user_id)
            .order_by(desc(Attachment.id))
            .limit(limit)
        ).scalars().all()
    return _serialize_rows(
        rows,
        [
            "id",
            "attachment_id",
            "user_id",
            "session_id",
            "source_event_id",
            "file_name",
            "file_ext",
            "mime_type",
            "file_size",
            "storage_path",
            "content_hash",
            "attachment_type",
            "parse_status",
            "ocr_status",
            "updated_at",
        ],
    )


def list_recent_event_chunks_for_debug(session_id: str, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    """读取当前会话相关的事件派生块。"""
    session_factory = _get_session_factory()
    with session_factory() as db:
        event_ids = db.execute(
            select(MemoryEvent.id)
            .where(MemoryEvent.session_id == session_id, MemoryEvent.user_id == user_id)
            .order_by(desc(MemoryEvent.id))
            .limit(limit)
        ).scalars().all()
        if not event_ids:
            return []
        rows = db.execute(
            select(EventChunk)
            .where(EventChunk.event_id.in_(event_ids))
            .order_by(desc(EventChunk.id))
            .limit(limit * 4)
        ).scalars().all()
    return _serialize_rows(
        rows,
        ["id", "event_id", "chunk_index", "chunk_type", "content", "content_hash", "source_span", "created_at"],
    )


def _projection_preview(path: Path, max_chars: int = 4000) -> str:
    """读取白盒投影文件预览；失败时返回原因，避免页面因为坏文件中断。"""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return f"读取失败：{exc}"
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n...（内容过长，已截断预览）"


def _projection_file_item(path: Path) -> dict[str, Any]:
    """把一个投影文件整理成 Streamlit 可展示的结构。"""
    stat = path.stat()
    suffix = path.suffix.lower()
    mime_by_suffix = {
        ".md": "text/markdown",
        ".json": "application/json",
        ".jsonl": "application/x-ndjson",
        ".mmd": "text/plain",
    }
    return {
        "name": path.name,
        "path": str(path),
        "updated_at": _serialize_datetime(datetime.fromtimestamp(stat.st_mtime)),
        "size": stat.st_size,
        "download_file_name": path.name,
        "download_mime": mime_by_suffix.get(suffix, "text/plain"),
        "preview": _projection_preview(path),
    }


def _build_scene_navigation_from_index(scene_index_item: dict[str, Any] | None) -> dict[str, Any]:
    """从 scene_index.json 生成页面导航摘要。

    新版本 index 会直接写 `navigation`；旧版本只有 scenarios 列表。
    这里做兜底，是为了让历史投影文件也能在 Demo 里形成“场景导航入口”。
    """
    if not scene_index_item:
        return {
            "has_navigation": False,
            "top_scenarios": [],
            "by_type": {},
            "drilldown_order": [],
            "context_block": "",
            "next_actions": ["还没有 scene_index.json；完成 L2 构建后会生成场景导航。"],
        }
    try:
        payload = json.loads(Path(scene_index_item["path"]).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "has_navigation": False,
            "error": f"读取 scene_index.json 失败：{exc}",
            "top_scenarios": [],
            "by_type": {},
            "drilldown_order": [],
            "context_block": "",
            "next_actions": ["先确认 scene_index.json 是否完整，再重新构建 L2。"],
        }

    navigation = payload.get("navigation")
    if isinstance(navigation, dict):
        return {
            "has_navigation": True,
            "active_count": payload.get("active_count", 0),
            "generated_at": payload.get("generated_at"),
            **navigation,
        }

    scenarios = payload.get("scenarios") if isinstance(payload, dict) else []
    if not isinstance(scenarios, list):
        scenarios = []
    scenarios = sorted(
        [item for item in scenarios if isinstance(item, dict)],
        key=lambda item: (item.get("heat") or 0, item.get("evidence_count") or 0, item.get("scenario_id") or 0),
        reverse=True,
    )
    by_type: dict[str, list[dict[str, Any]]] = {}
    for item in scenarios:
        scenario_type = str(item.get("scenario_type") or "general")
        by_type.setdefault(scenario_type, []).append(item)
    top_scenarios = scenarios[:8]
    context_block = "\n".join(
        f"- [{item.get('scenario_id')}] {item.get('title')} ({item.get('scenario_type') or 'general'}, heat={item.get('heat')}, evidence={item.get('evidence_count')})"
        for item in top_scenarios[:5]
    )
    return {
        "has_navigation": bool(top_scenarios),
        "active_count": payload.get("active_count", len(scenarios)) if isinstance(payload, dict) else len(scenarios),
        "generated_at": payload.get("generated_at") if isinstance(payload, dict) else None,
        "top_scenarios": top_scenarios,
        "by_type": by_type,
        "drilldown_order": [item.get("scenario_id") for item in top_scenarios if item.get("scenario_id") is not None],
        "context_block": context_block,
        "next_actions": [
            "先从 top_scenarios 选择最相关场景。",
            "需要证据时按 scenario_id 精确下钻到 L1 memory。",
        ],
    }


def _list_projection_files(directory: Path, pattern: str = "*", limit: int = 20) -> list[dict[str, Any]]:
    """按更新时间倒序列出投影文件，目录不存在时返回空列表。"""
    if not directory.exists():
        return []
    files = [path for path in directory.glob(pattern) if path.is_file()]
    files.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    return [_projection_file_item(path) for path in files[:limit]]


def _with_snapshot_kind(items: list[dict[str, Any]], *, kind: str) -> list[dict[str, Any]]:
    """给 snapshot 文件补充回滚类型和命令提示。

    Demo 不应该通过路径字符串猜这是 scenario 还是 persona；这里在调试数据层
    明确打标签，页面、诊断包和后续外部工具都能复用同一份可执行提示。
    """

    enriched: list[dict[str, Any]] = []
    for item in items:
        next_item = dict(item)
        next_item["kind"] = kind
        command = "scenario-rollback" if kind == "scenario" else "persona-rollback"
        if kind == "persona":
            try:
                payload = json.loads(Path(item["path"]).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = {}
            snapshot_payload = payload.get("payload") if isinstance(payload, dict) and isinstance(payload.get("payload"), dict) else {}
            if snapshot_payload.get("review_required"):
                # Persona high-drift review 不是普通 rollback：它需要人工接受或拒绝
                # proposed_content。这里把 review 元信息提前打好，页面无需再解析 JSON。
                review_status = str(snapshot_payload.get("review_status") or "pending")
                next_item["is_persona_review"] = review_status == "pending"
                next_item["persona_review_status"] = review_status
                next_item["persona_review_accept_command"] = f"memo persona-review --action accept --snapshot-path {item['path']}"
                next_item["persona_review_reject_command"] = f"memo persona-review --action reject --snapshot-path {item['path']}"
                next_item["review_drift_level"] = (snapshot_payload.get("persona_drift") or {}).get("drift_level") if isinstance(snapshot_payload.get("persona_drift"), dict) else None
                next_item["review_proposed_preview"] = str(snapshot_payload.get("proposed_content") or "")[:240]
            else:
                next_item["is_persona_review"] = False
        next_item["rollback_dry_run_command"] = f"memo {command} --snapshot-path {item['path']}"
        next_item["rollback_execute_command"] = f"memo {command} --snapshot-path {item['path']} --execute"
        enriched.append(next_item)
    return enriched


def _snapshot_before_text(snapshot_path: Path) -> tuple[str, dict[str, Any]]:
    """读取 snapshot 里的 before 状态，并转成适合 diff 的文本。

    L2/L3 snapshot 是更新前的旧状态；Demo 里展示 diff 时，需要把这个
    before 和当前 Markdown 投影对照，才能像 Tencent scene_blocks 那样白盒检查。
    """
    try:
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"读取 snapshot 失败：{exc}", {}
    before = payload.get("before") if isinstance(payload, dict) else payload
    if not isinstance(before, dict):
        return json.dumps(before, ensure_ascii=False, indent=2), {}
    if "content" in before:
        return str(before.get("content") or ""), before
    if "summary" in before:
        title = str(before.get("title") or "").strip()
        summary = str(before.get("summary") or "").strip()
        return f"# {title}\n\n## Summary\n\n{summary}\n", before
    return json.dumps(before, ensure_ascii=False, indent=2), before


def _match_current_scenario_projection(before: dict[str, Any], scenario_blocks: list[dict[str, Any]]) -> dict[str, Any] | None:
    """按 scenario_id / title 尝试找到 snapshot 对应的当前场景 Markdown。"""
    scenario_id = before.get("id")
    title = str(before.get("title") or "").strip()
    for item in scenario_blocks:
        name = str(item.get("name") or "")
        preview = str(item.get("preview") or "")
        if scenario_id is not None and (name.startswith(f"{scenario_id}-") or f"scenario_id: {scenario_id}" in preview):
            return item
        if title and (title in name or title in preview):
            return item
    return scenario_blocks[0] if scenario_blocks else None


def _unified_diff_text(before_text: str, after_text: str, *, before_name: str, after_name: str) -> str:
    """生成页面可直接展示的 unified diff 文本。"""
    diff_lines = difflib.unified_diff(
        before_text.splitlines(),
        after_text.splitlines(),
        fromfile=before_name,
        tofile=after_name,
        lineterm="",
    )
    diff_text = "\n".join(diff_lines)
    return diff_text or "当前投影与 snapshot before 内容一致。"


def _build_snapshot_diff_items(
    *,
    scenario_snapshots: list[dict[str, Any]],
    persona_snapshots: list[dict[str, Any]],
    scenario_blocks: list[dict[str, Any]],
    persona_projection: dict[str, Any] | None,
    limit: int,
) -> list[dict[str, Any]]:
    """把 L2/L3 snapshot 转成“旧状态 vs 当前投影”的白盒 diff。

    这不是新的真源，只是调试视图：当 L2 merge 或 persona refresh 后，
    用户可以直接看出本次更新大概改了什么，避免只盯着一坨 JSON。
    """
    diff_items: list[dict[str, Any]] = []
    for item in scenario_snapshots[:limit]:
        snapshot_path = Path(item["path"])
        before_text, before = _snapshot_before_text(snapshot_path)
        current = _match_current_scenario_projection(before, scenario_blocks)
        if current is None:
            after_text = "未找到对应的当前 scenario block，可能已被 merge、归档或删除。"
            after_name = "current/scenario_missing"
        else:
            after_text = str(current.get("preview") or "")
            after_name = f"current/{current.get('name')}"
        diff_items.append(
            {
                "kind": "scenario",
                "name": item["name"],
                "path": item["path"],
                "updated_at": item["updated_at"],
                "diff": _unified_diff_text(
                    before_text,
                    after_text,
                    before_name=f"before/{item['name']}",
                    after_name=after_name,
                ),
            }
        )

    for item in persona_snapshots[:limit]:
        snapshot_path = Path(item["path"])
        before_text, _before = _snapshot_before_text(snapshot_path)
        after_text = str((persona_projection or {}).get("preview") or "未找到当前 persona.md。")
        diff_items.append(
            {
                "kind": "persona",
                "name": item["name"],
                "path": item["path"],
                "updated_at": item["updated_at"],
                "diff": _unified_diff_text(
                    before_text,
                    after_text,
                    before_name=f"before/{item['name']}",
                    after_name="current/persona.md",
                ),
            }
        )
    return diff_items[:limit]


def list_projection_files_for_debug(user_id: str, session_id: str, limit: int = 20) -> dict[str, Any]:
    """读取 Tencent 风格的白盒投影文件。

    这些 Markdown/JSON 文件只是 MySQL 真源的可读镜像，方便人眼检查：
    - scenario_blocks：L2 场景块投影
    - persona：L3 用户画像投影
    - recall_traces：每次 recall 的命中、裁剪和注入过程
    - snapshots：L2/L3 更新前的可回滚快照
    """
    sandbox = Path(get_settings().TARGET_FILE_SANDBOX)
    persona_path = sandbox / "persona" / user_id / "persona.md"
    scene_index_path = sandbox / "scenario_blocks" / user_id / "scene_index.json"
    scene_index = _projection_file_item(scene_index_path) if scene_index_path.exists() else None
    scenario_blocks = _list_projection_files(sandbox / "scenario_blocks" / user_id, "*.md", limit=limit)
    persona_projection = _projection_file_item(persona_path) if persona_path.exists() else None
    scenario_snapshots = _with_snapshot_kind(
        _list_projection_files(sandbox / "snapshots" / "scenarios" / user_id, "*.json", limit=limit),
        kind="scenario",
    )
    persona_snapshots = _with_snapshot_kind(
        _list_projection_files(sandbox / "snapshots" / "personas" / user_id, "*.json", limit=limit),
        kind="persona",
    )
    return {
        "scene_index": scene_index,
        "scene_navigation": _build_scene_navigation_from_index(scene_index),
        "scenario_blocks": scenario_blocks,
        "persona": persona_projection,
        "recall_traces": _list_projection_files(sandbox / "recall_traces" / user_id / session_id, "*.md", limit=limit),
        "task_context_refs": _list_projection_files(sandbox / "task_context" / user_id / session_id / "refs", "*.md", limit=limit),
        "task_context_graph": _projection_file_item(sandbox / "task_context" / user_id / session_id / "task_graph.mmd")
        if (sandbox / "task_context" / user_id / session_id / "task_graph.mmd").exists()
        else None,
        "task_context_summary": build_task_context_summary(user_id=user_id, session_id=session_id, max_nodes=limit),
        "scenario_snapshots": scenario_snapshots,
        "persona_snapshots": persona_snapshots,
        "snapshot_diffs": _build_snapshot_diff_items(
            scenario_snapshots=scenario_snapshots,
            persona_snapshots=persona_snapshots,
            scenario_blocks=scenario_blocks,
            persona_projection=persona_projection,
            limit=limit,
        ),
    }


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
    return _serialize_rows(rows, ["id", "session_id", "user_id", "role", "content", "content_json", "embedding_status", "created_at"])


def list_vector_documents_for_debug(user_id: str, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
    """读取向量文档，并尽量补出它关联事件上的附件真源引用。

    注意：这里读到的是 Milvus 中的检索副本，不是事实真源。
    为了让页面解释“这个向量文档到底对应什么原文”，这里会再按 `sql_id`
    回表到 `memory_events` 补出附件引用等真源元信息。
    """
    rows = get_milvus_index().list_documents(user_id=user_id, session_id=session_id, limit=limit)
    if not rows:
        return []

    event_sql_ids = [
        int(row["sql_id"])
        for row in rows
        if row.get("doc_type") in {"conversation_chunk", "conversation_summary"} and row.get("sql_id") is not None
    ]
    attachment_refs_by_event_id: dict[int, list[dict[str, Any]]] = {}

    if event_sql_ids:
        session_factory = _get_session_factory()
        with session_factory() as db:
            rows = db.execute(
                select(EventAttachment, Attachment)
                .join(Attachment, Attachment.id == EventAttachment.attachment_id)
                .where(EventAttachment.event_id.in_(event_sql_ids))
                .order_by(EventAttachment.event_id.asc(), EventAttachment.position.asc(), EventAttachment.id.asc())
            ).all()
        for link, attachment in rows:
            attachment_refs_by_event_id.setdefault(link.event_id, []).append(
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

    enriched: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if row.get("doc_type") in {"conversation_chunk", "conversation_summary"}:
            item["attachment_refs"] = attachment_refs_by_event_id.get(int(row["sql_id"]), [])
        enriched.append(item)
    return enriched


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
    return _serialize_rows(
        rows,
        [
            "id",
            "user_id",
            "session_id",
            "title",
            "summary",
            "source_memory_ids",
            "scenario_type",
            "heat",
            "evidence_count",
            "last_touched_at",
            "status",
            "embedding_status",
            "updated_at",
        ],
    )


def list_recent_scenario_operations_for_debug(user_id: str, limit: int = 30) -> list[dict[str, Any]]:
    """读取 L2 场景操作审计表。

    这是 `scenario_operations` 的页面入口；如果本地数据库还没跑最新迁移，
    这里返回空列表，让 Demo 继续使用旧的 memo_tasks payload 兜底。
    """
    session_factory = _get_session_factory()
    try:
        with session_factory() as db:
            rows = db.execute(
                select(ScenarioOperation)
                .where(ScenarioOperation.user_id == user_id)
                .order_by(desc(ScenarioOperation.id))
                .limit(limit)
            ).scalars().all()
    except Exception:
        return []
    return _serialize_rows(
        rows,
        [
            "id",
            "user_id",
            "session_id",
            "model_action",
            "effective_action",
            "reason",
            "target_scenario_id",
            "model_scenario_id",
            "source_memory_ids",
            "merge_scenario_ids",
            "absorbed_scenario_ids",
            "operation_payload",
            "created_at",
        ],
    )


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
            "last_l1_memory_id",
            "last_l2_scenario_id",
            "last_persona_id",
            "last_l1_event_id",
            "last_l1_turn_id",
            "last_l2_memory_id",
            "last_l3_scenario_id",
            "last_failed_stage",
            "last_error_message",
            "updated_at",
        ],
    )[0]


def build_pipeline_checkpoint_summary(
    pipeline_state: dict[str, Any] | None,
    schedule_snapshot: dict[str, Any],
) -> dict[str, Any]:
    """把流水线 checkpoint 翻译成页面能直接读懂的摘要。"""
    return build_pipeline_stage_snapshot(pipeline_state, schedule_snapshot)


def build_task_recovery_summary(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """把 memo_tasks 的恢复风险整理成 checkpoint 面板可读摘要。

    Tencent 风格的 pipeline 不是只看产物游标，也会关心任务是否 stuck。
    这里不直接操作队列，只解释当前任务表：worker 启动时会补偿 queued/pending，
    running 如果残留会被恢复逻辑标记失败，用户据此能判断该重启 worker 还是看错误。
    """
    status_counts: dict[str, int] = {}
    active_tasks: list[dict[str, Any]] = []
    failed_tasks: list[dict[str, Any]] = []
    l2_checkpoint_skips: list[dict[str, Any]] = []
    l1_quality_history: list[dict[str, Any]] = []
    l2_quality_history: list[dict[str, Any]] = []
    l3_quality_history: list[dict[str, Any]] = []
    checkpoint_outcomes: dict[str, list[dict[str, Any]]] = {"l1": [], "l2": [], "l3": []}
    for task in tasks:
        status = str(task.get("status") or "unknown")
        payload = task.get("payload") if isinstance(task.get("payload"), dict) else {}
        status_counts[status] = status_counts.get(status, 0) + 1
        if task.get("task_type") == "extract_l1":
            metrics = payload.get("quality_metrics") if isinstance(payload, dict) else {}
            l1_quality = metrics.get("l1_quality_summary") if isinstance(metrics, dict) else None
            if isinstance(l1_quality, dict):
                # L1 质量摘要来自 worker 写入的 memo_tasks.payload，不是 Demo 自己猜。
                # 这样页面能直接看出本轮 L1 是成功插入、过滤、重复，还是空跑。
                l1_quality_history.append(
                    {
                        "id": task.get("id"),
                        "status": status,
                        "updated_at": task.get("updated_at"),
                        "quality_status": l1_quality.get("status"),
                        "next_action": l1_quality.get("next_action"),
                        "raw_candidate_count": l1_quality.get("raw_candidate_count"),
                        "filtered_count": l1_quality.get("filtered_count"),
                        "duplicate_skipped_count": l1_quality.get("duplicate_skipped_count"),
                        "inserted_count": l1_quality.get("inserted_count"),
                        "scene_hint_coverage_rate": l1_quality.get("scene_hint_coverage_rate"),
                        "scene_hint_l2_ready": l1_quality.get("scene_hint_l2_ready"),
                    }
                )
                # L1 的 checkpoint 有两层含义：任务会消费输入游标，但只有 inserted_count > 0
                # 才代表真的产生了可供 L2 使用的新 atom。这里把两者分开，避免“done=沉淀成功”的误读。
                inserted_count = int(l1_quality.get("inserted_count") or 0)
                checkpoint_outcomes["l1"].append(
                    {
                        "id": task.get("id"),
                        "task_status": status,
                        "updated_at": task.get("updated_at"),
                        "checkpoint_status": (
                            "output_advanced"
                            if inserted_count > 0
                            else "input_consumed_no_new_l1"
                        ),
                        "input_checkpoint_advanced": status == "done",
                        "business_output_advanced": inserted_count > 0,
                        "skip_reason": None if inserted_count > 0 else l1_quality.get("status"),
                        "next_action": l1_quality.get("next_action"),
                    }
                )
        if task.get("task_type") == "build_l2":
            metrics = payload.get("quality_metrics") if isinstance(payload, dict) else {}
            l2_quality = metrics.get("l2_quality_summary") if isinstance(metrics, dict) else None
            if "l2_checkpoint_advanced" in payload:
                l2_checkpoint_advanced = bool(payload.get("l2_checkpoint_advanced"))
                checkpoint_outcomes["l2"].append(
                    {
                        "id": task.get("id"),
                        "task_status": status,
                        "updated_at": task.get("updated_at"),
                        "checkpoint_status": "advanced" if l2_checkpoint_advanced else "skipped",
                        "checkpoint_advanced": l2_checkpoint_advanced,
                        "skip_reason": payload.get("checkpoint_skip_reason"),
                        "built_count": payload.get("built_count", 0),
                        "updated_count": payload.get("updated_count", 0),
                        "merged_count": payload.get("merged_count", 0),
                        "next_action": (
                            "continue_to_persona"
                            if l2_checkpoint_advanced
                            else "keep_l1_cursor_for_future_l2_retry"
                        ),
                    }
                )
            if isinstance(l2_quality, dict):
                l2_evolution = (
                    metrics.get("l2_evolution_summary")
                    if isinstance(metrics.get("l2_evolution_summary"), dict)
                    else {}
                )
                l2_governance = (
                    metrics.get("l2_governance_summary")
                    if isinstance(metrics.get("l2_governance_summary"), dict)
                    else {}
                )
                scene_hint_groups = metrics.get("scene_hint_groups") if isinstance(metrics.get("scene_hint_groups"), list) else []
                scene_hint_quality = (
                    metrics.get("scene_hint_quality_summary")
                    if isinstance(metrics.get("scene_hint_quality_summary"), dict)
                    else {}
                )
                ungrouped = [group for group in scene_hint_groups if str(group.get("scene_hint") or "") == "未分组"]
                max_group_memory_count = max(
                    [int(group.get("memory_count") or 0) for group in scene_hint_groups if isinstance(group, dict)] or [0]
                )
                # L2 质量摘要同样来自 worker payload。它解释“场景层有没有真实演化”，
                # 避免页面只看到 build_l2 done，却不知道是 create/update/merge 还是被护栏跳过。
                # scene_hint 分组是 L1 -> L2 的关键交接面：分组越清楚，L2 越不容易碎片化。
                built_count = l2_quality.get("built_count")
                updated_count = l2_quality.get("updated_count")
                merged_count = l2_quality.get("merged_count")
                prevented_duplicate_create_count = l2_quality.get("prevented_duplicate_create_count")
                l2_quality_history.append(
                    {
                        "id": task.get("id"),
                        "status": status,
                        "updated_at": task.get("updated_at"),
                        "quality_status": l2_quality.get("status"),
                        "next_action": l2_quality.get("next_action"),
                        "effective_change_count": l2_quality.get("effective_change_count"),
                        "built_count": built_count,
                        "updated_count": updated_count,
                        "merged_count": merged_count,
                        "system_override_count": l2_quality.get("system_override_count"),
                        "prevented_duplicate_create_count": prevented_duplicate_create_count,
                        # 这是一眼能看懂的 Tencent L2 主链动作摘要：本轮到底是在
                        # create、update、merge，还是主要被重复场景护栏拦住。
                        "action_mix": (
                            f"create={built_count or 0} "
                            f"update={updated_count or 0} "
                            f"merge={merged_count or 0} "
                            f"guard={prevented_duplicate_create_count or 0}"
                        ),
                        "create_to_update_or_merge_rate": l2_quality.get("create_to_update_or_merge_rate"),
                        # evolution 摘要把 Tencent L2 主干能力收成状态灯：
                        # 是否有 update/merge、snapshot、投影、重复 create 拦截。
                        "evolution_status": l2_evolution.get("status"),
                        "evolution_next_action": l2_evolution.get("next_action"),
                        "tencent_l2_ready": l2_evolution.get("tencent_l2_ready"),
                        "has_update_or_merge": l2_evolution.get("has_update_or_merge"),
                        "snapshot_ready": l2_evolution.get("snapshot_ready"),
                        "projection_written": l2_evolution.get("projection_written"),
                        "workspace_has_index": l2_evolution.get("workspace_has_index"),
                        "workspace_block_count": l2_evolution.get("workspace_block_count"),
                        "duplicate_prevention_record_count": l2_evolution.get("duplicate_prevention_record_count"),
                        "evolution_checklist": l2_evolution.get("checklist"),
                        # governance 摘要专门解释 L2 是否还在重复 create，或是否应该先 merge 旧场景。
                        "governance_status": l2_governance.get("status"),
                        "governance_next_action": l2_governance.get("next_action"),
                        "recommended_merge_group_count": l2_governance.get("recommended_merge_group_count"),
                        "needs_merge": l2_governance.get("needs_merge"),
                        "governance_needs_attention": l2_governance.get("needs_attention"),
                        "scene_hint_quality_status": scene_hint_quality.get("status"),
                        "scene_hint_next_action": scene_hint_quality.get("next_action"),
                        "scene_hint_coverage_rate": scene_hint_quality.get("scene_hint_coverage_rate"),
                        "scene_hint_l2_ready": scene_hint_quality.get("l2_ready"),
                        "scene_hint_group_count": scene_hint_quality.get("scene_hint_group_count", len(scene_hint_groups)),
                        "ungrouped_scene_hint_count": scene_hint_quality.get("ungrouped_scene_hint_count", len(ungrouped)),
                        "max_scene_hint_group_memory_count": scene_hint_quality.get(
                            "max_scene_hint_group_memory_count",
                            max_group_memory_count,
                        ),
                        "scene_hint_groups": scene_hint_groups[:5],
                    }
                )
        if task.get("task_type") == "refresh_persona":
            metrics = payload.get("quality_metrics") if isinstance(payload, dict) else {}
            if "l3_checkpoint_advanced" in payload:
                l3_checkpoint_advanced = bool(payload.get("l3_checkpoint_advanced"))
                checkpoint_outcomes["l3"].append(
                    {
                        "id": task.get("id"),
                        "task_status": status,
                        "updated_at": task.get("updated_at"),
                        "checkpoint_status": "advanced" if l3_checkpoint_advanced else "skipped",
                        "checkpoint_advanced": l3_checkpoint_advanced,
                        "skip_reason": payload.get("checkpoint_skip_reason"),
                        "result_status": payload.get("status"),
                        "persona_id": payload.get("persona_id"),
                        "next_action": (
                            "use_active_persona_in_recall"
                            if l3_checkpoint_advanced
                            else "review_persona_or_wait_for_stable_l2"
                        ),
                    }
                )
            if isinstance(metrics, dict):
                # L3 质量摘要解释 persona 是否真的刷新，还是因为相似、无来源或漂移过大被保护。
                # 这对应 Tencent 风格的“高层画像可检查”，避免 refresh_persona done 但用户看不出发生了什么。
                persona_drift = metrics.get("persona_drift") if isinstance(metrics.get("persona_drift"), dict) else {}
                scene_workspace = metrics.get("scene_workspace") if isinstance(metrics.get("scene_workspace"), dict) else {}
                source_policy_summary = (
                    metrics.get("source_policy_summary")
                    if isinstance(metrics.get("source_policy_summary"), dict)
                    else {}
                )
                skipped_reason = metrics.get("skipped_reason")
                result_status = payload.get("status")
                if skipped_reason == "persona_drift_needs_review" or result_status == "needs_review":
                    quality_status = "needs_review"
                    next_action = "review_persona_snapshot_before_accepting"
                elif skipped_reason == "vector_similar_to_active_persona" or result_status == "skipped_similar":
                    quality_status = "deduped"
                    next_action = "no_new_persona_needed"
                elif result_status in {"no_source_data", "empty_persona"}:
                    quality_status = "empty"
                    next_action = "wait_for_stable_l2_scenarios"
                elif result_status == "done" or payload.get("persona_id") is not None:
                    quality_status = "refreshed"
                    next_action = "use_active_persona_in_recall"
                else:
                    quality_status = result_status or "unknown"
                    next_action = "inspect_refresh_persona_payload"
                quality_record = {
                        "id": task.get("id"),
                        "status": status,
                        "updated_at": task.get("updated_at"),
                        "quality_status": quality_status,
                        "next_action": next_action,
                        "result_status": result_status,
                        "source_mode": metrics.get("source_mode"),
                        "source_decision": metrics.get("source_decision"),
                        "selected_scenario_count": metrics.get("selected_scenario_count"),
                        "selected_scenario_ids": metrics.get("selected_scenario_ids") or [],
                        "selected_scenario_titles": metrics.get("selected_scenario_titles") or [],
                        "selected_scenario_summaries": metrics.get("selected_scenario_summaries") or [],
                        "selected_memory_count": metrics.get("selected_memory_count", metrics.get("source_memory_count")),
                        "l3_uses_l2_primary": metrics.get("l3_uses_l2_primary"),
                        "memory_fallback_used": metrics.get("memory_fallback_used"),
                        "scene_index_exists": scene_workspace.get("scene_index_exists"),
                        "scene_block_count": scene_workspace.get("scene_block_count"),
                        "scene_block_ids": scene_workspace.get("scene_block_ids") or [],
                        "scene_workspace_error_count": scene_workspace.get("scene_workspace_error_count"),
                        "drift_level": persona_drift.get("drift_level"),
                        "drift_needs_attention": persona_drift.get("needs_attention"),
                        "skipped_reason": skipped_reason,
                        "review_snapshot_path": metrics.get("review_snapshot_path"),
                        # L3 checkpoint 与任务 status 分开展示：任务执行完成不代表 persona 已被安全采纳。
                        "l3_checkpoint_advanced": payload.get("l3_checkpoint_advanced"),
                        "checkpoint_skip_reason": payload.get("checkpoint_skip_reason"),
                    }
                if source_policy_summary:
                    quality_record["source_policy_summary"] = source_policy_summary
                l3_quality_history.append(quality_record)
        if status in {"queued", "pending", "running"}:
            active_tasks.append(
                {
                    "id": task.get("id"),
                    "task_type": task.get("task_type"),
                    "status": status,
                    "updated_at": task.get("updated_at"),
                }
            )
        if status == "failed":
            failed_tasks.append(
                {
                    "id": task.get("id"),
                    "task_type": task.get("task_type"),
                    "error_message": task.get("error_message"),
                    "updated_at": task.get("updated_at"),
                }
            )
        # L2 任务 done 但 checkpoint 未推进，通常表示本轮没有有效场景产物。
        # 这不是失败，但必须显式展示，否则用户会误以为 L2 已经沉淀了新场景。
        if (
            task.get("task_type") == "build_l2"
            and status == "done"
            and payload.get("l2_checkpoint_advanced") is False
        ):
            l2_checkpoint_skips.append(
                {
                    "id": task.get("id"),
                    "status": status,
                    "checkpoint_skip_reason": payload.get("checkpoint_skip_reason") or "unknown",
                    "built_count": payload.get("built_count", 0),
                    "updated_count": payload.get("updated_count", 0),
                    "merged_count": payload.get("merged_count", 0),
                    "updated_at": task.get("updated_at"),
                }
            )

    next_actions: list[str] = []
    if status_counts.get("running"):
        next_actions.append("存在 running 任务；如果 worker 已重启，它会在启动恢复阶段被收口为 failed，避免假运行。")
    if status_counts.get("queued") or status_counts.get("pending"):
        next_actions.append("存在 queued/pending 任务；确认 RQ worker 正在运行，worker 启动会尝试重新入队这些任务。")
    if failed_tasks:
        next_actions.append("存在 failed 任务；优先查看 error_message，再决定重试 extract_l1 / build_l2 / refresh_persona。")
    latest_l1_quality = l1_quality_history[0] if l1_quality_history else None
    if latest_l1_quality and latest_l1_quality.get("quality_status") in {"empty", "filtered", "duplicates", "skipped"}:
        next_actions.append(
            "最近 extract_l1 没有写入新 L1；查看 latest_l1_quality 判断是空结果、过滤、重复还是其他跳过。"
        )
    latest_l2_quality = l2_quality_history[0] if l2_quality_history else None
    if latest_l2_quality and latest_l2_quality.get("quality_status") in {"empty", "rejected", "deduped", "skipped"}:
        next_actions.append(
            "最近 build_l2 没有产生新场景演化；查看 latest_l2_quality 判断是空结果、证据不足、重复拦截还是护栏跳过。"
        )
    latest_l3_quality = l3_quality_history[0] if l3_quality_history else None
    if latest_l3_quality and latest_l3_quality.get("quality_status") in {"empty", "deduped", "needs_review"}:
        next_actions.append(
            "最近 refresh_persona 没有直接生成新画像；查看 latest_l3_quality 判断是无来源、相似跳过，还是漂移过大需要人工检查。"
        )
    if latest_l3_quality and latest_l3_quality.get("l3_checkpoint_advanced") is False:
        next_actions.append(
            "最近 refresh_persona 没有推进 L3 checkpoint；这通常表示 persona 为空、漂移需 review，或没有可采纳的新画像。"
        )
    if l2_checkpoint_skips:
        next_actions.append("最近 build_l2 没有推进 checkpoint；这通常表示没有有效场景变更，L1 输入游标仍保留，后续可继续补偿。")
    checkpoint_outcome_summary = _build_checkpoint_outcome_summary(checkpoint_outcomes)
    if checkpoint_outcome_summary["needs_attention"]:
        next_actions.extend(checkpoint_outcome_summary["next_actions"])
    if not next_actions:
        next_actions.append("最近任务表没有明显卡住状态。")

    return {
        "status_counts": dict(sorted(status_counts.items())),
        "active_task_count": len(active_tasks),
        "failed_task_count": len(failed_tasks),
        "l2_checkpoint_skip_count": len(l2_checkpoint_skips),
        "latest_l1_quality": latest_l1_quality,
        "l1_quality_history": l1_quality_history[:10],
        "latest_l2_quality": latest_l2_quality,
        "l2_quality_history": l2_quality_history[:10],
        "latest_l3_quality": latest_l3_quality,
        "l3_quality_history": l3_quality_history[:10],
        "active_tasks": active_tasks[:10],
        "failed_tasks": failed_tasks[:10],
        "l2_checkpoint_skips": l2_checkpoint_skips[:10],
        "checkpoint_outcome_summary": checkpoint_outcome_summary,
        "needs_attention": bool(active_tasks or failed_tasks or checkpoint_outcome_summary["needs_attention"]),
        "next_actions": next_actions,
    }


def _build_checkpoint_outcome_summary(
    checkpoint_outcomes: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """汇总 L1/L2/L3 最近 checkpoint 结果。

    Demo 里保留这个薄包装，是为了少改调用点；真正的判断逻辑已经收口到
    `app.memo.pipeline.summarize_pipeline_checkpoint_outcomes`，避免 Service
    和 Demo 对“task done 是否等于 checkpoint advanced”各解释一套。
    """

    return summarize_pipeline_checkpoint_outcomes(checkpoint_outcomes)


def build_shutdown_flush_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    """把 HostAdapter shutdown flush 事件整理成 Demo 可读摘要。

    HostAdapter 在关闭宿主时如果发现后台任务还没收口，会写入
    `agent_error(stage=shutdown_flush)`。Demo 不应该要求用户翻原始事件，
    所以这里把 flush_report 提炼成“是否安全、还有多少任务、下一步做什么”。
    """
    flush_events: list[dict[str, Any]] = []
    for event in events:
        if event.get("event_type") != "agent_error":
            continue
        content_json = event.get("content_json") if isinstance(event.get("content_json"), dict) else {}
        if content_json.get("stage") != "shutdown_flush":
            continue
        flush_report = content_json.get("flush_report") if isinstance(content_json.get("flush_report"), dict) else {}
        active_tasks = flush_report.get("active_tasks")
        failed_tasks = flush_report.get("failed_tasks")
        flush_events.append(
            {
                "event_id": event.get("id"),
                "created_at": event.get("created_at"),
                "error_message": event.get("error_message"),
                "can_shutdown_safely": bool(flush_report.get("can_shutdown_safely")),
                "task_status_counts": flush_report.get("task_status_counts") or {},
                "active_task_count": len(active_tasks) if isinstance(active_tasks, list) else 0,
                "failed_task_count": len(failed_tasks) if isinstance(failed_tasks, list) else 0,
                "warnings": flush_report.get("warnings") or [],
                "next_actions": flush_report.get("next_actions") or [],
                "actions_executed": flush_report.get("actions_executed") or [],
                "wait_result": flush_report.get("wait_result"),
                "pipeline_state": flush_report.get("pipeline_state") or {},
            }
        )

    latest = flush_events[0] if flush_events else None
    next_actions: list[str] = []
    if latest is None:
        next_actions.append("当前 session 没有 shutdown flush 异常事件。")
    else:
        if latest.get("active_task_count"):
            next_actions.append("宿主关闭时仍有 active task；确认 RQ worker 是否继续运行，必要时重启 worker 触发 recovery。")
        if latest.get("failed_task_count"):
            next_actions.append("宿主关闭时已有 failed task；优先查看 memo_tasks.error_message 后再重试对应阶段。")
        if latest.get("next_actions"):
            next_actions.extend(str(item) for item in latest["next_actions"])
        if not next_actions:
            next_actions.append("发现 shutdown flush 事件，但报告里没有额外恢复动作；检查原始 Capture Events。")

    return {
        "has_shutdown_flush_issue": bool(flush_events),
        "event_count": len(flush_events),
        "latest": latest,
        "events": flush_events[:10],
        "needs_attention": bool(flush_events),
        "next_actions": next_actions,
    }


def build_scenario_operation_timeline(
    tasks: list[dict[str, Any]],
    *,
    operations: list[dict[str, Any]] | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """提炼 L2 场景操作时间线。

    新版本优先读取 `scenario_operations` 表；旧数据或未迁移环境下，继续从
    build_l2 任务 payload 里的 `scenario_action_records` 兜底。
    """
    records: list[dict[str, Any]] = []
    summary_by_effective_action: dict[str, int] = {}
    summary_by_reason: dict[str, int] = {}
    override_count = 0

    if operations:
        for operation in operations[:limit]:
            payload = operation.get("operation_payload") if isinstance(operation.get("operation_payload"), dict) else {}
            effective_action = str(operation.get("effective_action") or payload.get("effective_action") or "unknown")
            reason = str(operation.get("reason") or payload.get("reason") or "unknown")
            summary_by_effective_action[effective_action] = summary_by_effective_action.get(effective_action, 0) + 1
            summary_by_reason[reason] = summary_by_reason.get(reason, 0) + 1
            if payload.get("system_overrode_model_action"):
                override_count += 1
            source_memory_ids = operation.get("source_memory_ids") or []
            merge_scenario_ids = operation.get("merge_scenario_ids") or []
            absorbed_scenario_ids = operation.get("absorbed_scenario_ids") or []
            records.append(
                {
                    "source": "scenario_operations",
                    "operation_id": operation.get("id"),
                    "created_at": operation.get("created_at"),
                    "model_action": operation.get("model_action"),
                    "effective_action": effective_action,
                    "reason": reason,
                    "target_scenario_id": operation.get("target_scenario_id"),
                    "model_scenario_id": operation.get("model_scenario_id"),
                    "source_memory_ids": source_memory_ids,
                    "merge_scenario_ids": merge_scenario_ids,
                    "absorbed_scenario_ids": absorbed_scenario_ids,
                    "transition_summary": _scenario_timeline_transition_summary(
                        model_action=str(operation.get("model_action") or "unknown"),
                        effective_action=effective_action,
                        reason=reason,
                        title=payload.get("title"),
                        override=bool(payload.get("system_overrode_model_action")),
                    ),
                    "evidence_summary": _scenario_timeline_evidence_summary(
                        source_memory_ids=source_memory_ids,
                        merge_scenario_ids=merge_scenario_ids,
                        absorbed_scenario_ids=absorbed_scenario_ids,
                        operation_payload=payload,
                    ),
                    "drift_hint": _scenario_timeline_drift_hint(
                        effective_action,
                        reason,
                        bool(payload.get("system_overrode_model_action")),
                    ),
                    "operation_payload": payload,
                }
            )
        tasks = []

    for task in sorted(tasks, key=lambda item: item.get("id") or 0, reverse=True):
        if len(records) >= limit:
            break
        if task.get("task_type") != "build_l2":
            continue
        payload = task.get("payload") if isinstance(task.get("payload"), dict) else {}
        metrics = payload.get("quality_metrics") if isinstance(payload, dict) else {}
        action_records = metrics.get("scenario_action_records") if isinstance(metrics, dict) else None
        if not isinstance(action_records, list):
            continue
        for action in action_records:
            if not isinstance(action, dict):
                continue
            effective_action = str(action.get("effective_action") or "unknown")
            reason = str(action.get("reason") or "unknown")
            summary_by_effective_action[effective_action] = summary_by_effective_action.get(effective_action, 0) + 1
            summary_by_reason[reason] = summary_by_reason.get(reason, 0) + 1
            if action.get("system_overrode_model_action"):
                override_count += 1
            source_memory_ids = action.get("source_memory_ids") or []
            merge_scenario_ids = action.get("merge_scenario_ids") or []
            absorbed_scenario_ids = action.get("absorbed_scenario_ids") or []
            records.append(
                {
                    "source": "memo_tasks_payload",
                    "task_id": task.get("id"),
                    "task_status": task.get("status"),
                    "updated_at": task.get("updated_at"),
                    **action,
                    "transition_summary": _scenario_timeline_transition_summary(
                        model_action=str(action.get("model_action") or "unknown"),
                        effective_action=effective_action,
                        reason=reason,
                        title=action.get("title"),
                        override=bool(action.get("system_overrode_model_action")),
                    ),
                    "evidence_summary": _scenario_timeline_evidence_summary(
                        source_memory_ids=source_memory_ids,
                        merge_scenario_ids=merge_scenario_ids,
                        absorbed_scenario_ids=absorbed_scenario_ids,
                        operation_payload=action,
                    ),
                    "drift_hint": _scenario_timeline_drift_hint(
                        effective_action,
                        reason,
                        bool(action.get("system_overrode_model_action")),
                    ),
                }
            )
            if len(records) >= limit:
                break
        if len(records) >= limit:
            break

    next_actions: list[str] = []
    if override_count:
        next_actions.append("存在系统纠偏：模型动作被改写为实际 update/merge/skipped，优先检查 reason 是否符合预期。")
    if summary_by_effective_action.get("create", 0) > summary_by_effective_action.get("update", 0) + summary_by_effective_action.get("merge", 0):
        next_actions.append("create 多于 update/merge，后续要留意 L2 是否开始膨胀。")
    if not records:
        next_actions.append("最近还没有 L2 场景操作记录；需要先完成一次 build_l2。")
    elif not next_actions:
        next_actions.append("最近 L2 操作记录正常，场景演化可追踪。")

    return {
        "record_count": len(records),
        "system_override_count": override_count,
        "by_effective_action": dict(sorted(summary_by_effective_action.items())),
        "by_reason": dict(sorted(summary_by_reason.items())),
        "records": records,
        "needs_attention": bool(override_count or summary_by_effective_action.get("create", 0) > summary_by_effective_action.get("update", 0) + summary_by_effective_action.get("merge", 0)),
        "next_actions": next_actions,
    }


def _scenario_timeline_transition_summary(
    *,
    model_action: str,
    effective_action: str,
    reason: str,
    title: object,
    override: bool,
) -> str:
    """给 Demo 生成一行 L2 场景演化说明，避免用户只能看裸 JSON。"""
    title_text = f"《{title}》" if title else "当前场景"
    if effective_action == "create":
        return f"创建新场景 {title_text}，原因：{reason}。"
    if effective_action == "update":
        prefix = f"模型建议 {model_action}，系统改为 update；" if override else "更新已有场景；"
        return f"{prefix}{title_text} 继续吸收同主题证据，原因：{reason}。"
    if effective_action == "merge":
        prefix = f"模型建议 {model_action}，系统执行 merge；" if override else "合并场景；"
        return f"{prefix}{title_text} 与相似场景收敛，原因：{reason}。"
    if effective_action in {"rejected", "skipped"}:
        return f"未写入场景 {title_text}，动作={effective_action}，原因：{reason}。"
    return f"场景动作 {model_action}->{effective_action}，原因：{reason}。"


def _scenario_timeline_evidence_summary(
    *,
    source_memory_ids: object,
    merge_scenario_ids: object,
    absorbed_scenario_ids: object,
    operation_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把 L2 操作涉及的 memory/scenario id 整理成 Demo 可下钻结构。"""

    def _as_int_list(value: object) -> list[int]:
        return [item for item in value if isinstance(item, int)] if isinstance(value, list) else []

    source_ids = _as_int_list(source_memory_ids)
    merge_ids = _as_int_list(merge_scenario_ids)
    absorbed_ids = _as_int_list(absorbed_scenario_ids)
    payload = operation_payload or {}
    absorbed_details = _scenario_timeline_absorbed_details(payload)
    explicit_absorbed_source_ids = _as_int_list(payload.get("absorbed_source_memory_ids"))
    absorbed_source_ids = explicit_absorbed_source_ids or sorted(
        {
            memory_id
            for detail in absorbed_details
            for memory_id in detail.get("source_memory_ids", [])
            if isinstance(memory_id, int)
        }
    )
    absorbed_snapshot_paths = [
        path for path in payload.get("absorbed_snapshot_paths", []) if isinstance(path, str)
    ]
    return {
        "source_memory_count": len(source_ids),
        "source_memory_ids": source_ids,
        "merge_scenario_ids": merge_ids,
        "absorbed_scenario_ids": absorbed_ids,
        # merge 的关键不是只知道吸收了哪些场景 id，还要能看到旧场景的摘要和证据。
        # 这些字段来自 operation_payload，不是新真源，只是 L2 白盒时间线的可读镜像。
        "absorbed_source_memory_ids": absorbed_source_ids,
        "absorbed_scenarios": absorbed_details,
        "absorbed_snapshot_paths": absorbed_snapshot_paths,
        "merge_quality_summary": _scenario_timeline_merge_quality_summary(
            absorbed_scenario_ids=absorbed_ids,
            absorbed_scenarios=absorbed_details,
            absorbed_source_memory_ids=absorbed_source_ids,
            absorbed_snapshot_paths=absorbed_snapshot_paths,
        ),
        "next_drilldown": {
            "memory_ids": sorted(set(source_ids + absorbed_source_ids)),
            "scenario_ids": sorted(set(merge_ids + absorbed_ids)),
        },
    }


def _scenario_timeline_merge_quality_summary(
    *,
    absorbed_scenario_ids: list[int],
    absorbed_scenarios: list[dict[str, Any]],
    absorbed_source_memory_ids: list[int],
    absorbed_snapshot_paths: list[str],
) -> dict[str, Any]:
    """判断一次 L2 merge 是否具备可审计证据。

    Tencent 主干里，L2 merge 不能只是把几条 summary 合并掉；它必须能解释
    被吸收场景原来的标题、摘要、L1 证据和回滚 snapshot。这里生成一个
    Demo 可读状态，帮助用户一眼判断 merge 是“可下钻”的，还是缺证据。
    """

    if not absorbed_scenario_ids:
        return {
            "status": "not_merge",
            "is_auditable": True,
            "missing": [],
            "next_action": "该操作不是 merge；无需检查 absorbed 场景。",
        }

    missing: list[str] = []
    if len(absorbed_scenarios) < len(absorbed_scenario_ids):
        missing.append("absorbed_scenario_old_state")
    if not absorbed_source_memory_ids:
        missing.append("absorbed_source_memory_ids")
    if len(absorbed_snapshot_paths) < len(absorbed_scenario_ids):
        missing.append("absorbed_snapshot_paths")

    if missing:
        status = "incomplete"
        next_action = "merge 审计信息不完整；优先检查 scenario_operations.operation_payload 和 snapshot 写入链路。"
    else:
        status = "auditable"
        next_action = "merge 具备旧状态、证据和 snapshot，可沿 scenario_ids/memory_ids 下钻检查。"

    return {
        "status": status,
        "is_auditable": not missing,
        "absorbed_scenario_count": len(absorbed_scenario_ids),
        "absorbed_detail_count": len(absorbed_scenarios),
        "absorbed_source_memory_count": len(absorbed_source_memory_ids),
        "absorbed_snapshot_count": len(absorbed_snapshot_paths),
        "missing": missing,
        "next_action": next_action,
    }


def _scenario_timeline_absorbed_details(operation_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """提取 merge 被吸收场景的旧状态摘要。

    L2 场景 merge 的风险在于“误合并”。所以时间线需要把被吸收场景的旧 title、
    summary、source_memory_ids 展开给人看，方便沿 memory/event 继续下钻。
    """
    absorbed = operation_payload.get("absorbed_scenarios")
    if not isinstance(absorbed, list):
        return []
    details: list[dict[str, Any]] = []
    for item in absorbed:
        if not isinstance(item, dict):
            continue
        source_memory_ids = [value for value in item.get("source_memory_ids", []) if isinstance(value, int)]
        summary = str(item.get("summary") or "")
        details.append(
            {
                "scenario_id": item.get("scenario_id"),
                "title": item.get("title"),
                "summary_preview": summary[:160],
                "source_memory_ids": source_memory_ids,
                "source_memory_count": len(source_memory_ids),
                "evidence_count": item.get("evidence_count"),
            }
        )
    return details


def _scenario_timeline_drift_hint(effective_action: str, reason: str, override: bool) -> str:
    """给 Demo 的 L2 时间线补风险提示，帮助观察场景膨胀/误合并。"""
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


def build_debug_snapshot(session_id: str, user_id: str) -> dict[str, Any]:
    """一次性读取页面右侧所有调试面板需要的数据。"""
    pipeline_state = get_pipeline_state_for_debug(session_id=session_id, user_id=user_id)
    pipeline_schedule = build_pipeline_schedule_snapshot(type("PipelineStateView", (), pipeline_state or {})())
    pipeline_checkpoint_summary = build_pipeline_checkpoint_summary(pipeline_state, pipeline_schedule)
    settings = get_settings()
    tasks = list_recent_tasks_for_debug(session_id=session_id, user_id=user_id)
    task_stage_snapshot = build_pipeline_task_stage_snapshot(tasks)
    pipeline_recovery_plan = build_pipeline_recovery_plan(pipeline_checkpoint_summary, task_stage_snapshot)
    scenarios = list_recent_scenarios_for_debug(user_id=user_id)
    scenario_operations = list_recent_scenario_operations_for_debug(user_id=user_id)
    events = list_recent_events_for_debug(session_id=session_id, user_id=user_id)
    return {
        "model_routes": get_all_text_model_configs(),
        "recall_config": settings.recall_config_snapshot,
        "long_text_summary_budget": get_long_text_summary_budget_snapshot(),
        "vector_documents": list_vector_documents_for_debug(user_id=user_id, session_id=session_id, limit=50),
        "events": events,
        "attachments": list_recent_attachments_for_debug(session_id=session_id, user_id=user_id),
        "event_chunks": list_recent_event_chunks_for_debug(session_id=session_id, user_id=user_id),
        "projection_files": list_projection_files_for_debug(user_id=user_id, session_id=session_id),
        "conversations": list_recent_conversations_for_debug(session_id=session_id),
        "memories": list_recent_memories_for_debug(user_id=user_id, session_id=session_id),
        "scenarios": scenarios,
        "scenario_operations": scenario_operations,
        "scenario_inflation_diagnostics": build_scenario_inflation_diagnostics(scenarios),
        "persona": get_active_persona_for_debug(user_id=user_id),
        "tasks": tasks,
        "task_recovery_summary": build_task_recovery_summary(tasks),
        "shutdown_flush_summary": build_shutdown_flush_summary(events),
        "scenario_operation_timeline": build_scenario_operation_timeline(tasks, operations=scenario_operations),
        "pipeline_state": pipeline_state,
        "pipeline_schedule": pipeline_schedule,
        "pipeline_checkpoint_summary": pipeline_checkpoint_summary,
        "pipeline_task_stage_snapshot": task_stage_snapshot,
        "pipeline_recovery_plan": pipeline_recovery_plan,
    }
