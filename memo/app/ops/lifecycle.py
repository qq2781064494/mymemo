"""memo 生命周期管理：清理用户/会话数据与索引副本。

这一层对齐 TencentDB-Agent-Memory 的 retention / cleanup 思路，但先做最小安全版：
- 默认 dry-run，只统计将要清理的 MySQL / Milvus / sandbox 对象
- 真正执行时才删除
- session 级清理只删除该 session 相关对象，避免误删用户级 persona/scenario 投影

注意：这里是运维治理，不定义长期记忆主链语义。
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from sqlalchemy import delete
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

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
from app.db.models.task import MemoTask
from app.integrations.keyword_index import delete_by_scope as delete_keyword_docs_by_scope
from app.integrations.keyword_index import list_documents as list_keyword_docs
from app.integrations.milvus import get_milvus_index


def _limited_items(items: list[Any], limit: int = 50) -> dict[str, Any]:
    """把孤儿对象列表裁剪成可展示摘要，避免 Demo/CLI 输出过大。"""
    return {
        "count": len(items),
        "items": items[:limit],
        "truncated": len(items) > limit,
    }


def build_retention_policy_snapshot() -> dict[str, Any]:
    """返回当前 memo 的保留/归档策略说明。

    这不是数据库真源，也不是动态配置中心；它是 Demo 和诊断包可读的
    生命周期口径，避免用户误把“归档向量索引”理解成“删除原始上下文”。
    后续如果做成正式产品，可以把这些策略迁到 Settings 或管理后台。
    """
    return {
        "truth_sources": {
            "memory_events": "文本事件真源，默认保留；cleanup 才删除。",
            "attachments": "附件真源元信息和 sandbox 文件，默认保留；cleanup 才删除。",
            "conversations": "聊天展示投影，可重建，不作为唯一证据真源。",
        },
        "derived_representations": {
            "event_chunks": "原文/摘要/OCR/解析文本派生块，可由真源重建。",
            "summary_text": "长文本摘要派生表示，不替代原文。",
            "scenario_persona_markdown": "白盒投影文件，不是真源，可由 MySQL 重写。",
        },
        "hot_indexes": {
            "milvus_vectors": "热向量检索副本，可按 user/session/doc_type 归档或重建。",
            "keyword_bm25": "本地 BM25 关键词检索副本，可按 user/session 归档或重建。",
        },
        "operations": {
            "cleanup": "删除 MySQL 真源、领域记忆、Milvus 副本和 sandbox 文件；必须先 dry-run。",
            "archive": "只移除当前 session 的热检索索引，MySQL 真源保留。",
            "reindex": "从 MySQL 真源和派生表示重建 Milvus/BM25 检索副本。",
            "diagnostic_export": "导出 L0-L3、任务、checkpoint、投影和基础脱敏后的现场包。",
        },
        "recommended_flow": [
            "老会话先 archive，降低热索引体积。",
            "需要再次检索时 reindex 当前 user/session。",
            "确认要彻底删除时，先 cleanup dry-run，再执行 cleanup。",
        ],
    }


def _sandbox_paths_for_cleanup(*, user_id: str, session_id: str | None) -> list[Path]:
    """计算本次清理涉及的 sandbox 路径。

    session 级清理只碰 session 绑定目录；user 级清理才删除用户级投影。
    """
    sandbox = Path(get_settings().TARGET_FILE_SANDBOX)
    if session_id:
        return [
            sandbox / "attachments" / user_id / session_id,
            sandbox / "recall_traces" / user_id / session_id,
        ]
    return [
        sandbox / "attachments" / user_id,
        sandbox / "scenario_blocks" / user_id,
        sandbox / "persona" / user_id,
        sandbox / "recall_traces" / user_id,
        sandbox / "snapshots" / "scenarios" / user_id,
        sandbox / "snapshots" / "personas" / user_id,
    ]


async def _count_rows(session: AsyncSession, *, user_id: str, session_id: str | None) -> dict[str, int]:
    """统计 MySQL 中将要清理的数据量。"""
    event_stmt = select(MemoryEvent.id).where(MemoryEvent.user_id == user_id)
    if session_id:
        event_stmt = event_stmt.where(MemoryEvent.session_id == session_id)
    event_ids = list((await session.execute(event_stmt)).scalars())

    counts: dict[str, int] = {}
    model_filters = [
        ("conversations", Conversation, [Conversation.user_id == user_id]),
        ("memory_events", MemoryEvent, [MemoryEvent.user_id == user_id]),
        ("attachments", Attachment, [Attachment.user_id == user_id]),
        ("memories", Memory, [Memory.user_id == user_id]),
        ("scenarios", Scenario, [Scenario.user_id == user_id]),
        ("pipeline_states", MemoPipelineState, [MemoPipelineState.user_id == user_id]),
    ]
    for name, model, filters in model_filters:
        next_filters = list(filters)
        if session_id and hasattr(model, "session_id"):
            next_filters.append(model.session_id == session_id)
        rows = await session.execute(select(model.id).where(*next_filters))
        counts[name] = len(list(rows.scalars()))

    if session_id is None:
        rows = await session.execute(select(Persona.id).where(Persona.user_id == user_id))
        counts["personas"] = len(list(rows.scalars()))
    else:
        counts["personas"] = 0

    if event_ids:
        rows = await session.execute(select(EventChunk.id).where(EventChunk.event_id.in_(event_ids)))
        counts["event_chunks"] = len(list(rows.scalars()))
        rows = await session.execute(select(EventAttachment.id).where(EventAttachment.event_id.in_(event_ids)))
        counts["event_attachments"] = len(list(rows.scalars()))
    else:
        counts["event_chunks"] = 0
        counts["event_attachments"] = 0

    recent_tasks = await session.execute(select(MemoTask.id, MemoTask.payload))
    task_count = 0
    for task_id, payload in recent_tasks.all():
        if not isinstance(payload, dict):
            continue
        if payload.get("user_id") != user_id:
            continue
        if session_id and payload.get("session_id") != session_id:
            continue
        task_count += 1
    counts["memo_tasks"] = task_count
    return counts


async def _delete_mysql_rows(session: AsyncSession, *, user_id: str, session_id: str | None) -> None:
    """按依赖顺序删除 MySQL 数据。"""
    event_stmt = select(MemoryEvent.id).where(MemoryEvent.user_id == user_id)
    if session_id:
        event_stmt = event_stmt.where(MemoryEvent.session_id == session_id)
    event_ids = list((await session.execute(event_stmt)).scalars())

    if event_ids:
        # event_chunks / event_attachments 依赖 memory_events，必须先删依赖表，
        # 否则在有外键约束的环境里会阻塞后续真源删除。
        await session.execute(delete(EventAttachment).where(EventAttachment.event_id.in_(event_ids)))
        await session.execute(delete(EventChunk).where(EventChunk.event_id.in_(event_ids)))

    scoped_models = [Conversation, MemoryEvent, Attachment, Memory, Scenario, MemoPipelineState]
    for model in scoped_models:
        conditions = [model.user_id == user_id]
        if session_id and hasattr(model, "session_id"):
            conditions.append(model.session_id == session_id)
        await session.execute(delete(model).where(*conditions))

    if session_id is None:
        # persona 是用户级画像；session 级 cleanup 不应该误删整个人的 L3 画像。
        await session.execute(delete(Persona).where(Persona.user_id == user_id))

    # memo_tasks 没有 user_id 列，只能读取后按 payload 判断。
    tasks = await session.execute(select(MemoTask))
    for task in tasks.scalars():
        payload = task.payload if isinstance(task.payload, dict) else {}
        if payload.get("user_id") != user_id:
            continue
        if session_id and payload.get("session_id") != session_id:
            continue
        await session.delete(task)
    await session.commit()


def _delete_sandbox_paths(paths: list[Path], *, dry_run: bool) -> list[str]:
    """删除 sandbox 文件目录；dry-run 时只返回存在路径。"""
    touched: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        touched.append(str(path))
        if dry_run:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    return touched


def _delete_file_paths(path_texts: list[str], *, dry_run: bool) -> list[str]:
    """删除孤儿文件列表；路径不存在时跳过，dry-run 只返回仍存在的文件。"""
    touched: list[str] = []
    for path_text in path_texts:
        path = Path(path_text)
        if not path.exists() or not path.is_file():
            continue
        touched.append(str(path))
        if not dry_run:
            path.unlink()
    return touched


async def _expected_vector_doc_ids(session: AsyncSession, *, user_id: str | None, session_id: str | None) -> set[str]:
    """从 MySQL 真源和派生表示推导当前范围内应存在的向量 doc_id。

    Milvus 只是检索副本。dry-run 做一致性检查时，必须反过来问：
    这个向量文档还能不能回到 SQL 真源？如果不能，就属于孤儿索引。
    """
    event_stmt = select(MemoryEvent.id).where(MemoryEvent.user_id == user_id) if user_id else select(MemoryEvent.id)
    if session_id:
        event_stmt = event_stmt.where(MemoryEvent.session_id == session_id)
    event_ids = list((await session.execute(event_stmt)).scalars())

    expected: set[str] = set()
    if event_ids:
        chunk_rows = await session.execute(
            select(EventChunk.event_id, EventChunk.chunk_index, EventChunk.chunk_type).where(EventChunk.event_id.in_(event_ids))
        )
        for event_id, chunk_index, chunk_type in chunk_rows.all():
            if chunk_type == "raw":
                expected.add(f"event_chunk:{event_id}:{chunk_index}")
            elif chunk_type == "summary":
                expected.add(f"event_summary:{event_id}:{chunk_index}")

    memory_stmt = select(Memory.id)
    if user_id:
        memory_stmt = memory_stmt.where(Memory.user_id == user_id)
    if session_id:
        memory_stmt = memory_stmt.where(Memory.session_id == session_id)
    expected.update(f"memory:{memory_id}" for memory_id in (await session.execute(memory_stmt)).scalars())

    scenario_stmt = select(Scenario.id)
    if user_id:
        scenario_stmt = scenario_stmt.where(Scenario.user_id == user_id)
    if session_id:
        scenario_stmt = scenario_stmt.where(Scenario.session_id == session_id)
    expected.update(f"scenario:{scenario_id}" for scenario_id in (await session.execute(scenario_stmt)).scalars())

    persona_stmt = select(Persona.id).where(Persona.status == "active")
    if user_id:
        persona_stmt = persona_stmt.where(Persona.user_id == user_id)
    # persona 是 user 级画像，session 级 reindex/cleanup 不应把它当作当前 session 的期望文档。
    if not session_id:
        expected.update(f"persona:{persona_id}" for persona_id in (await session.execute(persona_stmt)).scalars())
    return expected


async def _inspect_lifecycle_consistency(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
) -> dict[str, Any]:
    """只读检查真源、检索副本和白盒投影之间是否出现孤儿对象。

    这里不做删除，也不修复；它只给 cleanup / reindex dry-run 提醒：
    - Milvus 里有没有回不到 SQL 的旧向量
    - sandbox 附件文件有没有缺少 attachments 记录
    - scenario/persona 投影文件有没有缺少对应 DB 对象
    """
    sandbox = Path(get_settings().TARGET_FILE_SANDBOX)
    expected_doc_ids = await _expected_vector_doc_ids(session, user_id=user_id, session_id=session_id)
    orphan_vector_docs: list[dict[str, Any]] = []
    try:
        index = get_milvus_index()
        for row in index.list_documents(user_id=user_id, session_id=session_id, limit=10000):
            doc_id = str(row.get("doc_id") or "")
            if doc_id and doc_id not in expected_doc_ids:
                # 这里把 Milvus 里“回不到 SQL 真源”的文档视为孤儿索引，
                # 供 cleanup-orphans / reindex dry-run 提示，而不是立刻自动删除。
                orphan_vector_docs.append(
                    {
                        "doc_id": doc_id,
                        "doc_type": row.get("doc_type"),
                        "sql_id": row.get("sql_id"),
                        "event_id": row.get("event_id"),
                    }
                )
    except Exception as exc:
        vector_error = f"{type(exc).__name__}: {exc}"
    else:
        vector_error = None

    attachment_stmt = select(Attachment.storage_path).where(Attachment.user_id == user_id)
    if session_id:
        attachment_stmt = attachment_stmt.where(Attachment.session_id == session_id)
    db_attachment_paths = {str(path) for path in (await session.execute(attachment_stmt)).scalars()}
    attachment_root = sandbox / "attachments" / user_id
    if session_id:
        attachment_root = attachment_root / session_id
    sandbox_attachment_files = [str(path) for path in attachment_root.rglob("*") if path.is_file()] if attachment_root.exists() else []
    # orphan_attachment_files 表示 sandbox 里还有文件，但 DB 已经没有对应 attachment 记录；
    # missing_attachment_files 则反过来说明 DB 还指向一个已经不存在的物理文件。
    orphan_attachment_files = sorted(path for path in sandbox_attachment_files if path not in db_attachment_paths)
    missing_attachment_files = sorted(path for path in db_attachment_paths if path and not Path(path).exists())

    scenario_rows = await session.execute(select(Scenario.id).where(Scenario.user_id == user_id))
    scenario_ids = set(scenario_rows.scalars())
    scenario_projection_root = sandbox / "scenario_blocks" / user_id
    orphan_scenario_projection_files: list[str] = []
    if scenario_projection_root.exists():
        for path in scenario_projection_root.glob("*.md"):
            prefix = path.name.split("-", 1)[0]
            if prefix.isdigit() and int(prefix) not in scenario_ids:
                orphan_scenario_projection_files.append(str(path))

    persona_count = len(list((await session.execute(select(Persona.id).where(Persona.user_id == user_id))).scalars()))
    persona_projection = sandbox / "persona" / user_id / "persona.md"
    orphan_persona_projection_files = [str(persona_projection)] if persona_projection.exists() and persona_count == 0 else []

    event_count_stmt = select(MemoryEvent.id).where(MemoryEvent.user_id == user_id)
    if session_id:
        event_count_stmt = event_count_stmt.where(MemoryEvent.session_id == session_id)
    event_count = len(list((await session.execute(event_count_stmt)).scalars()))
    recall_trace_root = sandbox / "recall_traces" / user_id
    if session_id:
        recall_trace_root = recall_trace_root / session_id
    orphan_recall_trace_files = (
        [str(path) for path in recall_trace_root.rglob("*.md")]
        if recall_trace_root.exists() and event_count == 0
        else []
    )

    return {
        "orphan_vector_docs": _limited_items(orphan_vector_docs),
        "orphan_attachment_files": _limited_items(orphan_attachment_files),
        "missing_attachment_files": _limited_items(missing_attachment_files),
        "orphan_projection_files": {
            "scenario_blocks": _limited_items(sorted(orphan_scenario_projection_files)),
            "persona": _limited_items(orphan_persona_projection_files),
            "recall_traces": _limited_items(sorted(orphan_recall_trace_files)),
        },
        "errors": {"vector_index": vector_error} if vector_error else {},
    }


async def cleanup_orphan_artifacts(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """清理当前 user/session 范围内的孤儿检索副本和孤儿文件。

    这不是普通 cleanup：它不会删除 MySQL 真源，也不会删除合法记忆对象。
    它只处理 `_inspect_lifecycle_consistency()` 已确认“回不到真源”的副本，
    用来对齐 TencentDB-Agent-Memory 的长期 cleanup/retention 思路。
    """
    before = await _inspect_lifecycle_consistency(session, user_id=user_id, session_id=session_id)
    orphan_vector_doc_ids = [
        str(item["doc_id"])
        for item in (before.get("orphan_vector_docs") or {}).get("items", [])
        if isinstance(item, dict) and item.get("doc_id")
    ]
    deleted_vector_docs: list[str] = []
    vector_error = None
    try:
        if orphan_vector_doc_ids and not dry_run:
            get_milvus_index().delete_documents(orphan_vector_doc_ids)
        deleted_vector_docs = orphan_vector_doc_ids
    except Exception as exc:
        vector_error = f"{type(exc).__name__}: {exc}"

    orphan_attachment_paths = list((before.get("orphan_attachment_files") or {}).get("items", []))
    projection_groups = before.get("orphan_projection_files") or {}
    orphan_projection_paths: list[str] = []
    for value in projection_groups.values():
        if isinstance(value, dict):
            orphan_projection_paths.extend(str(item) for item in value.get("items", []))

    deleted_attachment_files = _delete_file_paths([str(path) for path in orphan_attachment_paths], dry_run=dry_run)
    deleted_projection_files = _delete_file_paths(orphan_projection_paths, dry_run=dry_run)
    after = await _inspect_lifecycle_consistency(session, user_id=user_id, session_id=session_id) if not dry_run else before

    return {
        "dry_run": dry_run,
        "user_id": user_id,
        "session_id": session_id,
        "operation": "cleanup_orphans",
        "before": before,
        "deleted": {
            "vector_doc_ids": deleted_vector_docs,
            "attachment_files": deleted_attachment_files,
            "projection_files": deleted_projection_files,
        },
        "after": after,
        "warnings": [
            "dry-run 只展示将清理的孤儿副本；追加 --execute 才会删除。"
            if dry_run
            else "已执行孤儿副本清理；建议重新运行 cleanup-orphans dry-run 或 export-diagnostic 复查。"
        ]
        + ([f"Milvus 删除失败：{vector_error}"] if vector_error else []),
    }


def _cleanup_vector_docs(*, user_id: str, session_id: str | None, dry_run: bool) -> dict[str, Any]:
    """清理 Milvus 检索副本，失败时降级为错误信息，不阻断 MySQL 清理。"""
    try:
        index = get_milvus_index()
        rows = index.list_documents(user_id=user_id, session_id=session_id, limit=10000)
        doc_ids = [str(row["doc_id"]) for row in rows if row.get("doc_id")]
        if doc_ids and not dry_run:
            index.delete_documents(doc_ids)
        return {"count": len(doc_ids), "doc_ids": doc_ids[:100], "truncated": len(doc_ids) > 100}
    except Exception as exc:
        return {"count": 0, "doc_ids": [], "error": f"{type(exc).__name__}: {exc}"}


def _cleanup_keyword_docs(*, user_id: str, session_id: str | None, dry_run: bool) -> dict[str, Any]:
    """清理本地 BM25 检索副本，失败时降级为错误信息。"""
    try:
        if dry_run:
            rows = list_keyword_docs(user_id=user_id, session_id=session_id, limit=10000)
            doc_ids = [str(row["doc_id"]) for row in rows if row.get("doc_id")]
            return {"count": len(doc_ids), "doc_ids": doc_ids[:100], "truncated": len(doc_ids) > 100, "dry_run": True}
        return delete_keyword_docs_by_scope(user_id=user_id, session_id=session_id)
    except Exception as exc:
        return {"count": 0, "doc_ids": [], "error": f"{type(exc).__name__}: {exc}"}


def build_lifecycle_impact_summary(
    *,
    operation: str,
    mysql_counts: dict[str, int],
    vector_result: dict[str, Any],
    keyword_result: dict[str, Any] | None = None,
    sandbox_paths: list[str],
    session_id: str | None,
    dry_run: bool,
    consistency: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成生命周期操作的人类可读影响摘要。

    TencentDB-Agent-Memory 的 retention/cleanup 不只是“执行删除”，还要能在
    操作前解释会影响哪一层。这里把 MySQL 真源、Milvus 检索副本和 sandbox
    文件分开说明，避免 demo 里用户把“归档向量索引”误解成“删除原始记忆”。
    """
    deletes_mysql_truth = operation == "cleanup"
    scope = "session" if session_id else "user"
    affected_mysql_tables = {
        table: count
        for table, count in sorted(mysql_counts.items())
        if count > 0
    }
    affected_layers: list[str] = []
    if any(mysql_counts.get(name, 0) > 0 for name in ("memory_events", "attachments", "event_chunks", "conversations")):
        affected_layers.append("L0 truth")
    if any(mysql_counts.get(name, 0) > 0 for name in ("memories", "scenarios", "personas")):
        affected_layers.append("L1/L2/L3 memory")
    keyword_result = keyword_result or {}
    if int(vector_result.get("count") or 0) > 0:
        affected_layers.append("Milvus vector index")
    if int(keyword_result.get("count") or 0) > 0:
        affected_layers.append("BM25 keyword index")
    if sandbox_paths:
        affected_layers.append("sandbox files")

    warnings: list[str] = []
    if deletes_mysql_truth:
        warnings.append("cleanup 会删除 MySQL 真源和领域记忆；执行前必须先 dry-run 确认范围。")
    else:
        warnings.append("archive 只移除热检索索引，MySQL 真源保留，可通过 reindex 恢复检索副本。")
    if vector_result.get("error"):
        warnings.append("Milvus 操作失败或不可用；MySQL/sandbox 结果需要单独确认。")
    if keyword_result.get("error"):
        warnings.append("BM25 索引操作失败或不可用；可在修复后执行 reindex 重建。")
    if scope == "user" and deletes_mysql_truth:
        warnings.append("当前是 user 级清理，会影响该用户所有会话和 persona/scenario 投影。")
    if consistency:
        if int((consistency.get("orphan_vector_docs") or {}).get("count") or 0) > 0:
            warnings.append("检测到孤立 Milvus 向量文档；建议 cleanup 或 reindex 后复查。")
        if int((consistency.get("orphan_attachment_files") or {}).get("count") or 0) > 0:
            warnings.append("检测到 sandbox 附件文件缺少 attachments 记录；执行 cleanup 前请确认是否需要保留。")
        projection_files = consistency.get("orphan_projection_files") or {}
        if any(int((value or {}).get("count") or 0) > 0 for value in projection_files.values()):
            warnings.append("检测到白盒投影文件缺少对应 DB 对象；可通过重建投影或 cleanup 处理。")

    safety_level = "danger" if deletes_mysql_truth else "safe"
    reversibility = (
        "不可直接恢复：cleanup 会删除 MySQL 真源、领域记忆和 sandbox 文件；除非你有外部备份。"
        if deletes_mysql_truth
        else "可恢复：archive 只移除热检索索引，后续可通过 reindex 从 MySQL 真源重建。"
    )
    operation_intent = (
        "彻底删除当前范围内的 memo 真源、记忆层、向量副本和 sandbox 文件。"
        if deletes_mysql_truth
        else "降低当前 session 的热检索索引体积，同时保留 MySQL 真源和记忆层。"
    )
    before_execute_checklist = [
        "确认 scope 是否正确：session 级只影响当前会话，user 级会影响该用户所有会话。",
        "确认 affected_mysql_tables 是否符合预期，尤其是 memory_events / attachments / memories / scenarios。",
        "如需排障或留档，先执行 export-diagnostic 导出诊断包。",
    ]
    if deletes_mysql_truth:
        before_execute_checklist.append("确认 sandbox_paths 中的附件和投影文件可以删除。")
        before_execute_checklist.append("确认不是误删演示账号或仍在使用的长期 persona/scenario。")
    else:
        before_execute_checklist.append("确认后续需要召回旧 session 时可以接受重新 reindex。")

    next_action = (
        "确认无误后再追加 --execute；如果不确定，先导出诊断包或缩小到 --session-id 范围。"
        if dry_run and deletes_mysql_truth
        else (
            "确认无误后再追加 --execute；archive 执行后可用 reindex 恢复热检索索引。"
            if dry_run
            else "操作已按当前 dry_run=false 执行；建议重新运行 diagnostic export 或 reindex dry-run 验证残留。"
        )
    )

    return {
        "operation": operation,
        "scope": scope,
        "dry_run": dry_run,
        "safety_level": safety_level,
        "requires_confirmation": deletes_mysql_truth and not dry_run,
        "deletes_mysql_truth": deletes_mysql_truth,
        "mysql_truth_preserved": not deletes_mysql_truth,
        "operation_intent": operation_intent,
        "reversibility": reversibility,
        "affected_layers": affected_layers,
        "affected_mysql_tables": affected_mysql_tables,
        "vector_doc_count": int(vector_result.get("count") or 0),
        "keyword_doc_count": int(keyword_result.get("count") or 0),
        "sandbox_path_count": len(sandbox_paths),
        "before_execute_checklist": before_execute_checklist,
        "next_action": next_action,
        "warnings": warnings,
    }


async def cleanup_user_data(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """清理某个用户或某个 session 的 memo 数据。

    返回值会明确说明 MySQL、Milvus、sandbox 各自影响范围。
    """
    mysql_counts = await _count_rows(session, user_id=user_id, session_id=session_id)
    consistency = await _inspect_lifecycle_consistency(session, user_id=user_id, session_id=session_id)
    vector_result = _cleanup_vector_docs(user_id=user_id, session_id=session_id, dry_run=dry_run)
    keyword_result = _cleanup_keyword_docs(user_id=user_id, session_id=session_id, dry_run=dry_run)
    sandbox_paths = _sandbox_paths_for_cleanup(user_id=user_id, session_id=session_id)
    sandbox_result = _delete_sandbox_paths(sandbox_paths, dry_run=dry_run)
    impact_summary = build_lifecycle_impact_summary(
        operation="cleanup",
        mysql_counts=mysql_counts,
        vector_result=vector_result,
        keyword_result=keyword_result,
        sandbox_paths=sandbox_result,
        session_id=session_id,
        dry_run=dry_run,
        consistency=consistency,
    )

    if not dry_run:
        # cleanup 真正执行时，顺序是先删检索副本和文件，再删 MySQL 真源；
        # 这样即使 MySQL 删除中途失败，也不会留下“SQL 已删但副本仍暴露”的更糟状态。
        await _delete_mysql_rows(session, user_id=user_id, session_id=session_id)

    return {
        "dry_run": dry_run,
        "user_id": user_id,
        "session_id": session_id,
        "mysql_counts": mysql_counts,
        "vector_docs": vector_result,
        "keyword_docs": keyword_result,
        "sandbox_paths": sandbox_result,
        "consistency": consistency,
        "impact_summary": impact_summary,
    }


async def archive_session_vectors(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    dry_run: bool = True,
) -> dict[str, Any]:
    """归档某个会话的检索副本，但保留 MySQL 真源。

    这里的“归档”先做最小安全版：删除当前 session 在 Milvus 里的
    conversation_chunk / conversation_summary / memory / scenario 等检索副本，
    让老会话不再占用热向量索引。MySQL 的 memory_events、attachments、
    memories 等真源仍完整保留；如果后续还要使用，可通过重建索引恢复。
    """
    mysql_counts = await _count_rows(session, user_id=user_id, session_id=session_id)
    # archive 只处理 Milvus 热索引，不碰 MySQL 和 sandbox；
    # 所以即使执行后用户想恢复召回，也还能从真源重新 reindex。
    vector_result = _cleanup_vector_docs(user_id=user_id, session_id=session_id, dry_run=dry_run)
    keyword_result = _cleanup_keyword_docs(user_id=user_id, session_id=session_id, dry_run=dry_run)
    impact_summary = build_lifecycle_impact_summary(
        operation="archive",
        mysql_counts=mysql_counts,
        vector_result=vector_result,
        keyword_result=keyword_result,
        sandbox_paths=[],
        session_id=session_id,
        dry_run=dry_run,
    )
    return {
        "dry_run": dry_run,
        "user_id": user_id,
        "session_id": session_id,
        "mysql_preserved": True,
        "mysql_counts": mysql_counts,
        "archived_vector_docs": vector_result,
        "archived_keyword_docs": keyword_result,
        "impact_summary": impact_summary,
    }


async def preview_reindex_vectors(
    session: AsyncSession,
    *,
    doc_type: str = "all",
    user_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """预览检索副本重建会扫描哪些 SQL 真源和派生表示。

    reindex 只重建 Milvus/BM25 检索副本，不改写 MySQL 真源。这个 dry-run
    让 CLI 在真正入队前先解释影响范围，避免用户一不小心全库重建。
    """
    allowed_doc_types = {"all", "conversation_chunk", "conversation_summary", "memory", "scenario", "persona"}
    if doc_type not in allowed_doc_types:
        return {
            "dry_run": True,
            "doc_type": doc_type,
            "user_id": user_id,
            "session_id": session_id,
            "valid": False,
            "candidate_counts": {},
            "total_candidates": 0,
            "warnings": [f"未知 doc_type：{doc_type}。允许值：{', '.join(sorted(allowed_doc_types))}"],
            "next_action": "请修正 --doc-type 后再执行 reindex。",
        }

    event_stmt = select(MemoryEvent.id, MemoryEvent.summary_text)
    if user_id:
        event_stmt = event_stmt.where(MemoryEvent.user_id == user_id)
    if session_id:
        event_stmt = event_stmt.where(MemoryEvent.session_id == session_id)
    event_rows = (await session.execute(event_stmt)).all()

    memory_stmt = select(Memory.id)
    if user_id:
        memory_stmt = memory_stmt.where(Memory.user_id == user_id)
    if session_id:
        memory_stmt = memory_stmt.where(Memory.session_id == session_id)
    memory_count = len(list((await session.execute(memory_stmt)).scalars()))

    scenario_stmt = select(Scenario.id)
    if user_id:
        scenario_stmt = scenario_stmt.where(Scenario.user_id == user_id)
    if session_id:
        scenario_stmt = scenario_stmt.where(Scenario.session_id == session_id)
    scenario_count = len(list((await session.execute(scenario_stmt)).scalars()))

    persona_stmt = select(Persona.id).where(Persona.status == "active")
    if user_id:
        persona_stmt = persona_stmt.where(Persona.user_id == user_id)
    persona_count = len(list((await session.execute(persona_stmt)).scalars()))

    all_counts = {
        "conversation_chunk": len(event_rows),
        "conversation_summary": len([row for row in event_rows if row[1]]),
        "memory": memory_count,
        "scenario": scenario_count,
        "persona": persona_count,
    }
    # preview 只统计当前 scope 下“理论上可重建的文档数量”，
    # 不关心 Milvus 里现在有没有旧数据，避免把 preview 和 cleanup 混成一件事。
    candidate_counts = all_counts if doc_type == "all" else {doc_type: all_counts.get(doc_type, 0)}
    total_candidates = sum(candidate_counts.values())
    scope = "session" if session_id else ("user" if user_id else "all")
    warnings: list[str] = [
        "dry-run 只统计候选数量，不会写 Milvus，也不会创建 RQ 任务。",
        "reindex 会从 MySQL 真源/派生表示重建 Milvus/BM25 检索索引，不会修改原文、memory、scenario 或 persona。",
    ]
    if scope == "all":
        warnings.append("当前未指定 user_id/session_id，将影响全库；建议优先按 user 或 session 范围执行。")
    if doc_type == "persona" and session_id:
        warnings.append("persona 是 user 级画像，session_id 不会进一步过滤 persona。")
    consistency = {}
    if user_id:
        # reindex dry-run 本身不删除旧向量；这里额外提醒当前范围里是否已有回不到 SQL 的孤儿索引。
        consistency = await _inspect_lifecycle_consistency(session, user_id=user_id, session_id=session_id)
        if int((consistency.get("orphan_vector_docs") or {}).get("count") or 0) > 0:
            warnings.append("当前范围存在孤立向量文档；reindex 不会自动删除旧孤儿索引，建议 cleanup/archive 后复查。")

    return {
        "dry_run": True,
        "doc_type": doc_type,
        "user_id": user_id,
        "session_id": session_id,
        "scope": scope,
        "valid": True,
        "candidate_counts": candidate_counts,
        "total_candidates": total_candidates,
        "affected_layers": [name for name, count in candidate_counts.items() if count > 0],
        "consistency": consistency,
        "warnings": warnings,
        "next_action": "确认范围无误后，去掉 --dry-run 重新执行 memo reindex 入队。",
    }
