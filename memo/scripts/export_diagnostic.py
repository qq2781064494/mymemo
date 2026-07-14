"""导出 memo 现场诊断数据。

这个脚本对齐 TencentDB-Agent-Memory 的 diagnostic export 思路：
- 一次性导出 L0 事件真源、附件、派生块、L1/L2/L3、任务和流水线状态
- 复制 scenario/persona/recall trace 这类白盒 Markdown 投影
- 对 API key、密码和本机路径做基础脱敏，方便把现场包发给别人排查

用法示例：
    python scripts/export_diagnostic.py --user-id 123 --session-id demo-session
    python scripts/export_diagnostic.py --user-id 123 --output-dir /tmp/memo-diagnostic
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy import desc
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
from app.ops.lifecycle import build_lifecycle_impact_summary
from app.ops.lifecycle import build_retention_policy_snapshot
from app.ops.retrieval_ops import build_retrieval_backend_report
from app.memo.pipeline import build_pipeline_blocking_summary
from app.memo.pipeline import build_pipeline_schedule_snapshot
from app.memo.pipeline import build_pipeline_stage_snapshot
from app.memo.pipeline import build_pipeline_task_stage_snapshot
from app.memo.scenario import build_scenario_inflation_diagnostics
from app.adapters.task_context import build_task_context_summary
from demo.debug_snapshot import build_scenario_operation_timeline
from scripts.run_memory_playback import load_playback_history
from scripts.run_memory_playback import summarize_playback_history

TASK_STAGE_HINTS = {
    "extract_l1": "extract_l1",
    "build_l2": "build_l2",
    "refresh_persona": "refresh_persona",
    "embed_conversation": "embedding",
    "embed_memory": "embedding",
    "embed_scenario": "embedding",
    "embed_persona": "embedding",
    "summarize_event": "long_text_summary",
    "reindex_vectors": "reindex",
}


SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?i)(api[_-]?key|token|password|passwd|secret)(['\"\s:=]+)([^'\"\s,}]+)"),
]


def _now_stamp() -> str:
    """生成导出目录使用的时间戳。"""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _serialize_datetime(value: datetime | None) -> str | None:
    """把 datetime 转成 JSON 友好的字符串。"""
    if value is None:
        return None
    return value.strftime("%Y-%m-%d %H:%M:%S")


def _redact_text(value: str) -> str:
    """对文本做轻量脱敏，避免诊断包泄露密钥和完整本机路径。"""
    text = value
    for pattern in SECRET_PATTERNS:
        if pattern.groups >= 3:
            text = pattern.sub(lambda match: f"{match.group(1)}{match.group(2)}***REDACTED***", text)
        else:
            text = pattern.sub("***REDACTED_SECRET***", text)
    home = str(Path.home())
    if home in text:
        text = text.replace(home, "~")
    return text


def _redact_value(value: Any) -> Any:
    """递归脱敏 JSON / ORM 字段值。"""
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, datetime):
        return _serialize_datetime(value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if re.search(r"(?i)(api[_-]?key|token|password|passwd|secret)", key_text):
                redacted[key_text] = "***REDACTED***"
            else:
                redacted[key_text] = _redact_value(item)
        return redacted
    return value


def _row_to_dict(row: Any, fields: Iterable[str]) -> dict[str, Any]:
    """把 ORM 行转换成可写入 JSON 的字典。"""
    return {field: _redact_value(getattr(row, field)) for field in fields}


def _write_json(path: Path, payload: Any) -> None:
    """写入格式化 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _count_by(items: list[dict[str, Any]], field: str) -> dict[str, int]:
    """按某个字段做稳定计数，供诊断摘要复用。"""
    counts: dict[str, int] = {}
    for item in items:
        key = str(item.get(field) or "unknown")
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _latest_quality_metrics(tasks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """从 memo_tasks 里抽取每类任务最近一次质量指标。

    worker 会把 L1/L2/L3 的质量指标写进 task.payload.quality_metrics。
    诊断包单独汇总它们，是为了快速判断问题发生在“提取候选太差”、
    “去重过滤过多”、还是“场景/persona 没有稳定沉淀”。
    """
    latest: dict[str, dict[str, Any]] = {}
    for task in sorted(tasks, key=lambda item: item.get("id") or 0, reverse=True):
        task_type = str(task.get("task_type") or "unknown")
        if task_type in latest:
            continue
        payload = task.get("payload") if isinstance(task.get("payload"), dict) else {}
        metrics = payload.get("quality_metrics") if isinstance(payload, dict) else None
        if isinstance(metrics, dict):
            latest[task_type] = {
                "task_id": task.get("id"),
                "status": task.get("status"),
                "updated_at": task.get("updated_at"),
                "quality_metrics": metrics,
            }
    return latest


def _extract_l2_checkpoint_skips(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """提取 L2 任务完成但 checkpoint 未推进的诊断记录。

    Tencent 风格的 checkpoint 代表“有效沉淀到某个输入游标”，不是“任务跑过”。
    build_l2 可能因为没有有效场景候选而正常 done，但这时不应该推进 L2 游标。
    诊断包单独列出这些记录，方便离线判断 L2 是失败、卡住，还是只是没有新场景。
    """

    records: list[dict[str, Any]] = []
    for task in sorted(tasks, key=lambda item: item.get("id") or 0, reverse=True):
        if task.get("task_type") != "build_l2" or task.get("status") != "done":
            continue
        payload = task.get("payload") if isinstance(task.get("payload"), dict) else {}
        if payload.get("l2_checkpoint_advanced") is not False:
            continue
        records.append(
            {
                "task_id": task.get("id"),
                "status": task.get("status"),
                "checkpoint_skip_reason": payload.get("checkpoint_skip_reason") or "unknown",
                "built_count": payload.get("built_count", 0),
                "updated_count": payload.get("updated_count", 0),
                "merged_count": payload.get("merged_count", 0),
                "source_memory_ids": payload.get("source_memory_ids") or [],
                "updated_at": task.get("updated_at"),
            }
        )
    return records


def _extract_shutdown_flush_diagnostics(events: list[dict[str, Any]]) -> dict[str, Any]:
    """从事件流里提取 HostAdapter shutdown flush 诊断信息。

    HostAdapter 在宿主关闭但队列/流水线还没收口时，会写一条
    `agent_error(stage=shutdown_flush)`。这里把这类事件提升成诊断摘要，
    这样离线诊断包不用翻完整 event，也能直接判断“宿主退出时有没有漏刷”。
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
        warnings = flush_report.get("warnings")
        flush_events.append(
            {
                "event_id": event.get("id"),
                "session_id": event.get("session_id"),
                "turn_id": event.get("turn_id"),
                "created_at": event.get("created_at"),
                "error_message": event.get("error_message"),
                "can_shutdown_safely": bool(flush_report.get("can_shutdown_safely")),
                "task_status_counts": flush_report.get("task_status_counts") or {},
                "active_task_count": len(active_tasks) if isinstance(active_tasks, list) else 0,
                "failed_task_count": len(failed_tasks) if isinstance(failed_tasks, list) else 0,
                "warnings": warnings if isinstance(warnings, list) else [],
                "next_actions": flush_report.get("next_actions") or [],
                "actions_executed": flush_report.get("actions_executed") or [],
                "pipeline_state": flush_report.get("pipeline_state") or {},
            }
        )

    latest = flush_events[0] if flush_events else None
    return {
        "has_shutdown_flush_issue": bool(flush_events),
        "event_count": len(flush_events),
        "latest": latest,
        "events": flush_events[:20],
    }


def _extract_worker_recovery_diagnostics(events: list[dict[str, Any]]) -> dict[str, Any]:
    """从事件流里提取 worker 启动恢复报告。

    worker recovery 现在会写入 `system_message(source=worker)`，这里把它提升成
    诊断摘要，让导出包直接显示最近一次 worker 重启收口了哪些任务。
    """

    recovery_events: list[dict[str, Any]] = []
    for event in events:
        content_json = event.get("content_json") if isinstance(event.get("content_json"), dict) else {}
        report = content_json.get("worker_recovery_report")
        if not isinstance(report, dict):
            continue
        recovery_events.append(
            {
                "event_id": event.get("id"),
                "session_id": event.get("session_id"),
                "created_at": event.get("created_at"),
                "reason": report.get("reason"),
                "scope": report.get("scope") or {},
                "recovered_count": int(report.get("recovered_count") or 0),
                "task_ids": report.get("task_ids") or [],
                "requeued_count": int(report.get("requeued_count") or 0),
                "requeued_task_ids": report.get("requeued_task_ids") or [],
                "next_actions": report.get("next_actions") or [],
            }
        )

    latest = recovery_events[0] if recovery_events else None
    return {
        "has_worker_recovery_events": bool(recovery_events),
        "event_count": len(recovery_events),
        "latest": latest,
        "events": recovery_events[:20],
    }


def _build_diagnostic_actions(
    *,
    health_flags: dict[str, bool],
    latest_quality_metrics: dict[str, dict[str, Any]],
    shutdown_flush_diagnostics: dict[str, Any] | None = None,
    worker_recovery_diagnostics: dict[str, Any] | None = None,
    scenario_inflation_diagnostics: dict[str, Any] | None = None,
    retrieval_backend_report: dict[str, Any] | None = None,
    playback_history_summary: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """根据诊断摘要生成下一步排查动作。

    诊断包是离线现场，不一定能打开 Streamlit。这里把常见问题翻译成
    “先看哪张表 / 哪个文件 / 哪个 worker”的动作，方便直接定位是
    capture、summary、extract、L2/L3 还是索引副本出了问题。
    """
    actions: list[dict[str, str]] = []
    if health_flags.get("has_failed_tasks"):
        actions.append(
            {
                "level": "error",
                "area": "worker",
                "action": "先看 memo_tasks.error_message 和对应 task_type，确认 RQ worker、LLM、Milvus 或 MySQL 是否异常。",
            }
        )
    if health_flags.get("has_running_tasks"):
        actions.append(
            {
                "level": "warn",
                "area": "worker",
                "action": "存在 running 任务；如果长时间不变，重启 worker 后用 memo_tasks 和 pipeline_states 做补偿。",
            }
        )
    if health_flags.get("has_pipeline_failures"):
        actions.append(
            {
                "level": "error",
                "area": "pipeline",
                "action": "查看 pipeline_failures.last_failed_stage，按 extract_l1/build_l2/refresh_persona 分段排查。",
            }
        )
    if health_flags.get("has_shutdown_flush_issue"):
        actions.append(
            {
                "level": "warn",
                "area": "host_shutdown",
                "action": "宿主 shutdown 时 memo flush 未完全收口；查看 shutdown_flush_diagnostics.latest，确认 active_tasks、failed_tasks 和 next_actions。",
            }
        )
        latest = shutdown_flush_diagnostics.get("latest") if isinstance(shutdown_flush_diagnostics, dict) else None
        if isinstance(latest, dict) and latest.get("next_actions"):
            actions.append(
                {
                    "level": "info",
                    "area": "host_shutdown",
                    "action": "shutdown flush 已给出恢复建议；优先执行 latest.next_actions 中的 worker recovery / idle scan / 等待队列清空动作。",
                }
            )
    if health_flags.get("has_worker_recovery_events"):
        latest_recovery = worker_recovery_diagnostics.get("latest") if isinstance(worker_recovery_diagnostics, dict) else None
        actions.append(
            {
                "level": "info",
                "area": "worker_recovery",
                "action": "检测到 worker recovery 审计事件；查看 worker_recovery_diagnostics.latest，确认被收口 failed 和重新入队的任务是否符合预期。",
            }
        )
        if isinstance(latest_recovery, dict) and int(latest_recovery.get("recovered_count") or 0) > 0:
            actions.append(
                {
                    "level": "warn",
                    "area": "worker_recovery",
                    "action": "最近一次 worker recovery 标记了旧 running 任务为 failed；如需继续处理，请按 pipeline_recovery_plan 或 memo pipeline-retry 重试。",
                }
            )
    if health_flags.get("has_pending_summaries"):
        actions.append(
            {
                "level": "warn",
                "area": "long_text_summary",
                "action": "存在 pending 摘要；检查 summarize_event_task 是否入队，以及 Qwen/MLX 摘要模型服务是否可用。",
            }
        )
    if health_flags.get("has_failed_summaries"):
        actions.append(
            {
                "level": "error",
                "area": "long_text_summary",
                "action": "存在 failed 摘要；查看 memory_events.error_message 或摘要任务错误，必要时重跑摘要与 summary 向量索引。",
            }
        )
    if not health_flags.get("has_l1_memories"):
        actions.append(
            {
                "level": "warn",
                "area": "l1",
                "action": "没有 L1 memories；优先检查 extract_l1 质量指标、prompt 输出 JSON、长期过滤和向量去重阈值。",
            }
        )
    if health_flags.get("has_l1_memories") and not health_flags.get("has_active_scenarios"):
        actions.append(
            {
                "level": "warn",
                "area": "l2",
                "action": "已有 L1 但没有 active scenario；检查 build_l2 是否触发、scene_hint 分组是否过散、LLM 输出是否被拒绝。",
            }
        )
    if health_flags.get("has_active_scenarios") and not health_flags.get("has_active_persona"):
        actions.append(
            {
                "level": "warn",
                "area": "l3",
                "action": "已有 L2 但没有 active persona；检查 refresh_persona 任务、persona prompt 和版本写入逻辑。",
            }
        )
    if health_flags.get("has_l2_checkpoint_skips"):
        actions.append(
            {
                "level": "info",
                "area": "l2",
                "action": "存在 build_l2 done 但 checkpoint 未推进的记录；这通常不是失败，先看 l2_checkpoint_skips.checkpoint_skip_reason 和 build_l2 quality_metrics。",
            }
        )
    if scenario_inflation_diagnostics and scenario_inflation_diagnostics.get("needs_attention"):
        actions.append(
            {
                "level": "warn",
                "area": "l2",
                "action": "L2 场景存在膨胀或碎片化风险；查看 scenario_inflation_diagnostics 的重复标题、低证据和 active 上限提示。",
            }
        )

    if retrieval_backend_report and retrieval_backend_report.get("readiness") == "fallback_keyword_lane":
        actions.append(
            {
                "level": "info",
                "area": "recall",
                "action": "当前 keyword lane 是 LIKE 候选 + 本地 BM25 兜底；如果召回弱或关键词不稳，下一步应升级 MySQL FULLTEXT / 独立 BM25。",
            }
        )
    if health_flags.get("has_playback_trace_gaps"):
        latest_missing = (
            playback_history_summary.get("latest_recall_trace_missing_count")
            if isinstance(playback_history_summary, dict)
            else None
        )
        actions.append(
            {
                "level": "warn",
                "area": "recall",
                "action": f"固定回放存在 recall trace 缺失（latest={latest_missing}）；优先检查 RECALL_TRACE_ENABLED、sandbox 写入权限和 recall_trace_path 生成逻辑。",
            }
        )

    l2_metrics = latest_quality_metrics.get("build_l2", {}).get("quality_metrics", {})
    if isinstance(l2_metrics, dict):
        action_summary = l2_metrics.get("scenario_action_summary")
        if isinstance(action_summary, dict) and int(action_summary.get("system_override_count") or 0) > 0:
            actions.append(
                {
                    "level": "info",
                    "area": "l2",
                    "action": "L2 本轮存在系统纠偏：模型动作被改成实际 update/merge/skipped；查看 scenario_action_records 了解原因。",
                }
            )

    persona_metrics = latest_quality_metrics.get("refresh_persona", {}).get("quality_metrics", {})
    if isinstance(persona_metrics, dict):
        drift = persona_metrics.get("persona_drift")
        if isinstance(drift, dict) and drift.get("needs_attention"):
            actions.append(
                {
                    "level": "warn",
                    "area": "l3",
                    "action": "Persona 本轮漂移较大；检查 persona_drift、persona snapshot diff，以及输入 L2 场景是否过杂或 prompt 是否过度改写。",
                }
            )

    extract_metrics = latest_quality_metrics.get("extract_l1", {}).get("quality_metrics", {})
    if isinstance(extract_metrics, dict):
        filtered = int(extract_metrics.get("filtered_count") or 0)
        inserted = int(extract_metrics.get("inserted_count") or 0)
        duplicates = int(extract_metrics.get("duplicate_skipped_count") or 0)
        if filtered > 0 and inserted == 0:
            actions.append(
                {
                    "level": "warn",
                    "area": "quality",
                    "action": "extract_l1 有候选但全部被过滤；检查长期性规则是否过严，或输入是否都是短期噪声。",
                }
            )
        if duplicates > inserted and duplicates > 0:
            actions.append(
                {
                    "level": "info",
                    "area": "quality",
                    "action": "extract_l1 重复跳过多于新增；这是去重生效，也可能说明 prompt 仍在反复抽同一主题。",
                }
            )

    if not actions:
        actions.append(
            {
                "level": "info",
                "area": "overall",
                "action": "未发现明显异常；继续检查 recall_trace 和最终注入文本，判断是否是召回排序或注入裁剪问题。",
            }
        )
    return actions


def _mysql_counts_for_lifecycle(rows: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    """把导出的快照表数量整理成 lifecycle 影响摘要需要的计数。

    diagnostic export 是离线包，不能执行真实 cleanup；但它可以告诉用户：
    如果对当前导出范围做 cleanup/archive，大概会影响哪些 MySQL 真源和语义层。
    """
    return {
        "conversations": len(rows.get("conversations", [])),
        "memory_events": len(rows.get("memory_events", [])),
        "attachments": len(rows.get("attachments", [])),
        "event_chunks": len(rows.get("event_chunks", [])),
        "event_attachments": len(rows.get("event_attachments", [])),
        "memories": len(rows.get("memories", [])),
        "scenarios": len(rows.get("scenarios", [])),
        "personas": len(rows.get("personas", [])),
        "pipeline_states": len(rows.get("pipeline_states", [])),
        "memo_tasks": len(rows.get("memo_tasks", [])),
    }


def _build_lifecycle_impact_preview(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """生成诊断包里的 cleanup/archive dry-run 预览。

    这不是执行结果，只是基于导出快照的风险解释：cleanup 会删除真源，
    archive 只移除热索引。它让离线诊断包也能回答“如果我要清理，会碰哪层”。
    """
    mysql_counts = _mysql_counts_for_lifecycle(rows)
    vector_docs = rows.get("vector_documents", [])
    vector_result = {"count": len([item for item in vector_docs if not item.get("error")])}
    session_ids = {
        str(item.get("session_id"))
        for table in ("memory_events", "conversations", "memories", "scenarios", "pipeline_states")
        for item in rows.get(table, [])
        if item.get("session_id") and not str(item.get("session_id")).startswith("__")
    }
    session_id = next(iter(session_ids)) if len(session_ids) == 1 else None
    return {
        "cleanup_dry_run": build_lifecycle_impact_summary(
            operation="cleanup",
            mysql_counts=mysql_counts,
            vector_result=vector_result,
            sandbox_paths=[],
            session_id=session_id,
            dry_run=True,
        ),
        "archive_dry_run": build_lifecycle_impact_summary(
            operation="archive",
            mysql_counts=mysql_counts,
            vector_result=vector_result,
            sandbox_paths=[],
            session_id=session_id,
            dry_run=True,
        ),
        "scope_inferred_from_export": "session" if session_id else "user_or_mixed",
        "vector_docs_counted": vector_result["count"],
    }


def _recover_command_for_payload(payload: dict[str, Any]) -> str:
    """根据任务 payload 生成最小恢复命令，诊断包里只给建议，不直接执行。"""
    command = ["python -m app.ops.cli recover", "--execute"]
    user_id = payload.get("user_id")
    session_id = payload.get("session_id")
    if isinstance(user_id, str) and user_id:
        command.extend(["--user-id", user_id])
    if isinstance(session_id, str) and session_id:
        command.extend(["--session-id", session_id])
    return " ".join(command)


def _build_pipeline_recovery_plan(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把卡住任务翻译成 checkpoint recovery 计划。

    TencentDB-Agent-Memory 的诊断包会告诉你 pipeline 卡住后怎么恢复。这里不直接
    触碰 RQ，只在导出摘要里说明：哪些任务会被 requeue，哪些 running 任务需要
    收口成 failed，哪些 failed 任务需要先修复根因再人工重试。
    """
    plan: list[dict[str, Any]] = []
    for task in tasks:
        status = task.get("status")
        if status not in {"running", "queued", "pending", "failed"}:
            continue
        payload = task.get("payload") if isinstance(task.get("payload"), dict) else {}
        task_type = str(task.get("task_type") or "")
        stage = payload.get("stage") or TASK_STAGE_HINTS.get(task_type, task_type or "unknown")
        if status in {"queued", "pending"}:
            recovery_action = "requeue_same_task_id"
            explanation = "recover 会复用原 memo_tasks.id 重新入队，避免重复创建任务行。"
        elif status == "running":
            recovery_action = "mark_failed_then_retry_if_needed"
            explanation = "running 可能是 worker 中断遗留；recover 会先标 failed，防止假运行状态长期卡住。"
        else:
            recovery_action = "manual_fix_then_retry"
            explanation = "failed 不会被自动重跑；先修复 error_message 指向的根因，再按阶段重新触发。"
        plan.append(
            {
                "task_id": task.get("id"),
                "task_type": task_type,
                "stage": stage,
                "status": status,
                "user_id": payload.get("user_id"),
                "session_id": payload.get("session_id"),
                "recovery_action": recovery_action,
                "recommended_command": _recover_command_for_payload(payload),
                "explanation": explanation,
                "error_message": task.get("error_message"),
            }
        )
    return plan[:30]


def _task_matches_pipeline_state(task: dict[str, Any], state: dict[str, Any]) -> bool:
    """判断一个 memo_task 是否属于当前 session 的流水线。

    诊断导出里既要看 L1/L2/L3 checkpoint，也要看 summary/embedding/reindex
    这类副作用任务。任务的归属主要写在 payload 里；如果 payload 缺少范围字段，
    就保守地不塞进某个 session 的快照，避免误导排障。
    """
    payload = task.get("payload") if isinstance(task.get("payload"), dict) else {}
    task_user_id = payload.get("user_id")
    task_session_id = payload.get("session_id")
    state_user_id = state.get("user_id")
    state_session_id = state.get("session_id")

    if task_user_id is not None and state_user_id is not None and task_user_id != state_user_id:
        return False
    if task_session_id is not None and state_session_id is not None and task_session_id != state_session_id:
        return False
    return bool(task_user_id or task_session_id)


def _build_pipeline_stage_snapshots(
    pipeline_states: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """把 pipeline_state 原始字段解释成 L1/L2/L3 状态机。

    TencentDB-Agent-Memory 的诊断导出不是只给数据库字段，而是要告诉你流水线
    卡在哪一层。这里复用 app 内部状态机解释逻辑，让导出包直接包含
    waiting / ready / done / failed、checkpoint 游标和 retry 建议。
    """

    snapshots: list[dict[str, Any]] = []
    for state in pipeline_states[:20]:
        schedule = build_pipeline_schedule_snapshot(type("PipelineStateView", (), state)())
        stage_snapshot = build_pipeline_stage_snapshot(state, schedule)
        matched_tasks = [task for task in tasks if _task_matches_pipeline_state(task, state)]
        task_stage_snapshot = build_pipeline_task_stage_snapshot(matched_tasks)
        blocking_summary = build_pipeline_blocking_summary(stage_snapshot, task_stage_snapshot)
        snapshots.append(
            {
                "session_id": state.get("session_id"),
                "user_id": state.get("user_id"),
                "needs_attention": stage_snapshot.get("needs_attention"),
                "mode": stage_snapshot.get("mode"),
                "checkpoint": stage_snapshot.get("checkpoint", {}),
                "stages": stage_snapshot.get("stages", {}),
                "next_actions": stage_snapshot.get("next_actions", []),
                "retry_actions": stage_snapshot.get("retry_actions", []),
                "last_failure": stage_snapshot.get("last_failure"),
                "task_stage_status": task_stage_snapshot,
                "blocking_summary": blocking_summary,
            }
        )
    return snapshots


def _load_playback_history_records(history_path: Path, *, limit: int = 20) -> list[dict[str, Any]]:
    """读取固定回放质量历史 JSONL。

    回放历史不是 MySQL 真源，而是质量评估账本。诊断包读取它，是为了判断
    当前问题是偶发，还是最近几次 prompt/recall 改动已经持续退化。
    """
    return load_playback_history(history_path, limit=limit)


def _build_playback_history_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """把回放历史压成诊断包里的质量趋势摘要。"""
    return summarize_playback_history(records)


def build_diagnostic_summary(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """把 MySQL 快照压成一份排障入口摘要。

    `mysql_snapshot.json` 负责保留完整证据；这个 summary 负责像 Tencent 的
    diagnostic report 一样先告诉你：哪层有失败、哪层没有产物、哪里可能卡住。
    """
    events = rows.get("memory_events", [])
    attachments = rows.get("attachments", [])
    chunks = rows.get("event_chunks", [])
    memories = rows.get("memories", [])
    scenarios = rows.get("scenarios", [])
    scenario_operations = rows.get("scenario_operations", [])
    personas = rows.get("personas", [])
    tasks = rows.get("memo_tasks", [])
    pipeline_states = rows.get("pipeline_states", [])
    playback_history = rows.get("_playback_history", [])
    projection_index = rows.get("_projection_index")
    task_context_summary = rows.get("_task_context_summary", {})
    if not isinstance(task_context_summary, dict):
        task_context_summary = {}

    failed_tasks = [task for task in tasks if task.get("status") == "failed"]
    running_tasks = [task for task in tasks if task.get("status") == "running"]
    queued_tasks = [task for task in tasks if task.get("status") == "queued"]
    failed_pipeline_states = [
        state
        for state in pipeline_states
        if state.get("last_failed_stage") or state.get("last_error_message")
    ]

    summary_pending_events = [event for event in events if event.get("summary_status") == "pending"]
    summary_failed_events = [event for event in events if event.get("summary_status") == "failed"]
    embedding_statuses = {
        "conversations": _count_by(rows.get("conversations", []), "embedding_status"),
        "memories": _count_by(memories, "embedding_status"),
        "scenarios": _count_by(scenarios, "embedding_status"),
        "personas": _count_by(personas, "embedding_status"),
    }

    health_flags = {
        "has_failed_tasks": bool(failed_tasks),
        "has_running_tasks": bool(running_tasks),
        "has_pipeline_failures": bool(failed_pipeline_states),
        "has_pending_summaries": bool(summary_pending_events),
        "has_failed_summaries": bool(summary_failed_events),
        "has_l1_memories": bool(memories),
        "has_active_scenarios": any(item.get("status") == "active" for item in scenarios),
        "has_active_persona": any(item.get("status") == "active" for item in personas),
        "has_task_context_offload": bool(task_context_summary.get("has_offload")),
    }

    latest_quality_metrics = _latest_quality_metrics(tasks)
    l2_checkpoint_skips = _extract_l2_checkpoint_skips(tasks)
    shutdown_flush_diagnostics = _extract_shutdown_flush_diagnostics(events)
    worker_recovery_diagnostics = _extract_worker_recovery_diagnostics(events)
    health_flags["has_shutdown_flush_issue"] = bool(shutdown_flush_diagnostics["has_shutdown_flush_issue"])
    health_flags["has_worker_recovery_events"] = bool(worker_recovery_diagnostics["has_worker_recovery_events"])
    health_flags["has_l2_checkpoint_skips"] = bool(l2_checkpoint_skips)
    scenario_inflation_diagnostics = build_scenario_inflation_diagnostics(scenarios)
    scenario_operation_timeline = build_scenario_operation_timeline(tasks, operations=scenario_operations)
    pipeline_recovery_plan = _build_pipeline_recovery_plan(tasks)
    pipeline_stage_snapshots = _build_pipeline_stage_snapshots(pipeline_states, tasks)
    playback_history_summary = _build_playback_history_summary(playback_history)
    health_flags["has_playback_trace_gaps"] = int(playback_history_summary.get("recall_trace_missing_total") or 0) > 0
    projection_readability_summary = _build_projection_readability_summary(
        projection_index if isinstance(projection_index, dict) else None
    )
    retrieval_backend_report = build_retrieval_backend_report()
    diagnostic_actions = _build_diagnostic_actions(
        health_flags=health_flags,
        latest_quality_metrics=latest_quality_metrics,
        shutdown_flush_diagnostics=shutdown_flush_diagnostics,
        worker_recovery_diagnostics=worker_recovery_diagnostics,
        scenario_inflation_diagnostics=scenario_inflation_diagnostics,
        retrieval_backend_report=retrieval_backend_report,
        playback_history_summary=playback_history_summary,
    )

    return {
        "health_flags": health_flags,
        "diagnostic_actions": diagnostic_actions,
        "shutdown_flush_diagnostics": shutdown_flush_diagnostics,
        "worker_recovery_diagnostics": worker_recovery_diagnostics,
        "scenario_inflation_diagnostics": scenario_inflation_diagnostics,
        "scenario_operation_timeline": scenario_operation_timeline,
        "l2_checkpoint_skips": l2_checkpoint_skips,
        "pipeline_recovery_plan": pipeline_recovery_plan,
        "pipeline_stage_snapshots": pipeline_stage_snapshots,
        "task_context_summary": task_context_summary,
        "playback_history_summary": playback_history_summary,
        "projection_readability_summary": projection_readability_summary,
        "retrieval_backend_report": retrieval_backend_report,
        "retention_policy_snapshot": build_retention_policy_snapshot(),
        "lifecycle_impact_preview": _build_lifecycle_impact_preview(rows),
        "counts": {name: len(value) for name, value in rows.items()},
        "event_type_counts": _count_by(events, "event_type"),
        "summary_status_counts": _count_by(events, "summary_status"),
        "chunk_type_counts": _count_by(chunks, "chunk_type"),
        "attachment_type_counts": _count_by(attachments, "attachment_type"),
        "memory_type_counts": _count_by(memories, "memory_type"),
        "scenario_status_counts": _count_by(scenarios, "status"),
        "scenario_type_counts": _count_by(scenarios, "scenario_type"),
        "task_status_counts": _count_by(tasks, "status"),
        "task_type_counts": _count_by(tasks, "task_type"),
        "embedding_status_counts": embedding_statuses,
        "latest_quality_metrics": latest_quality_metrics,
        "pipeline_failures": [
            {
                "id": state.get("id"),
                "session_id": state.get("session_id"),
                "last_l1_event_id": state.get("last_l1_event_id"),
                "last_l1_turn_id": state.get("last_l1_turn_id"),
                "last_l2_memory_id": state.get("last_l2_memory_id"),
                "last_l3_scenario_id": state.get("last_l3_scenario_id"),
                "last_failed_stage": state.get("last_failed_stage"),
                "last_error_message": state.get("last_error_message"),
                "updated_at": state.get("updated_at"),
            }
            for state in failed_pipeline_states[:20]
        ],
        "pipeline_checkpoint_snapshot": [
            {
                "id": state.get("id"),
                "session_id": state.get("session_id"),
                "conversation_count": state.get("conversation_count"),
                "pending_conversation_count": state.get("pending_conversation_count"),
                "last_l1_event_id": state.get("last_l1_event_id"),
                "last_l1_turn_id": state.get("last_l1_turn_id"),
                "last_l1_memory_id": state.get("last_l1_memory_id"),
                "last_l2_memory_id": state.get("last_l2_memory_id"),
                "last_l2_scenario_id": state.get("last_l2_scenario_id"),
                "last_l3_scenario_id": state.get("last_l3_scenario_id"),
                "last_persona_id": state.get("last_persona_id"),
                "last_failed_stage": state.get("last_failed_stage"),
                "updated_at": state.get("updated_at"),
            }
            for state in pipeline_states[:20]
        ],
        "stuck_tasks": [
            {
                "id": task.get("id"),
                "task_type": task.get("task_type"),
                "status": task.get("status"),
                "updated_at": task.get("updated_at"),
                "error_message": task.get("error_message"),
            }
            for task in (failed_tasks + running_tasks + queued_tasks)[:30]
        ],
        "notes": [
            "failed/running/queued tasks 用来判断 worker 或外部服务是否卡住。",
            "pipeline_recovery_plan 用来判断 queued/pending/running/failed 任务应该 requeue、收口还是人工修复。",
            "summary_status_counts 用来判断长文本滚动摘要是否积压或失败。",
            "latest_quality_metrics 用来判断 L1/L2/L3 是被过滤、去重，还是没有候选。",
            "embedding_status_counts 用来判断 SQL 真源和 Milvus 索引副本是否同步。",
            "task_context_summary 用来判断短期 offload 是否真的省 token、是否可按 node_id 下钻。",
            "retrieval_backend_report 用来判断 recall 当前是正式 FTS/BM25，还是 LIKE/BM25 兜底。",
        ],
    }


def _markdown_value(value: Any) -> str:
    """把诊断值转成 Markdown 表格里的安全短文本。"""
    if value is None:
        return ""
    text = str(_redact_value(value))
    return text.replace("\n", " ").replace("|", "\\|")


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    """生成简单 Markdown 表格，诊断导出包可直接阅读。"""
    if not rows:
        return "_无记录_"
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(_markdown_value(item) for item in row) + " |" for row in rows]
    return "\n".join([head, sep, *body])


def build_diagnostic_markdown(summary: dict[str, Any]) -> str:
    """把 JSON 诊断摘要转换成人眼优先阅读的 Markdown 报告。

    JSON 适合程序继续处理；Markdown 适合拿到诊断包后先扫一眼：
    哪些健康标志异常、pipeline checkpoint 卡在哪、下一步看哪里。
    """
    health_flags = summary.get("health_flags") if isinstance(summary.get("health_flags"), dict) else {}
    actions = summary.get("diagnostic_actions") if isinstance(summary.get("diagnostic_actions"), list) else []
    checkpoints = summary.get("pipeline_checkpoint_snapshot") if isinstance(summary.get("pipeline_checkpoint_snapshot"), list) else []
    stage_snapshots = summary.get("pipeline_stage_snapshots") if isinstance(summary.get("pipeline_stage_snapshots"), list) else []
    failures = summary.get("pipeline_failures") if isinstance(summary.get("pipeline_failures"), list) else []
    stuck_tasks = summary.get("stuck_tasks") if isinstance(summary.get("stuck_tasks"), list) else []
    l2_checkpoint_skips = summary.get("l2_checkpoint_skips") if isinstance(summary.get("l2_checkpoint_skips"), list) else []
    recovery_plan = summary.get("pipeline_recovery_plan") if isinstance(summary.get("pipeline_recovery_plan"), list) else []
    scenario_timeline = summary.get("scenario_operation_timeline") if isinstance(summary.get("scenario_operation_timeline"), dict) else {}
    scenario_timeline_records = scenario_timeline.get("records") if isinstance(scenario_timeline.get("records"), list) else []
    playback_summary = summary.get("playback_history_summary") if isinstance(summary.get("playback_history_summary"), dict) else {}
    projection_summary = (
        summary.get("projection_readability_summary")
        if isinstance(summary.get("projection_readability_summary"), dict)
        else {}
    )
    latest_recall_traces = projection_summary.get("latest_recall_traces") if isinstance(projection_summary.get("latest_recall_traces"), list) else []
    task_context_summary = summary.get("task_context_summary") if isinstance(summary.get("task_context_summary"), dict) else {}
    token_tracker = task_context_summary.get("token_tracker") if isinstance(task_context_summary.get("token_tracker"), dict) else {}
    l15_boundary = task_context_summary.get("l15_boundary") if isinstance(task_context_summary.get("l15_boundary"), dict) else {}
    retrieval_backend = summary.get("retrieval_backend_report") if isinstance(summary.get("retrieval_backend_report"), dict) else {}
    worker_recovery = (
        summary.get("worker_recovery_diagnostics")
        if isinstance(summary.get("worker_recovery_diagnostics"), dict)
        else {}
    )
    worker_recovery_events = worker_recovery.get("events") if isinstance(worker_recovery.get("events"), list) else []
    vector_lane = retrieval_backend.get("vector_lane") if isinstance(retrieval_backend.get("vector_lane"), dict) else {}
    keyword_lane = retrieval_backend.get("keyword_lane") if isinstance(retrieval_backend.get("keyword_lane"), dict) else {}
    fusion = retrieval_backend.get("fusion") if isinstance(retrieval_backend.get("fusion"), dict) else {}

    sections = [
        "# memo 诊断摘要",
        "",
        "## 健康标志",
        _markdown_table(
            ["flag", "value"],
            [[key, value] for key, value in sorted(health_flags.items())],
        ),
        "",
        "## 建议动作",
        _markdown_table(
            ["level", "area", "action"],
            [[item.get("level"), item.get("area"), item.get("action")] for item in actions if isinstance(item, dict)],
        ),
        "",
        "## Retrieval Backend",
        _markdown_table(
            ["strategy", "keyword_backend", "readiness", "vector", "keyword", "fusion", "next_action"],
            [
                [
                    retrieval_backend.get("strategy"),
                    retrieval_backend.get("keyword_backend"),
                    retrieval_backend.get("readiness"),
                    f"{vector_lane.get('backend')} top_k={vector_lane.get('top_k')}" if vector_lane else "",
                    keyword_lane.get("description") if keyword_lane else "",
                    f"{fusion.get('method')} enabled={fusion.get('enabled')}" if fusion else "",
                    (retrieval_backend.get("next_actions") or [""])[0] if isinstance(retrieval_backend.get("next_actions"), list) else "",
                ]
            ],
        ),
        "",
        "## Pipeline Checkpoint",
        _markdown_table(
            [
                "session_id",
                "pending",
                "l1_event",
                "l1_turn",
                "l1_memory",
                "l2_memory",
                "l2_scenario",
                "l3_scenario",
                "persona",
                "failed_stage",
                "updated_at",
            ],
            [
                [
                    item.get("session_id"),
                    item.get("pending_conversation_count"),
                    item.get("last_l1_event_id"),
                    item.get("last_l1_turn_id"),
                    item.get("last_l1_memory_id"),
                    item.get("last_l2_memory_id"),
                    item.get("last_l2_scenario_id"),
                    item.get("last_l3_scenario_id"),
                    item.get("last_persona_id"),
                    item.get("last_failed_stage"),
                    item.get("updated_at"),
                ]
                for item in checkpoints
                if isinstance(item, dict)
            ],
        ),
        "",
        "## Pipeline Stage State",
        _markdown_table(
            ["session_id", "mode", "attention", "blocking", "severity", "l1", "l2", "l3", "summary", "embedding", "reindex", "next_action"],
            [
                [
                    item.get("session_id"),
                    item.get("mode"),
                    item.get("needs_attention"),
                    (item.get("blocking_summary") or {}).get("blocking_stage") if isinstance(item.get("blocking_summary"), dict) else None,
                    (item.get("blocking_summary") or {}).get("severity") if isinstance(item.get("blocking_summary"), dict) else None,
                    (item.get("stages") or {}).get("l1", {}).get("status") if isinstance(item.get("stages"), dict) else None,
                    (item.get("stages") or {}).get("l2", {}).get("status") if isinstance(item.get("stages"), dict) else None,
                    (item.get("stages") or {}).get("l3", {}).get("status") if isinstance(item.get("stages"), dict) else None,
                    ((item.get("task_stage_status") or {}).get("stages") or {}).get("summary", {}).get("status")
                    if isinstance(item.get("task_stage_status"), dict)
                    else None,
                    ((item.get("task_stage_status") or {}).get("stages") or {}).get("embedding", {}).get("status")
                    if isinstance(item.get("task_stage_status"), dict)
                    else None,
                    ((item.get("task_stage_status") or {}).get("stages") or {}).get("reindex", {}).get("status")
                    if isinstance(item.get("task_stage_status"), dict)
                    else None,
                    (item.get("next_actions") or [""])[0] if isinstance(item.get("next_actions"), list) else "",
                ]
                for item in stage_snapshots
                if isinstance(item, dict)
            ],
        ),
        "",
        "## Pipeline 失败",
        _markdown_table(
            ["session_id", "stage", "error", "l1_event", "l2_memory", "l3_scenario", "updated_at"],
            [
                [
                    item.get("session_id"),
                    item.get("last_failed_stage"),
                    item.get("last_error_message"),
                    item.get("last_l1_event_id"),
                    item.get("last_l2_memory_id"),
                    item.get("last_l3_scenario_id"),
                    item.get("updated_at"),
                ]
                for item in failures
                if isinstance(item, dict)
            ],
        ),
        "",
        "## 卡住的任务",
        _markdown_table(
            ["id", "task_type", "status", "error", "updated_at"],
            [
                [
                    item.get("id"),
                    item.get("task_type"),
                    item.get("status"),
                    item.get("error_message"),
                    item.get("updated_at"),
                ]
                for item in stuck_tasks
                if isinstance(item, dict)
            ],
        ),
        "",
        "## Pipeline Recovery Plan",
        _markdown_table(
            ["task_id", "task_type", "stage", "status", "action", "command", "explanation"],
            [
                [
                    item.get("task_id"),
                    item.get("task_type"),
                    item.get("stage"),
                    item.get("status"),
                    item.get("recovery_action"),
                    item.get("recommended_command"),
                    item.get("explanation"),
                ]
                for item in recovery_plan
                if isinstance(item, dict)
            ],
        ),
        "",
        "## L2 Checkpoint Skips",
        _markdown_table(
            ["task_id", "reason", "built", "updated", "merged", "source_memory_ids", "updated_at"],
            [
                [
                    item.get("task_id"),
                    item.get("checkpoint_skip_reason"),
                    item.get("built_count"),
                    item.get("updated_count"),
                    item.get("merged_count"),
                    item.get("source_memory_ids"),
                    item.get("updated_at"),
                ]
                for item in l2_checkpoint_skips
                if isinstance(item, dict)
            ],
        ),
        "",
        "## Worker Recovery Audit",
        _markdown_table(
            ["event_id", "reason", "scope", "recovered", "task_ids", "requeued", "requeued_ids", "created_at"],
            [
                [
                    item.get("event_id"),
                    item.get("reason"),
                    item.get("scope"),
                    item.get("recovered_count"),
                    item.get("task_ids"),
                    item.get("requeued_count"),
                    item.get("requeued_task_ids"),
                    item.get("created_at"),
                ]
                for item in worker_recovery_events[:10]
                if isinstance(item, dict)
            ],
        ),
        "",
        "## L2 Scene Timeline",
        _markdown_table(
            ["source", "action", "reason", "target", "transition", "evidence", "drift_hint"],
            [
                [
                    item.get("source"),
                    item.get("effective_action"),
                    item.get("reason"),
                    item.get("target_scenario_id"),
                    item.get("transition_summary"),
                    (item.get("evidence_summary") or {}).get("next_drilldown") if isinstance(item.get("evidence_summary"), dict) else None,
                    item.get("drift_hint"),
                ]
                for item in scenario_timeline_records[:10]
                if isinstance(item, dict)
            ],
        ),
        "",
        "## Short-term Offload",
        _markdown_table(
            [
                "has_offload",
                "nodes",
                "refs",
                "events",
                "tokens",
                "estimators",
                "l15_stage",
                "delay_l1",
                "auto_extract",
                "resume_after_s",
                "exact",
                "fallback",
            ],
            [
                [
                    task_context_summary.get("has_offload"),
                    task_context_summary.get("node_count"),
                    task_context_summary.get("ref_count"),
                    task_context_summary.get("task_event_count"),
                    token_tracker.get("total_original_estimated_tokens"),
                    token_tracker.get("estimator_counts"),
                    l15_boundary.get("stage"),
                    l15_boundary.get("should_delay_l1"),
                    l15_boundary.get("auto_extract_allowed"),
                    l15_boundary.get("resume_after_seconds"),
                    token_tracker.get("exact_event_count"),
                    token_tracker.get("fallback_event_count"),
                ]
            ],
        ),
        "",
        "## Playback Quality Trend",
        _markdown_table(
            [
                "available",
                "records",
                "latest_status",
                "status_counts",
                "latest_session",
                "trace_missing_total",
                "latest_trace_missing",
            ],
            [
                [
                    playback_summary.get("available"),
                    playback_summary.get("record_count"),
                    (playback_summary.get("latest") or {}).get("quality_gate_status") if isinstance(playback_summary.get("latest"), dict) else None,
                    playback_summary.get("status_counts"),
                    (playback_summary.get("latest") or {}).get("session_id") if isinstance(playback_summary.get("latest"), dict) else None,
                    playback_summary.get("recall_trace_missing_total"),
                    playback_summary.get("latest_recall_trace_missing_count"),
                ]
            ],
        ),
        "",
        "## Projection Navigation",
        _markdown_table(
            ["available", "file_counts", "latest_recall_trace", "next_action"],
            [
                [
                    projection_summary.get("available"),
                    projection_summary.get("file_counts"),
                    (latest_recall_traces[0] or {}).get("relative_path") if latest_recall_traces else "",
                    (projection_summary.get("next_actions") or [""])[0]
                    if isinstance(projection_summary.get("next_actions"), list)
                    else "",
                ]
            ],
        ),
        "",
        "## Latest Recall Traces",
        _markdown_table(
            ["path", "updated_at", "size", "preview"],
            [
                [
                    item.get("relative_path"),
                    item.get("updated_at"),
                    item.get("size_bytes"),
                    item.get("preview"),
                ]
                for item in latest_recall_traces
                if isinstance(item, dict)
            ],
        ),
        "",
        "## 排查顺序",
        "1. 先看健康标志和建议动作。",
        "2. 再看 Pipeline Checkpoint，确认 L1/L2/L3 分别处理到哪个输入游标。",
        "3. 再看 Pipeline Recovery Plan，判断任务应 requeue、收口 failed，还是先人工修复。",
        "4. 然后看 `mysql_snapshot.json` 里的 `memo_tasks`、`memory_events`、`memories`、`scenarios`、`personas`。",
        "5. 再看 Short-term Offload，确认大工具日志是否进入 refs、token 统计是否正常。",
        "6. 最后看 `projections/` 里的 scenario/persona/recall trace/task_context 白盒投影。",
        "",
    ]
    return "\n".join(sections)


def _session_filter(query, model: Any, *, user_id: str, session_id: str | None):
    """给带 user_id/session_id 的表统一加过滤条件。"""
    query = query.where(model.user_id == user_id)
    if session_id is not None and hasattr(model, "session_id"):
        query = query.where(model.session_id == session_id)
    return query


def _collect_rows(db: Session, *, user_id: str, session_id: str | None, limit: int) -> dict[str, list[dict[str, Any]]]:
    """从 MySQL 收集诊断所需的 L0/L1/L2/L3 和任务数据。"""
    events = db.execute(
        _session_filter(
            select(MemoryEvent).order_by(desc(MemoryEvent.id)).limit(limit),
            MemoryEvent,
            user_id=user_id,
            session_id=session_id,
        )
    ).scalars().all()
    event_ids = [event.id for event in events]

    conversations = db.execute(
        _session_filter(
            select(Conversation).order_by(desc(Conversation.id)).limit(limit),
            Conversation,
            user_id=user_id,
            session_id=session_id,
        )
    ).scalars().all()
    attachments = db.execute(
        _session_filter(
            select(Attachment).order_by(desc(Attachment.id)).limit(limit),
            Attachment,
            user_id=user_id,
            session_id=session_id,
        )
    ).scalars().all()
    chunks = []
    event_links = []
    if event_ids:
        chunks = db.execute(
            select(EventChunk)
            .where(EventChunk.event_id.in_(event_ids))
            .order_by(desc(EventChunk.id))
            .limit(limit * 4)
        ).scalars().all()
        event_links = db.execute(
            select(EventAttachment)
            .where(EventAttachment.event_id.in_(event_ids))
            .order_by(EventAttachment.event_id.asc(), EventAttachment.position.asc())
        ).scalars().all()

    memories = db.execute(
        _session_filter(
            select(Memory).order_by(desc(Memory.id)).limit(limit),
            Memory,
            user_id=user_id,
            session_id=session_id,
        )
    ).scalars().all()
    scenarios = db.execute(
        _session_filter(
            select(Scenario).order_by(desc(Scenario.id)).limit(limit),
            Scenario,
            user_id=user_id,
            session_id=session_id,
        )
    ).scalars().all()
    scenario_operations = db.execute(
        _session_filter(
            select(ScenarioOperation).order_by(desc(ScenarioOperation.id)).limit(limit),
            ScenarioOperation,
            user_id=user_id,
            session_id=session_id,
        )
    ).scalars().all()
    personas = db.execute(
        select(Persona)
        .where(Persona.user_id == user_id)
        .order_by(desc(Persona.id))
        .limit(limit)
    ).scalars().all()
    pipeline_states = db.execute(
        _session_filter(
            select(MemoPipelineState).order_by(desc(MemoPipelineState.id)).limit(limit),
            MemoPipelineState,
            user_id=user_id,
            session_id=session_id,
        )
    ).scalars().all()

    # memo_tasks 没有独立 user_id/session_id 字段，所以先按时间取最近记录，再用 payload 做轻量过滤。
    recent_tasks = db.execute(select(MemoTask).order_by(desc(MemoTask.id)).limit(limit * 3)).scalars().all()
    tasks = []
    for task in recent_tasks:
        payload = task.payload if isinstance(task.payload, dict) else {}
        if payload.get("user_id") != user_id:
            continue
        if session_id is not None and payload.get("session_id") != session_id:
            continue
        tasks.append(task)
        if len(tasks) >= limit:
            break

    try:
        from app.integrations.milvus import get_milvus_index

        vector_documents = [
            _redact_value(row)
            for row in get_milvus_index().list_documents(user_id=user_id, session_id=session_id, limit=limit)
        ]
    except Exception as exc:
        vector_documents = [{"error": f"{type(exc).__name__}: {exc}"}]

    return {
        "conversations": [
            _row_to_dict(row, ["id", "event_id", "session_id", "user_id", "turn_id", "role", "content", "content_json", "embedding_status", "created_at"])
            for row in conversations
        ],
        "memory_events": [
            _row_to_dict(
                row,
                [
                    "id",
                    "event_id",
                    "request_id",
                    "user_id",
                    "session_id",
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
                    "summary_text",
                    "summary_status",
                    "summary_model",
                    "error_message",
                    "dedupe_key",
                    "created_at",
                    "updated_at",
                ],
            )
            for row in events
        ],
        "attachments": [
            _row_to_dict(
                row,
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
                    "created_at",
                    "updated_at",
                ],
            )
            for row in attachments
        ],
        "event_attachments": [
            _row_to_dict(row, ["id", "event_id", "attachment_id", "position", "created_at"])
            for row in event_links
        ],
        "event_chunks": [
            _row_to_dict(row, ["id", "event_id", "chunk_index", "chunk_type", "content", "content_hash", "source_span", "created_at"])
            for row in chunks
        ],
        "memories": [
            _row_to_dict(row, ["id", "session_id", "user_id", "memory_type", "content", "scene_hint", "scene_reason", "priority", "source_refs", "embedding_status", "created_at", "updated_at"])
            for row in memories
        ],
        "scenarios": [
            _row_to_dict(row, ["id", "user_id", "session_id", "title", "summary", "source_memory_ids", "scenario_type", "heat", "evidence_count", "last_touched_at", "status", "embedding_status", "created_at", "updated_at"])
            for row in scenarios
        ],
        "scenario_operations": [
            _row_to_dict(
                row,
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
            for row in scenario_operations
        ],
        "personas": [
            _row_to_dict(row, ["id", "user_id", "version", "content", "source_scenario_ids", "status", "embedding_status", "created_at", "updated_at"])
            for row in personas
        ],
        "memo_tasks": [
            _row_to_dict(row, ["id", "task_type", "status", "payload", "error_message", "created_at", "updated_at"])
            for row in tasks
        ],
        "pipeline_states": [
            _row_to_dict(
                row,
                [
                    "id",
                    "user_id",
                    "session_id",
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
                    "created_at",
                    "updated_at",
                ],
            )
            for row in pipeline_states
        ],
        "vector_documents": vector_documents,
    }


def _copy_tree_if_exists(source: Path, target: Path) -> bool:
    """复制白盒投影目录；不存在时跳过。"""
    if not source.exists():
        return False
    if source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return True
    shutil.copytree(source, target, dirs_exist_ok=True)
    return True


def _copy_projection_files(output_dir: Path, *, user_id: str, session_id: str | None) -> dict[str, bool]:
    """复制 scenario/persona/recall trace 等 Markdown 镜像。"""
    sandbox = Path(get_settings().TARGET_FILE_SANDBOX)
    projection_dir = output_dir / "projections"
    copied = {
        "scenario_blocks": _copy_tree_if_exists(
            sandbox / "scenario_blocks" / user_id,
            projection_dir / "scenario_blocks",
        ),
        "persona": _copy_tree_if_exists(
            sandbox / "persona" / user_id,
            projection_dir / "persona",
        ),
        "recall_traces": False,
        "scenario_snapshots": _copy_tree_if_exists(
            sandbox / "snapshots" / "scenarios" / user_id,
            projection_dir / "snapshots" / "scenarios",
        ),
        "persona_snapshots": _copy_tree_if_exists(
            sandbox / "snapshots" / "personas" / user_id,
            projection_dir / "snapshots" / "personas",
        ),
        "task_context": False,
    }
    recall_source = sandbox / "recall_traces" / user_id
    if session_id:
        recall_source = recall_source / session_id
    copied["recall_traces"] = _copy_tree_if_exists(recall_source, projection_dir / "recall_traces")
    if session_id:
        copied["task_context"] = _copy_tree_if_exists(
            sandbox / "task_context" / user_id / session_id,
            projection_dir / "task_context",
        )
    return copied


def _preview_markdown_file(path: Path, *, max_chars: int = 500) -> str:
    """读取 Markdown 文件开头作为诊断索引预览，并做脱敏处理。"""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    preview = text[:max_chars].strip()
    if len(text) > max_chars:
        preview = f"{preview}\n..."
    return _redact_text(preview)


def _build_projection_index(projection_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """为已复制的白盒投影生成索引，方便诊断包里直接定位可读文件。"""
    categories = {
        "scenario_blocks": projection_dir / "scenario_blocks",
        "persona": projection_dir / "persona",
        "recall_traces": projection_dir / "recall_traces",
        "scenario_snapshots": projection_dir / "snapshots" / "scenarios",
        "persona_snapshots": projection_dir / "snapshots" / "personas",
        "task_context": projection_dir / "task_context",
    }
    index: dict[str, list[dict[str, Any]]] = {}
    for category, root in categories.items():
        entries: list[dict[str, Any]] = []
        if root.exists():
            patterns = ["*.md"]
            if category == "task_context":
                patterns = ["*.md", "*.mmd", "*.json", "*.jsonl"]
            if category in {"scenario_snapshots", "persona_snapshots"}:
                patterns = ["*.json"]
            paths = sorted({path for pattern in patterns for path in root.rglob(pattern)})
            for path in paths:
                try:
                    stat = path.stat()
                except OSError:
                    continue
                entries.append(
                    {
                        "name": path.name,
                        "relative_path": path.relative_to(projection_dir).as_posix(),
                        "size_bytes": stat.st_size,
                        "updated_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                        "preview": _preview_markdown_file(path),
                    }
                )
        index[category] = entries
    return index


def _build_projection_readability_summary(projection_index: dict[str, list[dict[str, Any]]] | None) -> dict[str, Any]:
    """把白盒投影索引压成诊断摘要里的导航信息。

    `projection_index.json` 是完整文件清单；这里给 `diagnostic_summary`
    一个更轻的入口：先看每类投影数量，再直接打开最近的 recall trace。
    这贴近 Tencent 的白盒排查体验：不是让用户先翻目录，而是报告直接告诉他看哪份 trace。
    """

    if not isinstance(projection_index, dict):
        return {
            "available": False,
            "file_counts": {},
            "latest_recall_traces": [],
            "next_actions": ["本次诊断摘要没有接收到 projection_index；请查看 projection_index.json 或确认投影复制是否完成。"],
        }

    file_counts = {category: len(files) for category, files in projection_index.items() if isinstance(files, list)}
    recall_traces = projection_index.get("recall_traces") if isinstance(projection_index.get("recall_traces"), list) else []
    latest_recall_traces = sorted(
        [item for item in recall_traces if isinstance(item, dict)],
        key=lambda item: str(item.get("updated_at") or ""),
        reverse=True,
    )[:5]
    return {
        "available": bool(any(file_counts.values())),
        "file_counts": dict(sorted(file_counts.items())),
        "latest_recall_traces": [
            {
                "relative_path": item.get("relative_path"),
                "updated_at": item.get("updated_at"),
                "size_bytes": item.get("size_bytes"),
                "preview": item.get("preview"),
            }
            for item in latest_recall_traces
        ],
        "next_actions": [
            "优先打开 latest_recall_traces[0].relative_path，检查本轮 persona/scenario/memory/summary/raw chunk 的注入与裁剪。",
            "如果 recall trace 为空，先确认本次导出是否指定了 session_id，或 recall trace 写入是否开启。",
        ],
    }


def _normalize_snapshot_id_list(value: Any) -> list[int]:
    """把 snapshot / MySQL JSON 字段里的 id 列表规整成整数列表。"""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if not isinstance(value, list):
        return []
    ids: list[int] = []
    for item in value:
        if isinstance(item, int):
            ids.append(item)
        elif isinstance(item, str) and item.isdigit():
            ids.append(int(item))
    return ids


def _load_projection_json(projection_dir: Path, item: dict[str, Any]) -> dict[str, Any] | None:
    """从 projection_index 条目读取 JSON 文件；读失败时返回 None，诊断导出不中断。"""
    relative_path = item.get("relative_path")
    if not isinstance(relative_path, str):
        return None
    path = projection_dir / relative_path
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _find_row_by_id(rows: list[dict[str, Any]], row_id: Any) -> dict[str, Any] | None:
    """按 id 从 MySQL 快照行里找当前记录。"""
    try:
        normalized_id = int(row_id)
    except (TypeError, ValueError):
        return None
    for row in rows:
        if row.get("id") == normalized_id:
            return row
    return None


def _scenario_snapshot_field_changes(current: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    """生成 scenario 回滚字段差异，帮助诊断包提前说明回滚会改什么。"""
    changes: dict[str, Any] = {}
    for field in ["title", "summary", "session_id", "scenario_type", "heat", "evidence_count", "status"]:
        current_value = current.get(field)
        snapshot_value = before.get(field)
        if current_value != snapshot_value:
            changes[field] = {"current": current_value, "restore_to": snapshot_value}

    current_ids = _normalize_snapshot_id_list(current.get("source_memory_ids"))
    snapshot_ids = _normalize_snapshot_id_list(before.get("source_memory_ids"))
    if current_ids != snapshot_ids:
        changes["source_memory_ids"] = {
            "current": current_ids,
            "restore_to": snapshot_ids,
            "added_by_rollback": [item for item in snapshot_ids if item not in current_ids],
            "removed_by_rollback": [item for item in current_ids if item not in snapshot_ids],
        }
    return changes


def _active_persona_rows_referencing_scenario(rows: dict[str, list[dict[str, Any]]], scenario_id: int) -> list[dict[str, Any]]:
    """查找当前活跃 persona 是否引用了待回滚 scenario。"""
    impacted: list[dict[str, Any]] = []
    for persona in rows.get("personas", []):
        if persona.get("status") != "active":
            continue
        source_ids = _normalize_snapshot_id_list(persona.get("source_scenario_ids"))
        if scenario_id in source_ids:
            impacted.append(
                {
                    "id": persona.get("id"),
                    "version": persona.get("version"),
                    "status": persona.get("status"),
                    "source_scenario_ids": source_ids,
                }
            )
    return impacted


def _build_rollback_preview_summary(
    rows: dict[str, list[dict[str, Any]]],
    *,
    projection_dir: Path,
    projection_index: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """为诊断包生成 L2/L3 快照回滚风险摘要。

    真正回滚仍由业务命令执行；这里不改数据库，只把 snapshot、当前 MySQL
    行、活跃 persona 引用关系拼成 dry-run 预览，方便导出包离线判断风险。
    """
    scenario_previews: list[dict[str, Any]] = []
    persona_previews: list[dict[str, Any]] = []

    for item in projection_index.get("scenario_snapshots", []):
        snapshot = _load_projection_json(projection_dir, item)
        before = snapshot.get("before") if isinstance(snapshot, dict) else None
        if not isinstance(before, dict):
            continue
        current = _find_row_by_id(rows.get("scenarios", []), before.get("id"))
        scenario_id = int(before["id"]) if isinstance(before.get("id"), int | str) and str(before.get("id")).isdigit() else None
        active_persona_impacts = (
            _active_persona_rows_referencing_scenario(rows, scenario_id) if isinstance(scenario_id, int) else []
        )
        field_changes = _scenario_snapshot_field_changes(current, before) if current else {}
        scenario_previews.append(
            {
                "snapshot": item.get("relative_path"),
                "reason": snapshot.get("reason") if isinstance(snapshot, dict) else None,
                "scenario_id": before.get("id"),
                "title": before.get("title"),
                "current_row_found": current is not None,
                "field_changes": field_changes,
                "will_update_mysql_row": current is not None,
                "will_rewrite_projection_files": current is not None,
                "will_mark_embedding_pending": current is not None,
                "active_persona_impacts": active_persona_impacts,
                "recommend_refresh_persona": bool(active_persona_impacts),
                "risk_notes": [
                    "当前活跃 persona 引用了该 scenario；回滚后建议刷新 persona。"
                    if active_persona_impacts
                    else "未发现当前活跃 persona 直接引用该 scenario。",
                    "当前 MySQL 行不存在，不能直接执行回滚；请先确认 snapshot 是否属于已删除场景。"
                    if current is None
                    else "回滚会改写当前 scenario 行，并需要重建投影和向量。",
                ],
            }
        )

    active_personas = [persona for persona in rows.get("personas", []) if persona.get("status") == "active"]
    current_active = active_personas[0] if active_personas else None
    for item in projection_index.get("persona_snapshots", []):
        snapshot = _load_projection_json(projection_dir, item)
        before = snapshot.get("before") if isinstance(snapshot, dict) else None
        if not isinstance(before, dict):
            continue
        persona_previews.append(
            {
                "snapshot": item.get("relative_path"),
                "reason": snapshot.get("reason") if isinstance(snapshot, dict) else None,
                "snapshot_persona_id": before.get("id"),
                "snapshot_version": before.get("version"),
                "current_active_persona_id": current_active.get("id") if current_active else None,
                "current_active_version": current_active.get("version") if current_active else None,
                "will_create_new_active_version": True,
                "will_deactivate_current_active": current_active is not None,
                "content_preview": _redact_text(str(before.get("content", "")))[:300],
                "risk_notes": [
                    "Persona 回滚会写入一个新的 active 版本，而不是把旧行原地改回。",
                    "执行后需要重建 persona Markdown 投影和 persona 向量索引。",
                ],
            }
        )

    return {
        "counts": {
            "scenario_snapshot_count": len(scenario_previews),
            "persona_snapshot_count": len(persona_previews),
            "scenario_with_active_persona_impact": sum(
                1 for item in scenario_previews if item.get("recommend_refresh_persona")
            ),
        },
        "scenario_rollback_previews": scenario_previews,
        "persona_rollback_previews": persona_previews,
        "notes": [
            "该文件是诊断包里的 dry-run 预览，不会修改 MySQL、Markdown 投影或 Milvus。",
            "真正执行回滚后，scenario/persona embedding_status 会进入 pending，需要 worker 或 reindex 补齐向量。",
        ],
    }


def build_rollback_preview_markdown(preview: dict[str, Any]) -> str:
    """把 L2/L3 回滚 dry-run 摘要转成人眼优先阅读的 Markdown。

    JSON 更适合程序继续处理；Markdown 更适合导出包里快速扫一眼：
    哪个 snapshot 会改字段、是否牵连 active persona、执行后要不要重建向量。
    """
    counts = preview.get("counts") if isinstance(preview.get("counts"), dict) else {}
    scenario_previews = (
        preview.get("scenario_rollback_previews")
        if isinstance(preview.get("scenario_rollback_previews"), list)
        else []
    )
    persona_previews = (
        preview.get("persona_rollback_previews")
        if isinstance(preview.get("persona_rollback_previews"), list)
        else []
    )

    scenario_rows: list[list[Any]] = []
    for item in scenario_previews:
        if not isinstance(item, dict):
            continue
        field_changes = item.get("field_changes") if isinstance(item.get("field_changes"), dict) else {}
        scenario_rows.append(
            [
                item.get("scenario_id"),
                item.get("title"),
                item.get("snapshot"),
                sorted(field_changes.keys()),
                item.get("recommend_refresh_persona"),
                [impact.get("id") for impact in item.get("active_persona_impacts", []) if isinstance(impact, dict)],
                item.get("will_mark_embedding_pending"),
            ]
        )

    persona_rows: list[list[Any]] = []
    for item in persona_previews:
        if not isinstance(item, dict):
            continue
        persona_rows.append(
            [
                item.get("snapshot_persona_id"),
                item.get("snapshot_version"),
                item.get("snapshot"),
                item.get("current_active_persona_id"),
                item.get("current_active_version"),
                item.get("will_create_new_active_version"),
                item.get("will_deactivate_current_active"),
            ]
        )

    notes = preview.get("notes") if isinstance(preview.get("notes"), list) else []
    sections = [
        "# L2/L3 回滚预览摘要",
        "",
        "这个文件是诊断包里的 dry-run 解释，不会修改 MySQL、Markdown 投影或 Milvus。",
        "",
        "## 数量",
        _markdown_table(
            ["scenario_snapshots", "persona_snapshots", "scenario_with_persona_impact"],
            [
                [
                    counts.get("scenario_snapshot_count"),
                    counts.get("persona_snapshot_count"),
                    counts.get("scenario_with_active_persona_impact"),
                ]
            ],
        ),
        "",
        "## L2 Scenario Snapshot 风险",
        _markdown_table(
            [
                "scenario_id",
                "title",
                "snapshot",
                "changed_fields",
                "refresh_persona",
                "active_persona_ids",
                "embedding_pending",
            ],
            scenario_rows,
        ),
        "",
        "## L3 Persona Snapshot 风险",
        _markdown_table(
            [
                "snapshot_persona_id",
                "snapshot_version",
                "snapshot",
                "current_active_id",
                "current_active_version",
                "create_new_active",
                "deactivate_current",
            ],
            persona_rows,
        ),
        "",
        "## 说明",
        "\n".join(f"- {_markdown_value(item)}" for item in notes) if notes else "_无额外说明_",
        "",
    ]
    return "\n".join(sections)


def export_diagnostic(*, user_id: str, session_id: str | None, output_dir: Path, limit: int = 500, make_archive: bool = True) -> Path:
    """导出某个用户/会话的诊断数据，并返回导出目录或压缩包路径。"""
    settings = get_settings()
    output_dir.mkdir(parents=True, exist_ok=True)

    engine = create_engine(settings.database_url_sync, future=True)
    session_factory = sessionmaker(bind=engine, future=True)
    with session_factory() as db:
        rows = _collect_rows(db, user_id=user_id, session_id=session_id, limit=limit)
    engine.dispose()
    # 固定回放历史是质量评估账本，不属于 MySQL 真源；导出时额外并入摘要，
    # 让排障包能回答“这次质量问题是不是近期持续退化”。
    rows["_playback_history"] = _load_playback_history_records(
        Path(settings.TARGET_FILE_SANDBOX) / "playback" / "playback_history.jsonl",
        limit=20,
    )
    if session_id is not None:
        rows["_task_context_summary"] = build_task_context_summary(user_id=user_id, session_id=session_id)
    else:
        rows["_task_context_summary"] = {
            "has_offload": False,
            "reason": "diagnostic_export_without_session_id",
            "next_actions": ["短期 task_context 是 session 级投影；指定 --session-id 后可导出 refs、Mermaid 和 token tracker。"],
        }

    _write_json(output_dir / "mysql_snapshot.json", rows)
    copied = _copy_projection_files(output_dir, user_id=user_id, session_id=session_id)
    projection_index = _build_projection_index(output_dir / "projections")
    _write_json(output_dir / "projection_index.json", projection_index)
    # projection_index 是白盒镜像索引，不属于 MySQL 真源；只注入诊断摘要，mysql_snapshot 保持纯数据快照。
    rows["_projection_index"] = projection_index
    diagnostic_summary = build_diagnostic_summary(rows)
    _write_json(output_dir / "diagnostic_summary.json", diagnostic_summary)
    (output_dir / "diagnostic_summary.md").write_text(
        build_diagnostic_markdown(diagnostic_summary),
        encoding="utf-8",
    )
    rollback_preview_summary = _build_rollback_preview_summary(
        rows,
        projection_dir=output_dir / "projections",
        projection_index=projection_index,
    )
    _write_json(output_dir / "rollback_preview_summary.json", rollback_preview_summary)
    (output_dir / "rollback_preview_summary.md").write_text(
        build_rollback_preview_markdown(rollback_preview_summary),
        encoding="utf-8",
    )

    manifest = {
        "app": settings.APP_NAME,
        "env": settings.APP_ENV,
        "exported_at": _now_stamp(),
        "user_id": user_id,
        "session_id": session_id,
        "limit": limit,
        "tables": {name: len(value) for name, value in rows.items()},
        "health_flags": diagnostic_summary["health_flags"],
        "projection_files_copied": copied,
        "projection_file_counts": {name: len(files) for name, files in projection_index.items()},
        "rollback_preview_counts": rollback_preview_summary["counts"],
        "notes": [
            "memory_events 是文本事件真源。",
            "attachments 是附件真源元信息，文件本体仍在 sandbox / 对象存储。",
            "event_chunks / summary_text / Milvus 文档都是派生表示或检索副本，不是真源。",
        ],
    }
    _write_json(output_dir / "manifest.json", _redact_value(manifest))
    (output_dir / "README.md").write_text(
        "# memo diagnostic export\n\n"
        "这个目录用于排查 memo 记忆链路问题。\n\n"
        "- `mysql_snapshot.json`: L0/L1/L2/L3、任务和 checkpoint 快照。\n"
        "- `diagnostic_summary.json`: 任务状态、摘要状态、索引状态、质量指标、生命周期策略、清理/归档影响预览和排查动作。\n"
        "- `diagnostic_summary.md`: 人眼优先阅读的排障摘要，包含健康标志、pipeline 游标和建议动作。\n"
        "- `manifest.json`: 导出参数和每类数据数量。\n"
        "- `projection_index.json`: 已复制白盒投影的文件索引，可快速定位 recall trace / persona / scenario / task_context Markdown。\n"
        "- `rollback_preview_summary.json`: L2/L3 snapshot 回滚 dry-run 风险摘要，可看字段差异和 persona 影响。\n"
        "- `rollback_preview_summary.md`: 人眼优先阅读的 L2/L3 回滚风险表格。\n"
        "- `projections/`: scenario_blocks、persona、recall_trace、task_context refs 等白盒镜像。\n\n"
        "排查顺序建议：先看 `diagnostic_summary.json` 里的 `diagnostic_actions`，"
        "再看 `pipeline_states` 和 `memo_tasks`，最后看 "
        "`memory_events -> memories -> scenarios -> personas` 的追溯链。\n",
        encoding="utf-8",
    )

    if not make_archive:
        return output_dir

    archive_base = output_dir.with_suffix("")
    archive_path = shutil.make_archive(str(archive_base), "gztar", root_dir=output_dir)
    return Path(archive_path)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="导出 memo 用户/会话诊断数据。")
    parser.add_argument("--user-id", required=True, help="要导出的 user_id。")
    parser.add_argument("--session-id", default=None, help="可选，只导出某个 session_id。")
    parser.add_argument("--output-dir", default=None, help="可选，导出目录；默认写入 TARGET_FILE_SANDBOX/diagnostics。")
    parser.add_argument("--limit", type=int, default=500, help="每类表最多导出的记录数。")
    parser.add_argument("--no-archive", action="store_true", help="只保留目录，不生成 tar.gz。")
    return parser.parse_args()


def main() -> None:
    """脚本入口。"""
    args = parse_args()
    default_root = Path(get_settings().TARGET_FILE_SANDBOX) / "diagnostics"
    session_part = args.session_id or "all-sessions"
    output_dir = Path(args.output_dir) if args.output_dir else default_root / f"{args.user_id}-{session_part}-{_now_stamp()}"
    result = export_diagnostic(
        user_id=args.user_id,
        session_id=args.session_id,
        output_dir=output_dir,
        limit=args.limit,
        make_archive=not args.no_archive,
    )
    print(f"诊断数据已导出: {result}")


if __name__ == "__main__":
    main()
