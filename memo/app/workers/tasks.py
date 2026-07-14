"""RQ worker 任务定义：把 memo 主链的异步步骤串起来。

这里的任务分两类：
- 业务推进任务：`extract_l1`、`build_l2`、`refresh_persona`，成功后会推进 pipeline checkpoint。
- 派生副本任务：摘要、chunk 向量、memory/scenario/persona 向量，只负责补建检索副本。

注意：
- RQ job 成功不等于业务层推进成功，必须以 `memo_tasks.status` 和 pipeline checkpoint 为准。
- worker 只编排主链函数，不在这里写提取 prompt、场景合并或 persona 规则。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from collections.abc import Callable
from datetime import UTC
from datetime import datetime
from datetime import timedelta
from typing import Any
from uuid import uuid4

from rq.exceptions import NoSuchJobError
from rq.job import Job
from sqlalchemy import select

from app.core.config import get_settings
from app.db.models.event import MemoryEvent
from app.db.models.memory import Memory
from app.db.models.task import MemoTask
from app.db.models.persona import Persona
from app.db.models.scenario import Scenario
from app.db.session import AsyncSessionLocal
from app.integrations.rq import get_queue
from app.memo.extract import extract_l1_memories_for_session
from app.memo.long_text_summary import summarize_event_by_id
from app.memo.pipeline import mark_l1_completed
from app.memo.pipeline import mark_l2_completed
from app.memo.pipeline import mark_idle_extract_scheduled
from app.memo.pipeline import mark_pipeline_failed
from app.memo.pipeline import mark_persona_completed
from app.memo.pipeline import should_schedule_l2
from app.memo.pipeline import should_schedule_idle_extract
from app.memo.pipeline import should_schedule_persona
from app.memo.persona import refresh_persona_for_user
from app.memo.scenario import build_l2_scenarios_for_user
from app.memo.storage import create_memo_task
from app.memo.storage import create_memory_event
from app.memo.storage import get_memory_event_by_id
from app.memo.storage import get_memory_by_id
from app.memo.storage import get_memo_task
from app.memo.storage import get_or_create_pipeline_state
from app.memo.storage import get_persona_by_id
from app.memo.storage import list_idle_pipeline_states
from app.memo.storage import replace_event_chunks
from app.memo.storage import get_scenario_by_id
from app.memo.storage import update_memory_embedding_status
from app.memo.storage import update_memo_task
from app.memo.storage import update_persona_embedding_status
from app.memo.storage import update_scenario_embedding_status
from app.memo.vector_index import build_raw_event_chunks
from app.memo.vector_index import build_summary_event_chunks
from app.memo.vector_index import build_vector_documents_for_event_summary
from app.memo.vector_index import build_vector_document_for_memory
from app.memo.vector_index import build_vector_document_for_persona
from app.memo.vector_index import build_vector_document_for_scenario
from app.memo.vector_index import build_vector_documents_for_event
from app.memo.vector_index import upsert_documents


PIPELINE_TASK_STAGES = {
    "extract_l1": "extract_l1",
    "build_l2": "build_l2",
    "refresh_persona": "refresh_persona",
}

# worker 启动时允许自动重试的失败任务。这里故意不包含所有任务：
# - 主链任务失败常见原因是模型/服务临时不可用，重启 worker 后值得补跑；
# - 向量化等副本任务失败通常需要先确认 Milvus/embedding 状态，避免启动时刷屏。
STARTUP_RETRY_TASK_TYPES = {"extract_l1", "build_l2", "refresh_persona", "summarize_event"}
STARTUP_RETRY_MAX_ATTEMPTS = 1
STARTUP_RETRY_LIMIT = 50
RUNNING_TASK_ACTIVE_RQ_STATUSES = {"queued", "started", "deferred", "scheduled"}
RUNNING_TASK_FAILED_RQ_STATUSES = {"failed", "stopped", "canceled"}


def _job_spec_for_task(task_type: str, payload: dict[str, Any]) -> tuple[str, list[Any], dict[str, Any]]:
    """把 memo_tasks 的 task_type/payload 转成 RQ job 调用参数。

    新任务入队和 worker 启动恢复 queued 任务都会复用这里，避免恢复路径和
    正常路径支持的任务类型不一致。
    """
    if task_type == "extract_l1":
        return "app.workers.tasks.extract_l1_task", [payload["session_id"], payload["user_id"]], {}
    if task_type == "build_l2":
        return "app.workers.tasks.build_l2_task", [payload["user_id"]], {"session_id": payload.get("session_id")}
    if task_type == "refresh_persona":
        return "app.workers.tasks.refresh_persona_task", [payload["user_id"]], {}
    if task_type == "embed_event_chunks":
        return "app.workers.tasks.embed_event_chunks_task", [payload["event_id"]], {}
    if task_type == "embed_event_summary":
        return "app.workers.tasks.embed_event_summary_task", [payload["event_id"]], {}
    if task_type == "embed_memory":
        return "app.workers.tasks.embed_memory_task", [payload["memory_id"]], {}
    if task_type == "summarize_event":
        return "app.workers.tasks.summarize_event_task", [payload["event_id"]], {}
    if task_type == "embed_scenario":
        return "app.workers.tasks.embed_scenario_task", [payload["scenario_id"]], {}
    if task_type == "embed_persona":
        return "app.workers.tasks.embed_persona_task", [payload["persona_id"]], {}
    if task_type == "reindex_vectors":
        return (
            "app.workers.tasks.reindex_vectors_task",
            [payload.get("doc_type", "all")],
            {"user_id": payload.get("user_id"), "session_id": payload.get("session_id")},
        )
    # 未知 task_type 在恢复路径里必须显式报错，避免 silently 丢任务。
    raise ValueError(f"Unsupported follow-up task type: {task_type}")


def _task_matches_recovery_scope(task: MemoTask, *, user_id: str | None = None, session_id: str | None = None) -> bool:
    """判断一个任务是否属于本次恢复范围。

    worker 启动时不传 user/session，表示全局恢复；HostAdapter shutdown flush
    会传入当前宿主范围，避免关闭一个 session 时误动其他用户的任务。
    """

    if not user_id and not session_id:
        # 不传范围时表示 worker 启动全局恢复，所有中断任务都属于处理范围。
        return True
    payload = task.payload if isinstance(task.payload, dict) else {}
    return bool(
        (user_id and payload.get("user_id") == user_id)
        or (session_id and payload.get("session_id") == session_id)
    )


def _normalize_rq_job_status(status: Any) -> str | None:
    """把 RQ 的状态对象收敛成稳定字符串。"""
    if status is None:
        return None
    if hasattr(status, "value"):
        return str(status.value).lower()
    return str(status).lower()


def _fetch_rq_job_status(job_id: str) -> tuple[Job | None, str | None]:
    """读取 RQ job 及其当前状态；job 不存在时返回 `(None, None)`。"""
    try:
        job = Job.fetch(job_id, connection=get_queue().connection)
    except NoSuchJobError:
        return None, None
    return job, _normalize_rq_job_status(job.get_status(refresh=False))


async def _mark_task_failed_with_pipeline(
    session: Any,
    *,
    task: MemoTask,
    payload: dict[str, Any],
    error_message: str,
) -> None:
    """统一把任务落成 failed，并在需要时同步标记 pipeline 失败阶段。"""
    await update_memo_task(session, task, status="failed", payload=payload, error_message=error_message)

    stage = payload.get("stage") or PIPELINE_TASK_STAGES.get(task.task_type)
    payload_user_id = payload.get("user_id")
    payload_session_id = payload.get("session_id") or payload_user_id
    if isinstance(payload_user_id, str) and isinstance(payload_session_id, str) and isinstance(stage, str):
        # 只有主链任务才同步更新 pipeline_state；embedding/reindex 等副本任务失败不污染 L1/L2/L3 业务状态。
        await mark_pipeline_failed(
            session,
            user_id=payload_user_id,
            session_id=payload_session_id,
            stage=stage,
            error_message=error_message,
        )


def _running_task_reconcile_decision(task: MemoTask, payload: dict[str, Any]) -> dict[str, Any]:
    """根据 rq_job_id 和 RQ 当前状态判断这条 running 任务应如何收口。"""
    job_id = payload.get("rq_job_id")
    if not isinstance(job_id, str) or not job_id.strip():
        return {
            "action": "mark_failed",
            "reason": "missing_rq_job_id",
            "rq_job_id": job_id,
            "rq_status": None,
            "error_message": "running 任务缺少 rq_job_id，无法确认真实队列状态。",
        }

    _, job_status = _fetch_rq_job_status(job_id)
    if job_status is None:
        return {
            "action": "mark_failed",
            "reason": "rq_job_missing",
            "rq_job_id": job_id,
            "rq_status": None,
            "error_message": "running 任务对应的 RQ job 已不存在，可能已超时、崩溃或被清理。",
        }
    if job_status in RUNNING_TASK_ACTIVE_RQ_STATUSES:
        return {
            "action": "keep_running",
            "reason": "rq_job_active",
            "rq_job_id": job_id,
            "rq_status": job_status,
            "error_message": None,
        }
    if job_status in RUNNING_TASK_FAILED_RQ_STATUSES:
        return {
            "action": "mark_failed",
            "reason": "rq_job_failed",
            "rq_job_id": job_id,
            "rq_status": job_status,
            "error_message": f"RQ job 当前状态为 {job_status}，数据库里的 running 已失真。",
        }
    if job_status == "finished":
        return {
            "action": "mark_failed",
            "reason": "rq_job_finished_but_db_running",
            "rq_job_id": job_id,
            "rq_status": job_status,
            "error_message": "RQ job 已 finished，但 memo_tasks 仍停在 running，任务状态需要人工/系统收口。",
        }
    return {
        "action": "keep_running",
        "reason": "unknown_rq_status",
        "rq_job_id": job_id,
        "rq_status": job_status,
        "error_message": None,
    }


async def reconcile_running_tasks(
    reason: str = "running_task_reconciled",
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    dry_run: bool = True,
    record_audit_event: bool = False,
    stale_seconds: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """对账僵尸 running 任务，把 RQ 已结束但数据库仍 running 的任务收口为 failed。"""
    settings = get_settings()
    effective_stale_seconds = max(0, stale_seconds if stale_seconds is not None else settings.RUNNING_TASK_RECONCILE_STALE_SECONDS)
    effective_limit = max(1, limit if limit is not None else settings.RUNNING_TASK_RECONCILE_LIMIT)
    stale_before = datetime.now(UTC).replace(tzinfo=None) - timedelta(seconds=effective_stale_seconds)

    inspected: list[dict[str, Any]] = []
    reconciled: list[int] = []
    kept_running: list[int] = []
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(MemoTask)
            .where(MemoTask.status == "running")
            .order_by(MemoTask.updated_at.asc(), MemoTask.id.asc())
            .limit(effective_limit)
        )
        running_tasks = [
            task
            for task in result.scalars().all()
            if _task_matches_recovery_scope(task, user_id=user_id, session_id=session_id)
            and (task.updated_at is None or task.updated_at <= stale_before)
        ]
        for task in running_tasks:
            payload = dict(task.payload or {})
            decision = _running_task_reconcile_decision(task, payload)
            inspected.append(
                {
                    "task_id": task.id,
                    "task_type": task.task_type,
                    "status": task.status,
                    "updated_at": str(task.updated_at) if task.updated_at else None,
                    "user_id": payload.get("user_id"),
                    "session_id": payload.get("session_id"),
                    "rq_job_id": decision.get("rq_job_id"),
                    "rq_status": decision.get("rq_status"),
                    "action": decision["action"],
                    "reason": decision["reason"],
                    "error_message": decision.get("error_message"),
                }
            )
            if decision["action"] != "mark_failed":
                kept_running.append(task.id)
                continue
            if dry_run:
                continue
            payload["reconciled_running_task"] = True
            payload["reconcile_reason"] = reason
            payload["reconciled_from_status"] = "running"
            await _mark_task_failed_with_pipeline(
                session,
                task=task,
                payload=payload,
                error_message=str(decision["error_message"]),
            )
            reconciled.append(task.id)

    result_payload: dict[str, Any] = {
        "operation": "reconcile_running",
        "dry_run": dry_run,
        "reason": reason,
        "scope": {"user_id": user_id, "session_id": session_id},
        "stale_seconds": effective_stale_seconds,
        "limit": effective_limit,
        "candidate_count": len(inspected),
        "candidates": inspected,
        "reconciled_count": len(reconciled),
        "reconciled_task_ids": reconciled,
        "kept_running_count": len(kept_running),
        "kept_running_task_ids": kept_running,
        "next_action": (
            "确认候选无误后，追加 --execute 执行收口。"
            if dry_run
            else "已完成 running 任务收口；如需补跑失败主链任务，请继续执行 memo recover 或 pipeline-retry。"
        ),
    }
    if record_audit_event and not dry_run and reconciled:
        audit_event = await _write_worker_recovery_event(reason=reason, result=result_payload, user_id=user_id, session_id=session_id)
        result_payload["audit_event_id"] = audit_event.get("event_id")
        result_payload["audit_event_sql_id"] = audit_event.get("id")
    return result_payload


async def recover_interrupted_tasks(
    reason: str = "worker_restarted",
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    record_audit_event: bool = True,
) -> dict[str, Any]:
    """worker 启动时恢复上次异常中断留下的 running/queued/pending 任务。

    RQ 进程被强制关闭时，数据库里的 `memo_tasks.status` 可能停在
    `running`、`queued` 或未来扩展的 `pending`。这会让页面看起来像流水线一直卡住。这里采用保守策略：
    - 启动时把旧 running 标记为 failed，避免重复执行半截任务
    - 把旧 queued/pending 任务重新入队，复用原 task_id，不新增数据库任务行
    - 把失败阶段写入 pipeline_state，方便用户知道卡在哪一层
    - 如果传入 user_id/session_id，只恢复当前宿主范围内的任务
    """
    recovered: list[int] = []
    requeued: list[int] = []
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(MemoTask).where(MemoTask.status.in_(["running", "queued", "pending"])))
        interrupted_tasks = [
            task
            for task in result.scalars().all()
            if _task_matches_recovery_scope(task, user_id=user_id, session_id=session_id)
        ]
        for task in interrupted_tasks:
            payload = dict(task.payload or {})
            if task.status in {"queued", "pending"}:
                try:
                    # queued/pending 任务优先尝试重入队，因为它们还没真正开始执行。
                    job_path, args, kwargs = _job_spec_for_task(task.task_type, payload)
                    job = get_queue().enqueue(job_path, *args, task_id=task.id, **kwargs)
                    payload["requeued_by_worker"] = True
                    payload["recovered_from_status"] = task.status
                    payload["recovery_reason"] = reason
                    payload["rq_job_id"] = job.id
                    await update_memo_task(session, task, status="queued", payload=payload)
                    requeued.append(task.id)
                    continue
                except Exception as exc:
                    # 连重入队都失败时，再把任务标 failed，避免它永远卡在 queued/pending。
                    payload["requeue_failed_by_worker"] = True
                    payload["recovery_reason"] = reason
                    await update_memo_task(session, task, status="failed", payload=payload, error_message=str(exc))
                    recovered.append(task.id)
                    continue

            payload["recovered_by_worker"] = True
            payload["recovery_reason"] = reason
            error_message = f"任务在 worker 启动恢复时被标记为失败: {reason}"
            await _mark_task_failed_with_pipeline(session, task=task, payload=payload, error_message=error_message)
            recovered.append(task.id)
    result = {
        "recovered_count": len(recovered),
        "task_ids": recovered,
        "scope": {"user_id": user_id, "session_id": session_id},
    }
    if requeued:
        result["requeued_count"] = len(requeued)
        result["requeued_task_ids"] = requeued
    if record_audit_event:
        audit_event = await _write_worker_recovery_event(reason=reason, result=result, user_id=user_id, session_id=session_id)
        result["audit_event_id"] = audit_event.get("event_id")
        result["audit_event_sql_id"] = audit_event.get("id")
    return result


async def retry_failed_tasks_on_startup(
    reason: str = "worker_startup_retry_failed",
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    record_audit_event: bool = True,
    max_attempts: int = STARTUP_RETRY_MAX_ATTEMPTS,
    limit: int = STARTUP_RETRY_LIMIT,
) -> dict[str, Any]:
    """worker 启动时自动重排少量可重试的 failed 任务。

    这解决本地开发里常见的场景：模型配置、余额或本地服务修好后，用户重启
    worker，希望之前卡住的 `extract_l1` 自动补跑。为避免坏配置无限循环，这里
    用 `startup_retry_count` 限制次数，并只处理白名单任务类型。
    """

    requeued: list[int] = []
    skipped: list[dict[str, Any]] = []
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(MemoTask)
            .where(MemoTask.status == "failed", MemoTask.task_type.in_(STARTUP_RETRY_TASK_TYPES))
            .order_by(MemoTask.updated_at.desc(), MemoTask.id.desc())
            .limit(limit)
        )
        failed_tasks = [
            task
            for task in result.scalars().all()
            if _task_matches_recovery_scope(task, user_id=user_id, session_id=session_id)
        ]
        for task in failed_tasks:
            payload = dict(task.payload or {})
            retry_count = int(payload.get("startup_retry_count") or 0)
            if retry_count >= max_attempts:
                skipped.append({"task_id": task.id, "reason": "retry_limit_reached", "retry_count": retry_count})
                continue
            try:
                job_path, args, kwargs = _job_spec_for_task(task.task_type, payload)
                job = get_queue().enqueue(job_path, *args, task_id=task.id, **kwargs)
                payload["startup_retry_count"] = retry_count + 1
                payload["requeued_failed_by_worker_startup"] = True
                payload["recovery_reason"] = reason
                payload["rq_job_id"] = job.id
                await update_memo_task(session, task, status="queued", payload=payload, error_message=None)
                requeued.append(task.id)
            except Exception as exc:
                skipped.append({"task_id": task.id, "reason": "requeue_failed", "error": str(exc)})
    result_payload = {
        "retried_count": len(requeued),
        "retried_task_ids": requeued,
        "skipped": skipped,
        "scope": {"user_id": user_id, "session_id": session_id},
    }
    if record_audit_event and (requeued or skipped):
        audit_event = await _write_worker_recovery_event(reason=reason, result=result_payload, user_id=user_id, session_id=session_id)
        result_payload["audit_event_id"] = audit_event.get("event_id")
        result_payload["audit_event_sql_id"] = audit_event.get("id")
    return result_payload


async def _write_worker_recovery_event(
    *,
    reason: str,
    result: dict[str, Any],
    user_id: str | None,
    session_id: str | None,
) -> dict[str, Any]:
    """把 worker 启动恢复结果写入 L0 事件流。

    TencentDB-Agent-Memory 的长期 pipeline 很重视“恢复动作可审计”。这里不新增表，
    而是复用 `memory_events` 写一条系统事件：它不参与 L1 提取，但诊断导出和
    Streamlit 事件面板都能看到 worker 重启时到底收口/重入队了哪些任务。
    """

    scoped_user_id = user_id or "__system__"
    scoped_session_id = session_id or "__worker__"
    recovered_count = int(result.get("recovered_count") or 0)
    requeued_count = int(result.get("requeued_count") or 0)
    event_payload = {
        "reason": reason,
        "scope": {"user_id": user_id, "session_id": session_id},
        "recovered_count": recovered_count,
        "task_ids": result.get("task_ids", []),
        "requeued_count": requeued_count,
        "requeued_task_ids": result.get("requeued_task_ids", []),
        "next_actions": [
            "查看 memo_tasks 中被标记 failed 的任务，确认是否需要 memo pipeline-retry。",
            "确认 requeued 任务已被 RQ worker 消费。",
        ],
    }
    async with AsyncSessionLocal() as session:
        event = await create_memory_event(
            session,
            event_id=f"worker-recovery-{uuid4().hex}",
            user_id=scoped_user_id,
            session_id=scoped_session_id,
            event_type="system_message",
            source="worker",
            actor="rq_worker",
            status="done",
            content_text=(
                f"worker recovery: recovered={recovered_count}, "
                f"requeued={requeued_count}, reason={reason}"
            ),
            content_json={"worker_recovery_report": event_payload},
            summary_status="not_needed",
            dedupe_key=None,
        )
        await session.commit()
        return {"id": event.id, "event_id": event.event_id}


async def _create_follow_up_task(task_type: str, payload: dict[str, Any]) -> tuple[int, str]:
    """在 worker 内部统一创建 memo_tasks 记录并立即入队。"""
    async with AsyncSessionLocal() as session:
        # follow-up 任务和外部入口任务共用同一套 memo_tasks 表，
        # 这样无论是用户手动触发还是 worker 链式触发，状态查看方式都一致。
        task = await create_memo_task(session, task_type=task_type, payload=payload, status="queued")
    queue = get_queue()
    job_path, args, kwargs = _job_spec_for_task(task_type, payload)
    # 这里不直接调用业务函数，而是统一通过 RQ job_path 入队，确保恢复逻辑和正常调度逻辑一致。
    job = queue.enqueue(job_path, *args, task_id=task.id, **kwargs)
    async with AsyncSessionLocal() as session:
        existing_task = await get_memo_task(session, task.id)
        if existing_task:
            next_payload = dict(existing_task.payload or {})
            # 把新的 rq_job_id 写回 payload，方便追踪同一条链式任务的真正队列实例。
            next_payload["rq_job_id"] = job.id
            await update_memo_task(session, existing_task, status="queued", payload=next_payload)
    return task.id, job.id


async def _run_with_task_status(
    task_id: int | None,
    payload: dict[str, Any],
    func: Callable[[], Awaitable[dict[str, Any]]],
) -> dict[str, Any]:
    """统一处理 memo_tasks 的 running/done/failed 状态切换。"""
    task = None
    async with AsyncSessionLocal() as session:
        if task_id is not None:
            task = await get_memo_task(session, task_id)
            if task:
                current_payload = dict(task.payload or {})
                current_payload.update(payload)
                # 任务真正开始执行业务逻辑时才切到 running，
                # 用来和“只是成功入队但尚未消费”的 queued 状态区分开。
                await update_memo_task(session, task, status="running", payload=current_payload)

    try:
        result = await func()
    except Exception as exc:
        async with AsyncSessionLocal() as session:
            if task_id is not None:
                task = await get_memo_task(session, task_id)
                if task:
                    # 任一步骤抛错都要把任务状态落成 failed，避免 RQ 失败只停留在日志里。
                    current_payload = dict(task.payload or {})
                    current_payload.update(payload)
                    await _mark_task_failed_with_pipeline(
                        session,
                        task=task,
                        payload=current_payload,
                        error_message=str(exc),
                    )
        raise

    async with AsyncSessionLocal() as session:
        if task_id is not None:
            task = await get_memo_task(session, task_id)
            if task:
                next_payload = dict(task.payload or {})
                next_payload.update(payload)
                next_payload.update(result)
                # done 时把业务结果并入 payload，后续诊断无需重新执行任务也能看到产出摘要。
                await update_memo_task(session, task, status="done", payload=next_payload)
    return result


async def _run_extract_l1_task(session_id: str, user_id: str, task_id: int | None = None) -> dict[str, Any]:
    """真正执行 L1 提取，并在成功后触发 memory 向量化与下游 L2。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id)
            result = await extract_l1_memories_for_session(session, session_id=session_id, user_id=user_id)
            # L1 只有在提取逻辑真正跑完后才推进 checkpoint，
            # 这样 pipeline_state 才能准确表示“哪些输入已经被消费过”。
            await mark_l1_completed(
                session,
                user_id=user_id,
                session_id=session_id,
                memory_ids=result.inserted_memory_ids or [],
                source_event_ids=result.source_event_ids or [],
                source_turn_ids=result.source_turn_ids or [],
            )
            embed_job_ids: list[str] = []
            for memory_id in result.inserted_memory_ids or []:
                # 新写入的 memory 需要异步补建向量副本，但这一步不阻塞本次 L1 完成。
                _, job_id = await _create_follow_up_task(
                    "embed_memory",
                    {"memory_id": memory_id, "session_id": session_id, "user_id": user_id},
                )
                embed_job_ids.append(job_id)

            follow_up_job_id = None
            if result.inserted_count > 0:
                should_enqueue_l2 = await should_schedule_l2(
                    session,
                    user_id=user_id,
                    session_id=session_id,
                    last_l2_at=state.last_l2_at,
                    conversation_count=state.conversation_count,
                )
                if should_enqueue_l2:
                    # 只有本轮确实产生了新 L1，并且调度窗口满足阈值时，才继续推进到 L2。
                    _, follow_up_job_id = await _create_follow_up_task(
                        "build_l2",
                        {"user_id": user_id, "session_id": session_id},
                    )
            return {
                "session_id": session_id,
                "user_id": user_id,
                "status": result.status,
                "extracted_count": result.extracted_count,
                "inserted_count": result.inserted_count,
                "quality_metrics": result.quality_metrics or {},
                "inserted_memory_ids": result.inserted_memory_ids or [],
                "source_event_ids": result.source_event_ids or [],
                "source_turn_ids": result.source_turn_ids or [],
                "embed_memory_job_ids": embed_job_ids,
                "follow_up_build_l2_job_id": follow_up_job_id,
            }

    return await _run_with_task_status(task_id, {"session_id": session_id, "user_id": user_id, "stage": "extract_l1"}, _logic)


def _pipeline_state_matches_scope(state: Any, *, user_id: str | None = None, session_id: str | None = None) -> bool:
    """判断 pipeline_state 是否属于本次空闲扫描范围。"""

    if not user_id and not session_id:
        return True
    return bool(
        (user_id and getattr(state, "user_id", None) == user_id)
        or (session_id and getattr(state, "session_id", None) == session_id)
    )


async def scan_idle_pipeline_states(
    reason: str = "idle_timeout",
    task_id: int | None = None,
    *,
    user_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """扫描空闲过久的 session，并补发 L1 提取任务。

    TencentDB-Agent-Memory 的 pipeline 有 idle timeout：用户停止输入后，系统也会
    把当前缓冲内容沉淀掉。这里用 `memo_pipeline_states.updated_at` 作为轻量
    checkpoint，避免需要常驻定时器。
    HostAdapter 可以传入 user_id/session_id，把 shutdown flush 限定到当前宿主范围。
    """

    async def _logic() -> dict[str, Any]:
        settings = get_settings()
        idle_timeout_seconds = max(0, settings.PIPELINE_L1_IDLE_TIMEOUT_SECONDS)
        if idle_timeout_seconds <= 0:
            return {"status": "disabled", "scheduled_count": 0, "scheduled": []}

        idle_before = datetime.now(UTC).replace(tzinfo=None) - timedelta(seconds=idle_timeout_seconds)
        scheduled: list[dict[str, Any]] = []
        async with AsyncSessionLocal() as session:
            states = await list_idle_pipeline_states(
                session,
                idle_before=idle_before,
                limit=max(1, settings.PIPELINE_IDLE_SCAN_LIMIT),
            )
            for state in states:
                if not _pipeline_state_matches_scope(state, user_id=user_id, session_id=session_id):
                    continue
                if not should_schedule_idle_extract(state):
                    continue
                await mark_idle_extract_scheduled(session, state=state)
                follow_up_task_id, job_id = await _create_follow_up_task(
                    "extract_l1",
                    {
                        "user_id": state.user_id,
                        "session_id": state.session_id,
                        "stage": "extract_l1",
                        "trigger": reason,
                    },
                )
                scheduled.append(
                    {
                        "user_id": state.user_id,
                        "session_id": state.session_id,
                        "task_id": follow_up_task_id,
                        "job_id": job_id,
                    }
                )

        return {
            "status": "done",
            "reason": reason,
            "scope": {"user_id": user_id, "session_id": session_id},
            "scheduled_count": len(scheduled),
            "scheduled": scheduled,
        }

    return await _run_with_task_status(
        task_id,
        {"stage": "scan_idle_pipeline", "reason": reason, "user_id": user_id, "session_id": session_id},
        _logic,
    )


async def _run_build_l2_task(
    user_id: str,
    session_id: str | None = None,
    task_id: int | None = None,
) -> dict[str, Any]:
    """真正执行 L2 聚合，并在成功后触发 scenario 向量化与 persona。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id or user_id)
            result = await build_l2_scenarios_for_user(session, user_id=user_id, session_id=session_id)
            scenario_ids = (result.built_scenario_ids or []) + (result.updated_scenario_ids or [])
            # 只有 L2 真正产生、更新或合并了场景，才推进 checkpoint。
            # 如果模型没有给出有效场景，或全部候选被过滤，不能把 L1 游标往前吃掉。
            has_effective_l2_changes = result.built_count > 0 or result.updated_count > 0 or result.merged_count > 0
            checkpoint_skip_reason = None
            if has_effective_l2_changes:
                await mark_l2_completed(
                    session,
                    user_id=user_id,
                    session_id=session_id or user_id,
                    scenario_ids=scenario_ids,
                    source_memory_ids=result.source_memory_ids or [],
                )
            else:
                checkpoint_skip_reason = result.status or "no_effective_l2_changes"

            embed_job_ids: list[str] = []
            for scenario_id in scenario_ids:
                # L2 产物先落 MySQL 真源，再单独补向量副本，避免向量写入失败反向污染主链成功状态。
                _, job_id = await _create_follow_up_task(
                    "embed_scenario",
                    {"scenario_id": scenario_id, "session_id": session_id, "user_id": user_id},
                )
                embed_job_ids.append(job_id)

            follow_up_job_id = None
            if result.built_count > 0 or result.updated_count > 0:
                should_enqueue = await should_schedule_persona(session, user_id=user_id, last_persona_at=state.last_persona_at)
                if should_enqueue:
                    # persona 刷新比 L2 更贵，因此即使 L2 完成，也要再过一次节流判断。
                    _, follow_up_job_id = await _create_follow_up_task("refresh_persona", {"user_id": user_id})

            return {
                "user_id": user_id,
                "session_id": session_id,
                "status": result.status,
                "built_count": result.built_count,
                "updated_count": result.updated_count,
                "merged_count": result.merged_count,
                "quality_metrics": result.quality_metrics or {},
                "l2_checkpoint_advanced": has_effective_l2_changes,
                "checkpoint_skip_reason": checkpoint_skip_reason,
                "built_scenario_ids": result.built_scenario_ids or [],
                "updated_scenario_ids": result.updated_scenario_ids or [],
                "merged_scenario_ids": result.merged_scenario_ids or [],
                "source_memory_ids": result.source_memory_ids or [],
                "embed_scenario_job_ids": embed_job_ids,
                "follow_up_persona_job_id": follow_up_job_id,
            }

    return await _run_with_task_status(task_id, {"user_id": user_id, "session_id": session_id, "stage": "build_l2"}, _logic)


async def _run_refresh_persona_task(user_id: str, task_id: int | None = None) -> dict[str, Any]:
    """真正执行 persona 刷新，并在新版本生成后触发 persona 向量化。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            result = await refresh_persona_for_user(session, user_id=user_id)
            # needs_review 表示 L3 候选画像漂移过大，旧 active persona 被保护下来。
            # 这种情况不能推进 persona checkpoint，否则页面会误以为 L3 已经安全完成。
            l3_checkpoint_advanced = result.status in {"done", "skipped_similar"}
            checkpoint_skip_reason = None if l3_checkpoint_advanced else result.status or "no_effective_persona_refresh"
            if l3_checkpoint_advanced:
                await mark_persona_completed(
                    session,
                    user_id=user_id,
                    session_id=user_id,
                    persona_id=result.persona_id,
                    source_scenario_ids=result.source_scenario_ids or [],
                )

            follow_up_job_id = None
            if result.persona_id is not None and result.status == "done":
                # 只有真正生成了新的 active persona 才需要补向量；
                # skipped_similar 说明沿用旧版本，不应重复创建 embedding 任务。
                _, follow_up_job_id = await _create_follow_up_task(
                    "embed_persona",
                    {"persona_id": result.persona_id, "user_id": user_id},
                )
            return {
                "user_id": user_id,
                "status": result.status,
                "version": result.version,
                "persona_id": result.persona_id,
                "source_scenario_count": result.source_scenario_count,
                "source_memory_count": result.source_memory_count,
                "source_scenario_ids": result.source_scenario_ids or [],
                "quality_metrics": result.quality_metrics or {},
                # L3 checkpoint 是否推进必须写进 task payload，方便 Demo/诊断区区分：
                # refresh_persona 任务 done，并不等于 active persona 已安全推进。
                "l3_checkpoint_advanced": l3_checkpoint_advanced,
                "checkpoint_skip_reason": checkpoint_skip_reason,
                "follow_up_persona_embed_job_id": follow_up_job_id,
            }

    return await _run_with_task_status(task_id, {"user_id": user_id, "stage": "refresh_persona"}, _logic)


async def _run_embed_event_chunks_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """把事件真源切成原文 chunk 后写入 Milvus。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            event = await get_memory_event_by_id(session, event_id)
            if event is None:
                return {"event_id": event_id, "status": "missing"}
            chunk_payloads = build_raw_event_chunks(event)
            chunk_rows = await replace_event_chunks(
                session,
                event_id=event.id,
                chunk_type="raw",
                chunks=chunk_payloads,
            )
            await session.commit()
            documents = build_vector_documents_for_event(
                event,
                embedding_model="pending",
                chunk_rows=chunk_rows,
            )
            await upsert_documents(documents)
            return {
                "event_id": event_id,
                "status": "done",
                "doc_count": len(documents),
                "chunk_count": len(chunk_rows),
            }

    return await _run_with_task_status(task_id, {"event_id": event_id}, _logic)


async def _run_embed_event_summary_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """把事件摘要写入 Milvus，作为长文本主召回通道。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            event = await get_memory_event_by_id(session, event_id)
            if event is None:
                return {"event_id": event_id, "status": "missing"}
            chunk_payloads = build_summary_event_chunks(event)
            chunk_rows = await replace_event_chunks(
                session,
                event_id=event.id,
                chunk_type="summary",
                chunks=chunk_payloads,
            )
            await session.commit()
            documents = build_vector_documents_for_event_summary(
                event,
                embedding_model="pending",
                chunk_rows=chunk_rows,
            )
            if not documents:
                return {"event_id": event_id, "status": "missing_summary"}
            await upsert_documents(documents)
            return {
                "event_id": event_id,
                "status": "done",
                "doc_type": "conversation_summary",
                "doc_count": len(documents),
            }

    return await _run_with_task_status(task_id, {"event_id": event_id}, _logic)


async def _run_embed_memory_task(memory_id: int, task_id: int | None = None) -> dict[str, Any]:
    """把单条 memory 写入 Milvus，并更新 SQL embedding_status。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            memory = await get_memory_by_id(session, memory_id)
            if memory is None:
                return {"memory_id": memory_id, "status": "missing"}
            await upsert_documents([build_vector_document_for_memory(memory, embedding_model="pending")])
            await update_memory_embedding_status(session, memory, "done")
            return {"memory_id": memory_id, "status": "done"}

    try:
        return await _run_with_task_status(task_id, {"memory_id": memory_id}, _logic)
    except Exception:
        async with AsyncSessionLocal() as session:
            memory = await get_memory_by_id(session, memory_id)
            if memory:
                await update_memory_embedding_status(session, memory, "failed")
        raise


async def _run_summarize_event_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """用长文本摘要模型为超长事件生成语义摘要。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            result = await summarize_event_by_id(session, event_id=event_id)
        follow_up_summary_job_id = None
        if result.get("status") == "done":
            _, follow_up_summary_job_id = await _create_follow_up_task(
                "embed_event_summary",
                {"event_id": event_id},
            )
        return {"event_id": event_id, **result, "follow_up_summary_embed_job_id": follow_up_summary_job_id}

    return await _run_with_task_status(task_id, {"event_id": event_id}, _logic)


async def _run_embed_scenario_task(scenario_id: int, task_id: int | None = None) -> dict[str, Any]:
    """把单条 scenario 写入 Milvus，并更新 SQL embedding_status。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            scenario = await get_scenario_by_id(session, scenario_id)
            if scenario is None:
                return {"scenario_id": scenario_id, "status": "missing"}
            await upsert_documents([build_vector_document_for_scenario(scenario, embedding_model="pending")])
            await update_scenario_embedding_status(session, scenario, "done")
            return {"scenario_id": scenario_id, "status": "done"}

    try:
        return await _run_with_task_status(task_id, {"scenario_id": scenario_id}, _logic)
    except Exception:
        async with AsyncSessionLocal() as session:
            scenario = await get_scenario_by_id(session, scenario_id)
            if scenario:
                await update_scenario_embedding_status(session, scenario, "failed")
        raise


async def _run_embed_persona_task(persona_id: int, task_id: int | None = None) -> dict[str, Any]:
    """把单条 persona 写入 Milvus，并更新 SQL embedding_status。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            persona = await get_persona_by_id(session, persona_id)
            if persona is None:
                return {"persona_id": persona_id, "status": "missing"}
            await upsert_documents([build_vector_document_for_persona(persona, embedding_model="pending")])
            await update_persona_embedding_status(session, persona, "done")
            return {"persona_id": persona_id, "status": "done"}

    try:
        return await _run_with_task_status(task_id, {"persona_id": persona_id}, _logic)
    except Exception:
        async with AsyncSessionLocal() as session:
            persona = await get_persona_by_id(session, persona_id)
            if persona:
                await update_persona_embedding_status(session, persona, "failed")
        raise


def extract_l1_task(session_id: str, user_id: str, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：同步包装异步 L1 提取任务。"""
    return asyncio.run(_run_extract_l1_task(session_id=session_id, user_id=user_id, task_id=task_id))


def scan_idle_pipeline_task(reason: str = "idle_timeout", task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：扫描空闲 session 并补发 L1 提取任务。"""
    return asyncio.run(scan_idle_pipeline_states(reason=reason, task_id=task_id))


async def _run_reconcile_running_tasks_task(
    reason: str = "worker_periodic_reconcile_running",
    *,
    task_id: int | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    stale_seconds: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """RQ 里的 running 对账任务：执行模式固定为真实收口，不走 dry-run。"""

    async def _logic() -> dict[str, Any]:
        return await reconcile_running_tasks(
            reason=reason,
            user_id=user_id,
            session_id=session_id,
            dry_run=False,
            record_audit_event=True,
            stale_seconds=stale_seconds,
            limit=limit,
        )

    return await _run_with_task_status(
        task_id,
        {
            "reason": reason,
            "user_id": user_id,
            "session_id": session_id,
            "stale_seconds": stale_seconds,
            "limit": limit,
        },
        _logic,
    )


def reconcile_running_tasks_task(
    reason: str = "worker_periodic_reconcile_running",
    *,
    task_id: int | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    stale_seconds: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """RQ 入口函数：收口僵尸 running 任务。"""
    return asyncio.run(
        _run_reconcile_running_tasks_task(
            reason=reason,
            task_id=task_id,
            user_id=user_id,
            session_id=session_id,
            stale_seconds=stale_seconds,
            limit=limit,
        )
    )


def build_l2_task(user_id: str, session_id: str | None = None, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：同步包装异步 L2 聚合任务。"""
    return asyncio.run(_run_build_l2_task(user_id=user_id, session_id=session_id, task_id=task_id))


def refresh_persona_task(user_id: str, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：同步包装异步 persona 刷新任务。"""
    return asyncio.run(_run_refresh_persona_task(user_id=user_id, task_id=task_id))


def embed_event_chunks_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：写入单条事件的原文 chunk 向量。"""
    return asyncio.run(_run_embed_event_chunks_task(event_id=event_id, task_id=task_id))


def embed_event_summary_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：写入单条事件的摘要向量。"""
    return asyncio.run(_run_embed_event_summary_task(event_id=event_id, task_id=task_id))


def embed_memory_task(memory_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：写入单条 memory 向量。"""
    return asyncio.run(_run_embed_memory_task(memory_id=memory_id, task_id=task_id))


def summarize_event_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：为单条超长事件生成摘要。"""
    return asyncio.run(_run_summarize_event_task(event_id=event_id, task_id=task_id))


def embed_scenario_task(scenario_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：写入单条 scenario 向量。"""
    return asyncio.run(_run_embed_scenario_task(scenario_id=scenario_id, task_id=task_id))


def embed_persona_task(persona_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：写入单条 persona 向量。"""
    return asyncio.run(_run_embed_persona_task(persona_id=persona_id, task_id=task_id))


async def _run_reindex_vectors_task(
    doc_type: str = "all",
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    task_id: int | None = None,
) -> dict[str, Any]:
    """按范围扫描 SQL 真数据，并补建对应向量索引。

    这个任务对应 TencentDB-Agent-Memory retention/rebuild 思路：
    - user_id 为空时才是全库重建
    - session_id 存在时只重建当前会话相关事件、L1、L2
    - persona 是用户级画像，因此只按 user_id 过滤，不按 session 过滤
    """

    async def _logic() -> dict[str, Any]:
        reindexed = {
            "conversation_chunk": 0,
            "conversation_summary": 0,
            "memory": 0,
            "scenario": 0,
            "persona": 0,
        }
        async with AsyncSessionLocal() as session:
            if doc_type in {"all", "event_chunk", "conversation_chunk", "event_summary", "conversation_summary"}:
                event_stmt = select(MemoryEvent)
                if user_id:
                    event_stmt = event_stmt.where(MemoryEvent.user_id == user_id)
                if session_id:
                    event_stmt = event_stmt.where(MemoryEvent.session_id == session_id)
                event_rows = (await session.execute(event_stmt)).scalars().all()
                for row in event_rows:
                    if doc_type in {"all", "event_chunk", "conversation_chunk"}:
                        await _run_embed_event_chunks_task(row.id)
                        reindexed["conversation_chunk"] += 1
                    if doc_type in {"all", "event_summary", "conversation_summary"} and row.summary_text:
                        await _run_embed_event_summary_task(row.id)
                        reindexed["conversation_summary"] += 1
            if doc_type in {"all", "memory"}:
                memory_stmt = select(Memory)
                if user_id:
                    memory_stmt = memory_stmt.where(Memory.user_id == user_id)
                if session_id:
                    memory_stmt = memory_stmt.where(Memory.session_id == session_id)
                rows = (await session.execute(memory_stmt)).scalars().all()
                for row in rows:
                    await _run_embed_memory_task(row.id)
                    reindexed["memory"] += 1
            if doc_type in {"all", "scenario"}:
                scenario_stmt = select(Scenario)
                if user_id:
                    scenario_stmt = scenario_stmt.where(Scenario.user_id == user_id)
                if session_id:
                    scenario_stmt = scenario_stmt.where(Scenario.session_id == session_id)
                rows = (await session.execute(scenario_stmt)).scalars().all()
                for row in rows:
                    await _run_embed_scenario_task(row.id)
                    reindexed["scenario"] += 1
            if doc_type in {"all", "persona"}:
                persona_stmt = select(Persona).where(Persona.status == "active")
                if user_id:
                    persona_stmt = persona_stmt.where(Persona.user_id == user_id)
                rows = (await session.execute(persona_stmt)).scalars().all()
                for row in rows:
                    await _run_embed_persona_task(row.id)
                    reindexed["persona"] += 1
        return {
            "status": "done",
            "doc_type": doc_type,
            "user_id": user_id,
            "session_id": session_id,
            "reindexed": reindexed,
        }

    return await _run_with_task_status(
        task_id,
        {"doc_type": doc_type, "user_id": user_id, "session_id": session_id, "stage": "reindex_vectors"},
        _logic,
    )


def reindex_vectors_task(
    doc_type: str = "all",
    user_id: str | None = None,
    session_id: str | None = None,
    task_id: int | None = None,
) -> dict[str, Any]:
    """RQ 入口函数：按类型重建向量索引。"""
    return asyncio.run(
        _run_reindex_vectors_task(doc_type=doc_type, user_id=user_id, session_id=session_id, task_id=task_id)
    )
