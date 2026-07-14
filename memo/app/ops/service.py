"""MemoOpsService：运维、调试和下钻查询的统一入口。

这个 facade 故意放在 app.ops，而不是 app.memo：
- app.memo.MemoService 只保留长期记忆主链编排
- app.ops.MemoOpsService 负责 cleanup / rollback / drill-down / CLI 支撑

这样外部 agent 正常接入时只需要 MemoService；需要排障、回滚、诊断时才使用
MemoOpsService，避免主链入口越长越杂。
"""

from __future__ import annotations

from app.db.session import AsyncSessionLocal
from app.memo.pipeline import build_pipeline_blocking_summary
from app.memo.pipeline import build_pipeline_checkpoint_outcome_summary
from app.memo.pipeline import build_pipeline_recovery_plan
from app.memo.pipeline import build_pipeline_schedule_snapshot
from app.memo.pipeline import build_pipeline_stage_snapshot
from app.memo.pipeline import build_pipeline_task_stage_snapshot
from app.memo.service import MemoService
from app.memo.storage import get_pipeline_state
from app.memo.storage import list_recent_memo_tasks
from app.ops.persona_ops import accept_persona_review_from_snapshot
from app.ops.persona_ops import inspect_persona_status
from app.ops.persona_ops import list_persona_review_snapshots
from app.ops.persona_ops import reject_persona_review_snapshot
from app.ops.persona_ops import rollback_persona_from_snapshot
from app.ops.scenario_ops import rollback_scenario_from_snapshot
from app.ops.lifecycle import archive_session_vectors as archive_session_vectors_impl
from app.ops.lifecycle import cleanup_orphan_artifacts as cleanup_orphan_artifacts_impl
from app.ops.lifecycle import cleanup_user_data as cleanup_user_data_impl
from app.ops.lifecycle import preview_reindex_vectors as preview_reindex_vectors_impl
from app.ops.tools import conversation_search as conversation_search_impl
from app.ops.tools import drill_down_attachment as drill_down_attachment_impl
from app.ops.tools import drill_down_event as drill_down_event_impl
from app.ops.tools import drill_down_memory as drill_down_memory_impl
from app.ops.tools import drill_down_persona as drill_down_persona_impl
from app.ops.tools import drill_down_scenario as drill_down_scenario_impl
from app.ops.tools import drill_down_task_node as drill_down_task_node_impl
from app.ops.tools import memory_search as memory_search_impl
from app.ops.tools import scenario_timeline as scenario_timeline_impl
from app.ops.tools import trace_search as trace_search_impl


class MemoOpsService:
    """非主链操作 facade。

    执行步骤：
    1. 复用 MemoService 的 session_factory 和队列入口。
    2. 只读/维护类操作直接调用 app.ops 下的实现。
    3. 需要写审计事件的 rollback/review 仍通过 MemoKernel 写回 L0 event。
    4. 不定义 L1/L2/L3 生成语义，只负责运维和调试。
    """

    def __init__(self, memo_service: MemoService | None = None, session_factory=AsyncSessionLocal):
        self.memo_service = memo_service or MemoService(session_factory=session_factory)
        self._session_factory = self.memo_service._session_factory
        self.kernel = self.memo_service.kernel

    async def get_persona_status(self, *, user_id: str, limit: int = 5) -> dict[str, object]:
        """只读查看 L3 persona 当前版本、上一版本和漂移信号。"""
        async with self._session_factory() as session:
            return await inspect_persona_status(session, user_id=user_id, limit=limit)

    def list_persona_reviews(self, *, user_id: str, limit: int = 20) -> dict[str, object]:
        """只读列出 high-drift persona review 候选，不修改数据库。"""
        return list_persona_review_snapshots(user_id=user_id, limit=limit)

    async def rollback_persona(
        self,
        *,
        user_id: str,
        snapshot_path: str,
        dry_run: bool = True,
        session_id: str | None = None,
    ) -> dict[str, object]:
        """从 persona snapshot 回滚；默认 dry-run，避免误覆盖当前画像。"""
        async with self._session_factory() as session:
            result = await rollback_persona_from_snapshot(
                session,
                user_id=user_id,
                snapshot_path=snapshot_path,
                dry_run=dry_run,
            )
        if not dry_run and result.get("status") == "done":
            await self._capture_rollback_audit_event(
                user_id=user_id,
                session_id=session_id or f"system-{user_id}",
                operation="persona_rollback",
                result=result,
            )
        return result

    async def review_persona(
        self,
        *,
        user_id: str,
        snapshot_path: str,
        action: str,
        dry_run: bool = True,
        session_id: str | None = None,
    ) -> dict[str, object]:
        """人工接受或拒绝 high-drift persona review；默认 dry-run。"""
        normalized_action = action.strip().lower()
        async with self._session_factory() as session:
            if normalized_action == "accept":
                result = await accept_persona_review_from_snapshot(
                    session,
                    user_id=user_id,
                    snapshot_path=snapshot_path,
                    dry_run=dry_run,
                )
            elif normalized_action == "reject":
                result = reject_persona_review_snapshot(
                    user_id=user_id,
                    snapshot_path=snapshot_path,
                    dry_run=dry_run,
                )
            else:
                raise ValueError("persona review action 只能是 accept 或 reject。")
        if not dry_run:
            await self._capture_rollback_audit_event(
                user_id=user_id,
                session_id=session_id or f"system-{user_id}",
                operation=f"persona_review_{normalized_action}",
                result=result,
            )
        return result

    async def rollback_scenario(
        self,
        *,
        user_id: str,
        snapshot_path: str,
        dry_run: bool = True,
        session_id: str | None = None,
    ) -> dict[str, object]:
        """从 scenario snapshot 回滚 L2 场景块；默认 dry-run。"""
        async with self._session_factory() as session:
            result = await rollback_scenario_from_snapshot(
                session,
                user_id=user_id,
                snapshot_path=snapshot_path,
                dry_run=dry_run,
            )
        if not dry_run and result.get("status") == "done":
            audit_session_id = session_id or str(
                result.get("restored_session_id") or result.get("current_session_id") or f"system-{user_id}"
            )
            await self._capture_rollback_audit_event(
                user_id=user_id,
                session_id=audit_session_id,
                operation="scenario_rollback",
                result=result,
            )
        return result

    async def _capture_rollback_audit_event(
        self,
        *,
        user_id: str,
        session_id: str,
        operation: str,
        result: dict[str, object],
    ) -> None:
        """把 L2/L3 回滚动作写回 event 流，避免维护操作静默发生。"""
        # rollback/review 这类维护操作虽然不属于正常主链，
        # 但仍然会改变记忆层最终状态，因此需要补写系统事件方便审计和回放。
        await self.kernel.capture_event(
            session_id=session_id,
            user_id=user_id,
            event_type="system_message",
            source="memory",
            actor="memo_rollback",
            status="done",
            content_text=f"memo 执行 {operation}，已从 snapshot 恢复记忆层状态。",
            content_json={
                "operation": operation,
                "rollback_result": result,
            },
            dedupe_key=f"{operation}:{result.get('snapshot_path')}",
        )

    def _normalize_pipeline_stage(self, stage: str) -> dict[str, str]:
        """把用户输入的 L1/L2/L3 别名统一成真实 worker 阶段。"""

        normalized = stage.strip().lower().replace("-", "_")
        stage_map = {
            "l1": ("extract_l1", "extract_l1"),
            "extract": ("extract_l1", "extract_l1"),
            "extract_l1": ("extract_l1", "extract_l1"),
            "l2": ("build_l2", "build_l2"),
            "scenario": ("build_l2", "build_l2"),
            "build_l2": ("build_l2", "build_l2"),
            "l3": ("refresh_persona", "refresh_persona"),
            "persona": ("refresh_persona", "refresh_persona"),
            "refresh_persona": ("refresh_persona", "refresh_persona"),
        }
        if normalized not in stage_map:
            allowed = ", ".join(sorted(stage_map))
            raise ValueError(f"未知 pipeline stage: {stage}；可选值：{allowed}")
        stage_name, task_type = stage_map[normalized]
        return {"stage": stage_name, "task_type": task_type}

    async def retry_pipeline_stage(
        self,
        *,
        user_id: str,
        session_id: str,
        stage: str,
        dry_run: bool = True,
    ) -> dict[str, object]:
        """按 L1/L2/L3 阶段手动重试 pipeline；默认只预览。"""

        # 先把用户输入的 stage 归一化，避免 CLI/Demo/人工排障时因为别名不同而走错分支。
        normalized = self._normalize_pipeline_stage(stage)
        task_type = normalized["task_type"]
        result: dict[str, object] = {
            "operation": "pipeline_retry",
            "dry_run": dry_run,
            "requested_stage": stage,
            "stage": normalized["stage"],
            "task_type": task_type,
            "user_id": user_id,
            "session_id": session_id,
            "job_would_enqueue": True,
        }

        if dry_run:
            # dry-run 只返回将要入队的动作，不真正改数据库或队列，
            # 让运维操作可以先确认影响范围再执行。
            result["next_action"] = "确认 user/session/stage 无误后，追加 --execute 重新入队该阶段。"
            return result

        if task_type == "extract_l1":
            job_id = await self.memo_service.enqueue_extract_l1(session_id=session_id, user_id=user_id)
        elif task_type == "build_l2":
            job_id = await self.memo_service.enqueue_build_l2(user_id=user_id, session_id=session_id)
        elif task_type == "refresh_persona":
            job_id = await self.memo_service.enqueue_refresh_persona(user_id=user_id)
        else:  # pragma: no cover - normalize 已经保证不会走到这里
            raise ValueError(f"无法重试未知任务类型: {task_type}")

        # 真正执行时只做“重新入队”这一件事；是否成功推进 checkpoint
        # 仍要等 worker 跑完后再看 memo_tasks 和 pipeline_state。
        result.update(
            {
                "dry_run": False,
                "status": "queued",
                "rq_job_id": job_id,
                "next_action": "保持 worker 运行；完成后查看 pipeline checkpoint 和 memo_tasks 状态。",
            }
        )
        return result

    async def get_pipeline_status(self, *, user_id: str, session_id: str) -> dict[str, object]:
        """读取某个 session 的 pipeline checkpoint 状态机视图。"""

        async with self._session_factory() as session:
            # 这里同时读取 pipeline_state 和最近任务历史。
            # 前者回答“业务游标走到哪了”，后者回答“后台任务最近做了什么”。
            state = await get_pipeline_state(session, user_id=user_id, session_id=session_id)
            tasks = await list_recent_memo_tasks(session, user_id=user_id, session_id=session_id, limit=30)
            schedule = build_pipeline_schedule_snapshot(state)
            snapshot = build_pipeline_stage_snapshot(state, schedule)
            task_snapshot = build_pipeline_task_stage_snapshot(tasks)
            checkpoint_outcome_summary = build_pipeline_checkpoint_outcome_summary(tasks)
            blocking_summary = build_pipeline_blocking_summary(snapshot, task_snapshot)
            recovery_plan = build_pipeline_recovery_plan(snapshot, task_snapshot)
        # 返回值特意把“状态快照”“阻塞摘要”“恢复建议”拆开，
        # 方便 CLI、Demo 和诊断导出按需展示，而不是强耦合成单一字符串。
        return {
            "operation": "pipeline_status",
            "user_id": user_id,
            "session_id": session_id,
            "pipeline_status": snapshot,
            "task_stage_status": task_snapshot,
            "checkpoint_outcome_summary": checkpoint_outcome_summary,
            "blocking_summary": blocking_summary,
            "recovery_plan": recovery_plan,
        }

    async def preview_reindex_vectors(
        self,
        doc_type: str = "all",
        *,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, object]:
        """预览向量重建影响范围；只读统计，不入队，不改 Milvus。"""
        async with self._session_factory() as session:
            return await preview_reindex_vectors_impl(
                session,
                doc_type=doc_type,
                user_id=user_id,
                session_id=session_id,
            )

    async def cleanup_user_data(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        dry_run: bool = True,
    ) -> dict[str, object]:
        """清理某个用户或某个 session 的 memo 数据；默认只 dry-run 统计。"""
        async with self._session_factory() as session:
            return await cleanup_user_data_impl(
                session,
                user_id=user_id,
                session_id=session_id,
                dry_run=dry_run,
            )

    async def cleanup_orphan_artifacts(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        dry_run: bool = True,
    ) -> dict[str, object]:
        """清理孤儿向量、孤儿附件文件和孤儿投影；默认只 dry-run。"""
        async with self._session_factory() as session:
            return await cleanup_orphan_artifacts_impl(
                session,
                user_id=user_id,
                session_id=session_id,
                dry_run=dry_run,
            )

    async def archive_session_vectors(
        self,
        *,
        user_id: str,
        session_id: str,
        dry_run: bool = True,
    ) -> dict[str, object]:
        """归档当前会话的热向量索引；MySQL 真源和 sandbox 文件都保留。"""
        async with self._session_factory() as session:
            return await archive_session_vectors_impl(
                session,
                user_id=user_id,
                session_id=session_id,
                dry_run=dry_run,
            )

    async def memory_search(
        self,
        *,
        user_id: str,
        query: str,
        session_id: str | None = None,
        limit: int = 5,
    ) -> dict[str, object]:
        """给外部 agent 主动查询 L1 记忆的工具接口。"""

        async with self._session_factory() as session:
            return await memory_search_impl(
                session,
                user_id=user_id,
                query=query,
                session_id=session_id,
                limit=limit,
            )

    async def conversation_search(
        self,
        *,
        user_id: str,
        query: str,
        session_id: str | None = None,
        limit: int = 8,
    ) -> dict[str, object]:
        """给外部 agent 主动查询 L0 原始对话证据的工具接口。"""

        async with self._session_factory() as session:
            return await conversation_search_impl(
                session,
                user_id=user_id,
                query=query,
                session_id=session_id,
                limit=limit,
            )

    async def trace_search(
        self,
        *,
        user_id: str,
        session_id: str,
        limit: int = 3,
    ) -> dict[str, object]:
        """给外部 agent / Demo 查询最近 recall trace 的工具接口。"""

        return trace_search_impl(user_id=user_id, session_id=session_id, limit=limit)

    async def drill_down_memory(self, *, user_id: str, memory_id: int) -> dict[str, object]:
        """按 L1 memory id 回表，拿到原始 event / 附件证据链。"""

        async with self._session_factory() as session:
            return await drill_down_memory_impl(session, user_id=user_id, memory_id=memory_id)

    async def drill_down_scenario(self, *, user_id: str, scenario_id: int) -> dict[str, object]:
        """按 L2 scenario id 回表，拿到支撑它的 L1 memories。"""

        async with self._session_factory() as session:
            return await drill_down_scenario_impl(session, user_id=user_id, scenario_id=scenario_id)

    async def scenario_timeline(
        self,
        *,
        user_id: str,
        scenario_id: int | None = None,
        session_id: str | None = None,
        limit: int = 20,
    ) -> dict[str, object]:
        """读取 L2 场景 create/update/merge/rollback 操作时间线。"""

        async with self._session_factory() as session:
            return await scenario_timeline_impl(
                session,
                user_id=user_id,
                scenario_id=scenario_id,
                session_id=session_id,
                limit=limit,
            )

    async def drill_down_persona(self, *, user_id: str, persona_id: int | None = None) -> dict[str, object]:
        """按 L3 persona id 回表；不传 id 时读取当前 active persona。"""

        async with self._session_factory() as session:
            return await drill_down_persona_impl(session, user_id=user_id, persona_id=persona_id)

    async def drill_down_event(self, *, user_id: str, event_id: int | str) -> dict[str, object]:
        """按 L0 event id 回表，拿到原始事件和关联附件。"""

        async with self._session_factory() as session:
            return await drill_down_event_impl(session, user_id=user_id, event_id=event_id)

    async def drill_down_attachment(self, *, user_id: str, attachment_id: int | str) -> dict[str, object]:
        """按附件 id 回表，拿到附件真源元信息和来源事件。"""

        async with self._session_factory() as session:
            return await drill_down_attachment_impl(session, user_id=user_id, attachment_id=attachment_id)

    async def drill_down_task_node(
        self,
        *,
        user_id: str,
        session_id: str,
        node_id: str,
        preview_chars: int = 6000,
    ) -> dict[str, object]:
        """按短期上下文 node_id 下钻 refs 文件预览。"""

        return drill_down_task_node_impl(
            user_id=user_id,
            session_id=session_id,
            node_id=node_id,
            preview_chars=preview_chars,
        )
