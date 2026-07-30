"""宿主接入适配器：把外部 agent 生命周期翻译成 memo 的标准调用。

这个文件对应 TencentDB-Agent-Memory 里的 HostAdapter 思路，但保持 Python memo
项目的轻量形态：adapter 不拥有提取、召回、存储语义，只负责把宿主事件
转成 `MemoService / MemoKernel` 调用，让 demo、LangGraph、普通 Python agent
以后都能走同一套接入协议。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import monotonic
from types import SimpleNamespace
from typing import Any
from typing import Literal
from uuid import uuid4

from sqlalchemy import desc
from sqlalchemy import select

from app.core.config import get_settings
from app.db.models.pipeline_state import MemoPipelineState
from app.db.models.task import MemoTask
from app.db.session import AsyncSessionLocal
from app.memo.kernel import CaptureRecord
from app.memo.pipeline import build_pipeline_blocking_summary
from app.memo.pipeline import build_pipeline_schedule_snapshot
from app.memo.pipeline import build_pipeline_stage_snapshot
from app.memo.pipeline import build_pipeline_task_stage_snapshot
from app.memo.service import MemoService
from app.memo.types import RecallResult
from app.sandbox.manager import ensure_sandbox


HostHookMode = Literal["capture", "audit", "skip"]


@dataclass(slots=True)
class HostHookPolicy:
    """宿主钩子策略。

    TencentDB-Agent-Memory 的宿主接入不是简单“全量记录”，而是允许宿主按事件
    决定：正常 capture、只做审计 audit、或者完全跳过 skip。这里保持轻量：
    - capture：走原有 MemoService/MemoKernel 主链，可能触发消息投影、向量、提取调度。
    - audit：只写一条 `status=skipped` 的事件，用于审计，不推进提取调度。
    - skip：完全不入库，只返回一条内存里的 skipped 记录，方便宿主继续跑流程。
    """

    user_message: HostHookMode = "capture"
    assistant_message: HostHookMode = "capture"
    session_lifecycle: HostHookMode = "capture"
    tool_call: HostHookMode = "capture"
    tool_result: HostHookMode = "capture"
    error: HostHookMode = "capture"
    finish_turn_after_model: bool = True

    def __post_init__(self) -> None:
        """启动时校验策略值，避免拼错后静默变成错误 capture 行为。"""

        valid_modes = {"capture", "audit", "skip"}
        for field_name in (
            "user_message",
            "assistant_message",
            "session_lifecycle",
            "tool_call",
            "tool_result",
            "error",
        ):
            value = getattr(self, field_name)
            if value not in valid_modes:
                raise ValueError(f"Invalid host hook mode for {field_name}: {value}")

    def mode_for(self, hook_name: str) -> HostHookMode:
        """读取某个钩子的模式；不存在的钩子默认按 capture 处理。"""

        return getattr(self, hook_name, "capture")

    def snapshot(self) -> dict[str, Any]:
        """生成可展示的策略快照，供 startup/check/demo 调试使用。"""

        return {
            "user_message": self.user_message,
            "assistant_message": self.assistant_message,
            "session_lifecycle": self.session_lifecycle,
            "tool_call": self.tool_call,
            "tool_result": self.tool_result,
            "error": self.error,
            "finish_turn_after_model": self.finish_turn_after_model,
        }


@dataclass(slots=True)
class HostTurnContext:
    """一次宿主对话 turn 的上下文。

    外部 agent 在调用模型前拿到这个对象：
    - `model_input` 是已经注入记忆后的输入文本。
    - `turn_id / run_id` 用于后续 assistant、tool、error 事件追踪。
    - `recall_result` 保留完整 recall 结果，方便 demo 或宿主展示“根据什么回答”。
    """

    session_id: str
    user_id: str
    user_input: str
    turn_id: str
    run_id: str
    model_input: str
    recall_result: RecallResult
    user_record: CaptureRecord


@dataclass(slots=True)
class HostAdapterStatus:
    """宿主适配器生命周期状态。

    外部宿主可以在启动时调用 `startup/check`，拿到这个轻量状态对象：
    - ok=False 表示不建议继续挂载 memo。
    - warnings 用于提示 Redis/Milvus/配置等非致命问题。
    - config_summary 只暴露模型和环境摘要，不泄露密钥。
    """

    ok: bool
    started: bool
    app_name: str
    app_env: str
    sandbox_path: str
    config_summary: dict[str, Any]
    warnings: list[str]
    shutdown_flush_report: dict[str, Any] | None = None


@dataclass(slots=True)
class HostShutdownFlushReport:
    """宿主关闭前的只读检查报告。

    TencentDB-Agent-Memory 的宿主卸载会关心 pipeline 是否还在跑。这里不直接
    抢 worker 的恢复职责，只告诉宿主：是否还有 queued/running/pending 任务、
    pipeline 是否还有待提取 turn，以及下一步应该怎么处理。
    """

    can_shutdown_safely: bool
    session_id: str | None
    user_id: str | None
    task_status_counts: dict[str, int]
    active_tasks: list[dict[str, Any]]
    failed_tasks: list[dict[str, Any]]
    pipeline_state: dict[str, Any] | None
    warnings: list[str]
    next_actions: list[str]
    pipeline_stage_status: dict[str, Any] | None = None
    task_stage_status: dict[str, Any] | None = None
    blocking_summary: dict[str, Any] | None = None
    actions_executed: list[str] | None = None
    recovery_result: dict[str, Any] | None = None
    idle_scan_result: dict[str, Any] | None = None
    wait_result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """转成普通 dict，方便塞进 HostAdapterStatus 和 demo/宿主日志。"""

        return {
            "can_shutdown_safely": self.can_shutdown_safely,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "task_status_counts": self.task_status_counts,
            "active_tasks": self.active_tasks,
            "failed_tasks": self.failed_tasks,
            "pipeline_state": self.pipeline_state,
            "pipeline_stage_status": self.pipeline_stage_status,
            "task_stage_status": self.task_stage_status,
            "blocking_summary": self.blocking_summary,
            "warnings": self.warnings,
            "next_actions": self.next_actions,
            "actions_executed": self.actions_executed or [],
            "recovery_result": self.recovery_result,
            "idle_scan_result": self.idle_scan_result,
            "wait_result": self.wait_result,
        }


class MemoHostAdapter:
    """面向外部宿主的标准生命周期入口。

    设计边界：
    - adapter 只做事件编排，不直接读写数据库。
    - recall/capture/extract 仍由 MemoService 和 MemoKernel 负责。
    - demo agent、LangGraph agent、未来其他宿主都可以复用这一层。
    """

    def __init__(self, memo_service: MemoService | None = None, hook_policy: HostHookPolicy | None = None):
        self.memo_service = memo_service or MemoService()
        self.hook_policy = hook_policy or HostHookPolicy()
        self._started = False
        self._last_status: HostAdapterStatus | None = None

    @staticmethod
    def _new_run_id() -> str:
        """生成一次宿主运行 id，用于串起本轮 recall、tool、assistant、error。"""

        return f"run-{uuid4().hex}"

    @staticmethod
    def _skipped_record(*, event_type: str, hook_name: str, reason: str = "hook_policy_skip") -> CaptureRecord:
        """构造一条不入库的 skipped 记录。

        外部宿主可能希望某些事件完全不进入 memo，比如工具参数里包含大量临时噪声。
        为了不打断调用链，这里返回一个轻量对象，形态上仍像 CaptureRecord。
        """

        event = SimpleNamespace(
            id=None,
            event_id=f"skipped-{uuid4().hex}",
            event_type=event_type,
            status="skipped",
            content_json={"memo_hook_policy": {"hook": hook_name, "mode": "skip", "reason": reason}},
        )
        return CaptureRecord(event=event, conversation=None)

    def _policy_json(self, hook_name: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """给 audit 事件补上策略元信息，方便后续解释为什么它没有进入长期沉淀。"""

        return {
            **(payload or {}),
            "memo_hook_policy": {
                "hook": hook_name,
                "mode": self.hook_policy.mode_for(hook_name),
                "extractable": False,
            },
        }

    async def _audit_event(
        self,
        *,
        hook_name: str,
        session_id: str,
        user_id: str,
        event_type: str,
        source: str,
        actor: str,
        content_text: str | None = None,
        content_json: dict[str, Any] | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        dedupe_key: str | None = None,
        event_id: str | None = None,
        error_message: str | None = None,
    ) -> CaptureRecord:
        """写入只审计、不沉淀的事件。

        audit 与 capture 的关键区别：不走 MemoService 的消息包装层，避免触发
        assistant capture 后的自动提取调度；同时 status 固定为 skipped。
        """

        return await self.memo_service.kernel.capture_event(
            session_id=session_id,
            user_id=user_id,
            event_type=event_type,
            source=source,
            actor=actor,
            status="skipped",
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            dedupe_key=dedupe_key,
            event_id=event_id,
            content_text=content_text,
            content_json=self._policy_json(hook_name, content_json),
            error_message=error_message,
        )

    @staticmethod
    def _task_matches_scope(task: MemoTask, *, session_id: str | None, user_id: str | None) -> bool:
        """判断任务是否属于本次 shutdown 检查范围。

        `memo_tasks` 当前没有 user_id/session_id 独立列，只能从 payload 里判断。
        这里保持宽松匹配：只要命中 session_id 或 user_id，就认为和宿主本次关闭有关。
        """

        if not session_id and not user_id:
            return True
        payload = task.payload if isinstance(task.payload, dict) else {}
        return bool(
            (session_id and payload.get("session_id") == session_id)
            or (user_id and payload.get("user_id") == user_id)
        )

    @staticmethod
    def _task_to_flush_item(task: MemoTask) -> dict[str, Any]:
        """把 memo_tasks 行压成关闭报告里的小对象，避免泄露过多 payload。"""

        payload = task.payload if isinstance(task.payload, dict) else {}
        return {
            "id": task.id,
            "task_type": task.task_type,
            "status": task.status,
            "stage": payload.get("stage"),
            "rq_job_id": payload.get("rq_job_id"),
            "user_id": payload.get("user_id"),
            "session_id": payload.get("session_id"),
            "error_message": task.error_message,
            "updated_at": task.updated_at.isoformat() if task.updated_at else None,
        }

    @staticmethod
    def _pipeline_state_to_flush_item(state: MemoPipelineState | None) -> dict[str, Any] | None:
        """把 pipeline checkpoint 转成关闭报告里的稳定字段。"""

        if state is None:
            return None
        return {
            "id": state.id,
            "user_id": state.user_id,
            "session_id": state.session_id,
            "conversation_count": state.conversation_count,
            "pending_conversation_count": state.pending_conversation_count,
            "last_l1_memory_id": state.last_l1_memory_id,
            "last_l2_scenario_id": state.last_l2_scenario_id,
            "last_persona_id": state.last_persona_id,
            "last_l1_event_id": state.last_l1_event_id,
            "last_l1_turn_id": state.last_l1_turn_id,
            "last_l2_memory_id": state.last_l2_memory_id,
            "last_l3_scenario_id": state.last_l3_scenario_id,
            "last_failed_stage": state.last_failed_stage,
            "last_error_message": state.last_error_message,
            "updated_at": state.updated_at.isoformat() if state.updated_at else None,
        }

    async def inspect_shutdown_flush(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        task_limit: int = 200,
    ) -> HostShutdownFlushReport:
        """关闭前检查宿主相关的任务和 pipeline checkpoint。

        这个方法只读数据库，不改变任务状态。真正的恢复仍交给 worker 启动时的
        `recover_interrupted_tasks()`，这样 HostAdapter 不会和 worker 抢职责。
        """

        active_statuses = {"queued", "pending", "running"}
        status_counts: dict[str, int] = {}
        active_tasks: list[dict[str, Any]] = []
        failed_tasks: list[dict[str, Any]] = []
        pipeline_state: MemoPipelineState | None = None

        async with AsyncSessionLocal() as session:
            result = await session.execute(select(MemoTask).order_by(desc(MemoTask.id)).limit(task_limit))
            tasks = [task for task in result.scalars().all() if self._task_matches_scope(task, session_id=session_id, user_id=user_id)]
            for task in tasks:
                # 关闭前检查不需要完整 payload，只保留最关键的 flush 视图字段，
                # 让宿主能判断“是不是还有任务没收口”而不暴露太多内部细节。
                status_counts[task.status] = status_counts.get(task.status, 0) + 1
                item = self._task_to_flush_item(task)
                if task.status in active_statuses:
                    active_tasks.append(item)
                elif task.status == "failed":
                    failed_tasks.append(item)

            if session_id and user_id:
                # 只有 user/session 都明确时，才去读单条 pipeline_state；
                # 否则全局 shutdown 检查只看任务层，不冒然拼一个错误范围的 checkpoint。
                state_result = await session.execute(
                    select(MemoPipelineState)
                    .where(MemoPipelineState.session_id == session_id, MemoPipelineState.user_id == user_id)
                    .limit(1)
                )
                pipeline_state = state_result.scalar_one_or_none()

        pipeline_item = self._pipeline_state_to_flush_item(pipeline_state)
        schedule_snapshot = build_pipeline_schedule_snapshot(pipeline_item)
        pipeline_stage_status = build_pipeline_stage_snapshot(pipeline_item, schedule_snapshot)
        task_stage_status = build_pipeline_task_stage_snapshot(tasks)
        blocking_summary = build_pipeline_blocking_summary(pipeline_stage_status, task_stage_status)
        pending_conversations = int((pipeline_item or {}).get("pending_conversation_count") or 0)
        failed_stage = (pipeline_item or {}).get("last_failed_stage")

        warnings: list[str] = []
        next_actions: list[str] = []
        if active_tasks:
            warnings.append("仍有 queued/pending/running 后台任务，关闭宿主前建议确认 worker 是否仍在消费。")
            next_actions.append("保持 RQ worker 运行；如果进程刚重启，worker 会执行 recover_interrupted_tasks() 收口旧任务。")
        if pending_conversations > 0:
            warnings.append(f"还有 {pending_conversations} 条对话等待 L1 提取。")
            next_actions.append("等待 extract_l1 任务完成，或重启 worker 触发 idle scan 补发提取。")
        if failed_stage:
            warnings.append(f"pipeline 最近失败阶段：{failed_stage}。")
            next_actions.append("先查看 memo_tasks.error_message，再重试对应阶段，例如 extract_l1/build_l2/refresh_persona。")
        if failed_tasks:
            next_actions.append("存在 failed 任务；如果是历史失败且已处理，可以忽略，否则按 task_type 手动重试。")
        if blocking_summary.get("has_blocker"):
            blocking_stage = blocking_summary.get("blocking_stage")
            blocking_reason = blocking_summary.get("reason")
            warnings.append(f"shutdown flush 最大阻塞点：{blocking_stage}；{blocking_reason}")
            recommended = blocking_summary.get("recommended_action")
            if recommended:
                next_actions.append(str(recommended))
        if not next_actions:
            next_actions.append("当前范围没有明显未完成任务，可以安全关闭宿主。")

        # “可以安全关闭”是个保守判断：没有 active task、没有待提取 turn、也没有最近失败阶段时才返回 True。
        can_shutdown_safely = not active_tasks and pending_conversations == 0 and not failed_stage
        return HostShutdownFlushReport(
            can_shutdown_safely=can_shutdown_safely,
            session_id=session_id,
            user_id=user_id,
            task_status_counts=dict(sorted(status_counts.items())),
            active_tasks=active_tasks[:20],
            failed_tasks=failed_tasks[:20],
            pipeline_state=pipeline_item,
            pipeline_stage_status=pipeline_stage_status,
            task_stage_status=task_stage_status,
            blocking_summary=blocking_summary,
            warnings=warnings,
            next_actions=next_actions,
        )

    async def _wait_for_shutdown_flush(
        self,
        *,
        initial_report: HostShutdownFlushReport,
        session_id: str | None,
        user_id: str | None,
        timeout_seconds: float,
        poll_interval_seconds: float,
    ) -> tuple[HostShutdownFlushReport, dict[str, Any]]:
        """等待宿主范围内的后台任务收口。

        这一步对应 TencentDB-Agent-Memory 的插件卸载语义：宿主可以选择“只检查”
        或“主动 flush 后等一会儿”。等待只轮询当前 user/session 的任务状态，不直接
        抢 worker 消费任务，避免 HostAdapter 变成第二个 worker。
        """

        started_at = monotonic()
        timeout = max(0.0, timeout_seconds)
        poll_interval = max(0.05, poll_interval_seconds)
        report = initial_report
        poll_count = 0

        while not report.can_shutdown_safely and monotonic() - started_at < timeout:
            poll_count += 1
            await asyncio.sleep(poll_interval)
            report = await self.inspect_shutdown_flush(session_id=session_id, user_id=user_id)

        elapsed_seconds = round(monotonic() - started_at, 3)
        wait_result = {
            "waited": True,
            "completed": report.can_shutdown_safely,
            "timeout_seconds": timeout,
            "poll_interval_seconds": poll_interval,
            "poll_count": poll_count,
            "elapsed_seconds": elapsed_seconds,
        }
        if not report.can_shutdown_safely:
            report.warnings.append("shutdown flush 等待超时，仍有未完成任务或待处理 pipeline。")
            report.next_actions.append("保持 worker 运行，稍后再次执行 shutdown(active_flush=True, wait_for_flush=True)。")
        return report, wait_result

    async def run_shutdown_flush(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        recover_tasks: bool = True,
        scan_idle: bool = True,
        wait_for_flush: bool = False,
        flush_timeout_seconds: float = 5.0,
        flush_poll_interval_seconds: float = 0.5,
    ) -> HostShutdownFlushReport:
        """主动执行关闭前 flush。

        默认 shutdown 只读检查；宿主显式要求 active flush 时才会调用这里：
        - recover_tasks：复用 worker 的恢复逻辑，把遗留 running/queued/pending 收口。
        - scan_idle：扫描空闲 pipeline，把未沉淀的 pending turn 补发 extract_l1。
        - wait_for_flush：触发恢复/扫描后，按超时策略等待任务和 pending turn 清空。

        不传 user/session 时仍可做全局恢复；传入后会限定到当前宿主范围，
        避免关闭某个 session 时意外改动其他用户任务。
        """

        actions_executed: list[str] = []
        warnings: list[str] = []
        recovery_result: dict[str, Any] | None = None
        idle_scan_result: dict[str, Any] | None = None

        if recover_tasks:
            try:
                from app.workers.tasks import recover_interrupted_tasks

                # 主动 flush 时优先复用 worker 自己的恢复逻辑，
                # 避免 HostAdapter 和 worker 对“旧任务该怎么收口”出现两套语义。
                recovery_result = await recover_interrupted_tasks(
                    reason="host_adapter_shutdown_flush",
                    user_id=user_id,
                    session_id=session_id,
                )
                actions_executed.append("recover_interrupted_tasks")
            except Exception as exc:  # pragma: no cover - 真实 Redis/DB 异常只在集成环境出现
                warnings.append(f"主动恢复任务失败：{exc}")

        if scan_idle:
            try:
                from app.workers.tasks import scan_idle_pipeline_states

                # idle scan 的目标不是直接替宿主做提取，而是把“已经该提取但还没发出的 L1”
                # 补成正式任务，后续仍由 worker 按正常流水线消费。
                idle_scan_result = await scan_idle_pipeline_states(
                    reason="host_adapter_shutdown_flush",
                    user_id=user_id,
                    session_id=session_id,
                )
                actions_executed.append("scan_idle_pipeline_states")
            except Exception as exc:  # pragma: no cover - 真实 Redis/DB 异常只在集成环境出现
                warnings.append(f"空闲流水线扫描失败：{exc}")

        report = await self.inspect_shutdown_flush(session_id=session_id, user_id=user_id)
        report.actions_executed = actions_executed
        report.recovery_result = recovery_result
        report.idle_scan_result = idle_scan_result
        if wait_for_flush:
            # 某些宿主卸载前愿意等一小段时间看任务是否自己收口；
            # 这里只轮询状态，不直接执行任务，避免 adapter 跨界变成 worker。
            report, wait_result = await self._wait_for_shutdown_flush(
                initial_report=report,
                session_id=session_id,
                user_id=user_id,
                timeout_seconds=flush_timeout_seconds,
                poll_interval_seconds=flush_poll_interval_seconds,
            )
            report.actions_executed = actions_executed
            report.recovery_result = recovery_result
            report.idle_scan_result = idle_scan_result
            report.wait_result = wait_result
        if warnings:
            report.warnings.extend(warnings)
            # recover/scan 某一步异常时，不伪装成“安全关闭”，而是明确提示外部依赖可能有问题。
            report.next_actions.append("主动 flush 有异常；请检查 worker/Redis/数据库连接后重试。")
        return report

    def _build_config_summary(self) -> dict[str, Any]:
        """生成不含密钥的配置摘要，供宿主启动检查和配置重载展示。"""

        settings = get_settings()
        return {
            "app_name": settings.APP_NAME,
            "app_env": settings.APP_ENV,
            "debug": settings.DEBUG,
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "llm_base_url": settings.llm_base_url,
            "embedding_provider": settings.EMBEDDING_PROVIDER,
            "embedding_model": settings.EMBEDDING_MODEL,
            "embedding_base_url": settings.EMBEDDING_BASE_URL,
            "redis_url_configured": bool(settings.REDIS_URL),
            "rq_queue_name": settings.RQ_QUEUE_NAME,
            "milvus": {"host": settings.MILVUS_HOST, "port": settings.MILVUS_PORT},
            "host_hook_policy": self.hook_policy.snapshot(),
        }

    def contract_snapshot(self) -> dict[str, Any]:
        """返回外部宿主可直接读取的 memo 接入契约。

        TencentDB-Agent-Memory 的优势之一是宿主不用猜“什么时候该 capture、
        什么时候该 flush、哪些事件会进入记忆”。这里把 memo 的 Python
        adapter 约定整理成机器可读快照：外部 LangGraph、普通 Python agent、
        甚至 sidecar/gateway 都可以把它展示给用户或写进启动日志。

        这不是运行时真源，也不会触发数据库写入；它只是把当前 adapter 的
        生命周期、事件边界和幂等键规则固定下来，避免 demo 代码成为事实标准。
        """

        hooks = [
            {
                "hook": "startup",
                "when": "宿主加载 memo 时调用一次。",
                "required": False,
                "side_effect": "确保 sandbox 可用并返回不含密钥的配置摘要。",
            },
            {
                "hook": "check",
                "when": "宿主健康检查或页面刷新时调用。",
                "required": False,
                "side_effect": "只读检查 adapter 是否已 startup。",
            },
            {
                "hook": "before_model_call",
                "when": "用户输入进入模型前调用。",
                "required": True,
                "side_effect": "start_turn -> capture/audit user_message -> recall -> 返回 model_input。",
            },
            {
                "hook": "after_model_call",
                "when": "模型最终输出后调用。",
                "required": True,
                "side_effect": "capture/audit assistant_message，并按策略 finish_turn。",
            },
            {
                "hook": "on_tool_call",
                "when": "宿主即将调用工具时调用。",
                "required": False,
                "side_effect": "记录 tool_call 事件；tool runtime 仍归宿主。",
            },
            {
                "hook": "on_tool_result",
                "when": "工具返回结果后调用。",
                "required": False,
                "side_effect": "记录 tool_result 事件；大 payload 可能进入 task_context offload。",
            },
            {
                "hook": "on_error",
                "when": "recall/model/tool/capture 任一阶段失败时调用。",
                "required": False,
                "side_effect": "记录 agent_error，默认不进入长期 L1 提取。",
            },
            {
                "hook": "reload_config",
                "when": "宿主检测到配置变化后调用。",
                "required": False,
                "side_effect": "重建 MemoService 并重新 startup。",
            },
            {
                "hook": "shutdown",
                "when": "宿主卸载或进程退出前调用。",
                "required": False,
                "side_effect": "检查/可选主动 flush 后台任务和 pipeline checkpoint。",
            },
        ]
        event_contracts = {
            "user_message": {
                "source": "user",
                "actor": "user",
                "default_dedupe_key": "user_input:{turn_id}",
                "extractable_by_default": True,
                "required_fields": ["session_id", "user_id", "content"],
                "optional_fields": ["turn_id", "run_id", "request_id", "event_id", "dedupe_key", "attachment_refs"],
            },
            "assistant_message": {
                "source": "assistant",
                "actor": "main_agent",
                "default_dedupe_key": "assistant_final:{turn_id}",
                "extractable_by_default": True,
                "required_fields": ["session_id", "user_id", "content"],
                "optional_fields": ["turn_id", "run_id", "request_id", "event_id", "dedupe_key", "status"],
            },
            "tool_call": {
                "source": "tool",
                "actor": "{tool_name}",
                "default_dedupe_key": "tool_call:{tool_run_id}",
                "extractable_by_default": False,
                "required_fields": ["session_id", "user_id", "tool_name", "payload"],
                "optional_fields": ["turn_id", "run_id", "request_id", "event_id", "dedupe_key", "tool_run_id"],
            },
            "tool_result": {
                "source": "tool",
                "actor": "{tool_name}",
                "default_dedupe_key": "tool_result:{tool_run_id}",
                "extractable_by_default": True,
                "required_fields": ["session_id", "user_id", "tool_name", "payload"],
                "optional_fields": ["turn_id", "run_id", "request_id", "event_id", "dedupe_key", "tool_run_id", "status"],
            },
            "agent_error": {
                "source": "assistant",
                "actor": "memo_host_adapter",
                "default_dedupe_key": "agent_error:{turn_id_or_no_turn}:{stage}",
                "extractable_by_default": False,
                "required_fields": ["session_id", "user_id", "error_message", "stage"],
                "optional_fields": ["turn_id", "run_id", "request_id", "event_id", "dedupe_key", "content_json"],
            },
            "system_message": {
                "source": "system",
                "actor": "memo_host_adapter",
                "default_dedupe_key": "session_start|session_end:{session_id}:{run_id}",
                "extractable_by_default": False,
                "required_fields": ["session_id", "user_id", "stage"],
                "optional_fields": ["run_id", "metadata"],
            },
        }
        return {
            "contract_version": "memo-host-adapter/v1",
            "adapter": "MemoHostAdapter",
            "role": "外部 agent / 宿主生命周期适配层；memo 仍只管理上下文内容，不接管 tool runtime。",
            "hook_policy": self.hook_policy.snapshot(),
            "hooks": hooks,
            "event_contracts": event_contracts,
            "turn_contract": {
                "turn_id": "一轮 user -> recall -> assistant 的逻辑分组；tool/error 可挂在同一 turn 下。",
                "run_id": "一次宿主运行链路 id，用于串起 recall、tool、assistant、error。",
                "request_id": "上游请求幂等/审计 id，可由外部宿主提供；同一次请求重试必须复用。",
                "event_id": "单条 L0 事件 id；外部需要事件级重放时传入，否则 memo 自动生成。",
                "dedupe_key": "同一 turn 内同类型事件的轻量防重键；外部传入优先，否则 adapter 按事件类型生成默认值。",
            },
            "shutdown_contract": {
                "default": "只读 inspect_shutdown_flush，不主动抢 worker 任务。",
                "active_flush": "显式 active_flush=True 时调用 recovery 和 idle scan。",
                "safe_when": "无 active tasks、pending_conversation_count=0、无 last_failed_stage。",
            },
            "mode_semantics": {
                "capture": "写入标准事件，并允许对应主链副作用。",
                "audit": "写 status=skipped 事件，只审计，不推进长期沉淀。",
                "skip": "完全不入库，只返回内存 skipped record。",
            },
        }

    async def startup(self) -> HostAdapterStatus:
        """宿主加载 memo 插件时调用的启动钩子。

        这里不做重型网络探测，只确保 sandbox 可用、配置能读、MemoService 已初始化。
        真正的 Redis/Milvus/DB 失败会在业务调用和 worker 中暴露，避免启动阶段太脆。
        """

        sandbox_path = ensure_sandbox()
        settings = get_settings()
        warnings: list[str] = []
        if not settings.OPENAI_API_KEY:
            warnings.append("主文本模型 API key 未配置，agent_chat/extract 可能不可用。")
        if not settings.REDIS_URL:
            warnings.append("Redis URL 未配置，后台队列可能不可用。")
        self._started = True
        self._last_status = HostAdapterStatus(
            ok=True,
            started=True,
            app_name=settings.APP_NAME,
            app_env=settings.APP_ENV,
            sandbox_path=str(sandbox_path),
            config_summary=self._build_config_summary(),
            warnings=warnings,
        )
        return self._last_status

    async def check(self) -> HostAdapterStatus:
        """宿主健康检查钩子。

        如果宿主还没显式 startup，这里会返回 started=False，但仍给出配置摘要。
        这样外部 agent 可以把 check 作为只读探针使用。
        """

        sandbox_path = ensure_sandbox()
        settings = get_settings()
        warnings = [] if self._started else ["MemoHostAdapter 还没有执行 startup。"]
        self._last_status = HostAdapterStatus(
            ok=self._started,
            started=self._started,
            app_name=settings.APP_NAME,
            app_env=settings.APP_ENV,
            sandbox_path=str(sandbox_path),
            config_summary=self._build_config_summary(),
            warnings=warnings,
        )
        return self._last_status

    async def reload_config(self) -> HostAdapterStatus:
        """宿主配置重载钩子。

        Settings 本身由 pydantic-settings 读取环境变量；这里重建 MemoService，
        让后续调用拿到新的配置入口。已经运行中的 turn 不会被强行中断。
        """

        self.memo_service = MemoService()
        self._started = True
        return await self.startup()

    async def shutdown(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        active_flush: bool = False,
        recover_tasks: bool = True,
        scan_idle: bool = True,
        wait_for_flush: bool = False,
        flush_timeout_seconds: float = 5.0,
        flush_poll_interval_seconds: float = 0.5,
    ) -> HostAdapterStatus:
        """宿主卸载 memo 插件时调用的关闭钩子。

        若传入 session_id/user_id，会额外写一条 session_end 审计事件；
        不传则只更新 adapter 状态，适合进程级 shutdown。关闭前会做一次
        shutdown flush 检查，把未完成任务和恢复建议带回给宿主。
        active_flush=True 时会主动触发 worker recovery / idle scan；
        wait_for_flush=True 时会在超时范围内等待当前 user/session 任务清空。
        """

        if active_flush:
            flush_report = await self.run_shutdown_flush(
                session_id=session_id,
                user_id=user_id,
                recover_tasks=recover_tasks,
                scan_idle=scan_idle,
                wait_for_flush=wait_for_flush,
                flush_timeout_seconds=flush_timeout_seconds,
                flush_poll_interval_seconds=flush_poll_interval_seconds,
            )
        else:
            flush_report = await self.inspect_shutdown_flush(session_id=session_id, user_id=user_id)
        if session_id and user_id:
            if not flush_report.can_shutdown_safely:
                # shutdown flush 不安全时写入一条 agent_error 审计事件。
                # 这条事件不会进入 L1 提取，但能让诊断导出和事件流解释：
                # 宿主关闭时有哪些任务/流水线状态尚未收口。
                await self.on_error(
                    session_id=session_id,
                    user_id=user_id,
                    stage="shutdown_flush",
                    error_message="MemoHostAdapter shutdown flush 未完成。",
                    content_json={
                        "flush_report": flush_report.to_dict(),
                        "active_flush": active_flush,
                        "wait_for_flush": wait_for_flush,
                    },
                )
            await self.on_session_end(session_id=session_id, user_id=user_id, metadata=metadata or {"stage": "shutdown"})
        self._started = False
        status = await self.check()
        status.warnings.append("MemoHostAdapter 已 shutdown。")
        status.shutdown_flush_report = flush_report.to_dict()
        status.config_summary["shutdown_flush_report"] = flush_report.to_dict()
        if not flush_report.can_shutdown_safely:
            status.warnings.extend(flush_report.warnings)
        self._last_status = status
        return status

    async def on_session_start(
        self,
        *,
        session_id: str,
        user_id: str,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CaptureRecord:
        """宿主会话启动钩子。

        这条事件用于审计和调试，不参与 L1 长期记忆提取。
        """

        mode = self.hook_policy.mode_for("session_lifecycle")
        if mode == "skip":
            return self._skipped_record(event_type="system_message", hook_name="session_lifecycle")
        resolved_run_id = run_id or self._new_run_id()
        if mode == "audit":
            return await self._audit_event(
                hook_name="session_lifecycle",
                session_id=session_id,
                user_id=user_id,
                event_type="system_message",
                source="system",
                actor="memo_host_adapter",
                run_id=resolved_run_id,
                dedupe_key=f"session_start:{session_id}:{resolved_run_id}",
                content_text="session_start",
                content_json={"stage": "session_start", "metadata": metadata or {}},
            )
        return await self.memo_service.kernel.capture_event(
            session_id=session_id,
            user_id=user_id,
            event_type="system_message",
            source="system",
            actor="memo_host_adapter",
            status="done",
            run_id=resolved_run_id,
            dedupe_key=f"session_start:{session_id}:{resolved_run_id}",
            content_text="session_start",
            content_json={"stage": "session_start", "metadata": metadata or {}},
        )

    async def before_model_call(
        self,
        *,
        session_id: str,
        user_id: str,
        user_input: str,
        attachment_refs: list[dict[str, Any]] | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        event_id: str | None = None,
        dedupe_key: str | None = None,
        recall_limit: int = 5,
    ) -> HostTurnContext:
        """模型调用前钩子：先 capture 用户输入，再 recall 并生成模型输入。

        这是最核心的宿主接入点。外部 agent 不需要知道 memo 内部如何召回，
        只需要把 `model_input` 交给自己的模型节点即可。
        """

        resolved_turn_id = await self.memo_service.kernel.start_turn(
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
        )
        resolved_run_id = run_id or self._new_run_id()
        user_mode = self.hook_policy.mode_for("user_message")
        if user_mode == "capture":
            user_record = await self.memo_service.capture_user_message(
                session_id=session_id,
                user_id=user_id,
                content=user_input,
                attachment_refs=attachment_refs,
                turn_id=resolved_turn_id,
                run_id=resolved_run_id,
                request_id=request_id,
                dedupe_key=dedupe_key or f"user_input:{resolved_turn_id}",
                event_id=event_id,
            )
        elif user_mode == "audit":
            user_record = await self._audit_event(
                hook_name="user_message",
                session_id=session_id,
                user_id=user_id,
                event_type="user_message",
                source="user",
                actor="user",
                turn_id=resolved_turn_id,
                run_id=resolved_run_id,
                request_id=request_id,
                dedupe_key=dedupe_key or f"user_input:{resolved_turn_id}",
                content_text=user_input,
                content_json={"attachment_refs": attachment_refs or []},
            )
        else:
            user_record = self._skipped_record(event_type="user_message", hook_name="user_message")
        captured_event = getattr(user_record, "event", None)
        effective_turn_id = getattr(captured_event, "turn_id", None) or resolved_turn_id
        effective_run_id = getattr(captured_event, "run_id", None) or resolved_run_id
        recall_result = await self.memo_service.recall(
            session_id=session_id,
            user_id=user_id,
            query=user_input,
            limit=recall_limit,
            turn_id=effective_turn_id,
            run_id=effective_run_id,
        )
        return HostTurnContext(
            session_id=session_id,
            user_id=user_id,
            user_input=user_input,
            turn_id=effective_turn_id,
            run_id=effective_run_id,
            model_input=recall_result.model_input,
            recall_result=recall_result,
            user_record=user_record,
        )

    async def after_model_call(
        self,
        *,
        context: HostTurnContext,
        assistant_output: str,
        status: str = "done",
        request_id: str | None = None,
        event_id: str | None = None,
        dedupe_key: str | None = None,
    ) -> CaptureRecord:
        """模型调用后钩子：捕获 assistant 最终输出并推进后续沉淀调度。"""

        assistant_mode = self.hook_policy.mode_for("assistant_message")
        if assistant_mode == "capture":
            record = await self.memo_service.capture_assistant_message(
                session_id=context.session_id,
                user_id=context.user_id,
                content=assistant_output,
                turn_id=context.turn_id,
                run_id=context.run_id,
                request_id=request_id,
                dedupe_key=dedupe_key or f"assistant_final:{context.turn_id}",
                event_id=event_id,
                status=status,
            )
        elif assistant_mode == "audit":
            record = await self._audit_event(
                hook_name="assistant_message",
                session_id=context.session_id,
                user_id=context.user_id,
                event_type="assistant_message",
                source="assistant",
                actor="main_agent",
                turn_id=context.turn_id,
                run_id=context.run_id,
                request_id=request_id,
                dedupe_key=dedupe_key or f"assistant_final:{context.turn_id}",
                content_text=assistant_output,
                content_json={"original_status": status},
            )
        else:
            record = self._skipped_record(event_type="assistant_message", hook_name="assistant_message")
        if self.hook_policy.finish_turn_after_model:
            await self.memo_service.kernel.finish_turn(
                session_id=context.session_id,
                user_id=context.user_id,
                turn_id=context.turn_id,
            )
        return record

    async def on_tool_call(
        self,
        *,
        context: HostTurnContext,
        tool_name: str,
        payload: dict[str, Any],
        tool_run_id: str | None = None,
        request_id: str | None = None,
        event_id: str | None = None,
        dedupe_key: str | None = None,
    ) -> CaptureRecord:
        """工具调用前钩子：记录工具名和参数摘要。

        tool runtime 属于宿主，不属于 memo；memo 这里只保存上下文事件。
        """

        resolved_tool_run_id = tool_run_id or f"tool-{uuid4().hex}"
        mode = self.hook_policy.mode_for("tool_call")
        if mode == "skip":
            return self._skipped_record(event_type="tool_call", hook_name="tool_call")
        if mode == "audit":
            return await self._audit_event(
                hook_name="tool_call",
                session_id=context.session_id,
                user_id=context.user_id,
                event_type="tool_call",
                source="tool",
                actor=tool_name,
                turn_id=context.turn_id,
                run_id=context.run_id,
                request_id=request_id,
                dedupe_key=dedupe_key or f"tool_call:{resolved_tool_run_id}",
                event_id=event_id,
                content_text=f"tool_call:{tool_name}",
                content_json={"tool_name": tool_name, "payload": payload},
            )
        return await self.memo_service.kernel.capture_tool_call(
            session_id=context.session_id,
            user_id=context.user_id,
            tool_name=tool_name,
            payload=payload,
            turn_id=context.turn_id,
            run_id=context.run_id,
            request_id=request_id,
            dedupe_key=dedupe_key or f"tool_call:{resolved_tool_run_id}",
            event_id=event_id,
        )

    async def on_tool_result(
        self,
        *,
        context: HostTurnContext,
        tool_name: str,
        payload: dict[str, Any],
        tool_run_id: str | None = None,
        request_id: str | None = None,
        event_id: str | None = None,
        dedupe_key: str | None = None,
        status: str = "done",
    ) -> CaptureRecord:
        """工具返回后钩子：记录工具结果，必要时由 kernel 做短期 offload。"""

        resolved_tool_run_id = tool_run_id or f"tool-{uuid4().hex}"
        mode = self.hook_policy.mode_for("tool_result")
        if mode == "skip":
            return self._skipped_record(event_type="tool_result", hook_name="tool_result")
        if mode == "audit":
            return await self._audit_event(
                hook_name="tool_result",
                session_id=context.session_id,
                user_id=context.user_id,
                event_type="tool_result",
                source="tool",
                actor=tool_name,
                turn_id=context.turn_id,
                run_id=context.run_id,
                request_id=request_id,
                dedupe_key=dedupe_key or f"tool_result:{resolved_tool_run_id}",
                event_id=event_id,
                content_text=f"tool_result:{tool_name}",
                content_json={"tool_name": tool_name, "payload": payload, "original_status": status},
            )
        return await self.memo_service.kernel.capture_tool_result(
            session_id=context.session_id,
            user_id=context.user_id,
            tool_name=tool_name,
            payload=payload,
            turn_id=context.turn_id,
            run_id=context.run_id,
            request_id=request_id,
            dedupe_key=dedupe_key or f"tool_result:{resolved_tool_run_id}",
            event_id=event_id,
            status=status,
        )

    async def on_error(
        self,
        *,
        session_id: str,
        user_id: str,
        error_message: str,
        turn_id: str | None = None,
        run_id: str | None = None,
        stage: str = "agent",
        request_id: str | None = None,
        event_id: str | None = None,
        dedupe_key: str | None = None,
        content_json: dict[str, Any] | None = None,
    ) -> CaptureRecord:
        """宿主异常钩子：把 recall/model/tool/capture 等阶段错误写入事件流。"""

        mode = self.hook_policy.mode_for("error")
        if mode == "skip":
            return self._skipped_record(event_type="agent_error", hook_name="error")
        resolved_content_json = {"stage": stage, **(content_json or {})}
        if mode == "audit":
            return await self._audit_event(
                hook_name="error",
                session_id=session_id,
                user_id=user_id,
                event_type="agent_error",
                source="assistant",
                actor="memo_host_adapter",
                turn_id=turn_id,
                run_id=run_id,
                request_id=request_id,
                dedupe_key=dedupe_key or f"agent_error:{turn_id or 'no_turn'}:{stage}",
                event_id=event_id,
                content_text=error_message,
                content_json=resolved_content_json,
                error_message=error_message,
            )
        return await self.memo_service.kernel.capture_error(
            session_id=session_id,
            user_id=user_id,
            error_message=error_message,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            actor="memo_host_adapter",
            dedupe_key=dedupe_key or f"agent_error:{turn_id or 'no_turn'}:{stage}",
            event_id=event_id,
            content_json=resolved_content_json,
        )

    async def on_session_end(
        self,
        *,
        session_id: str,
        user_id: str,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CaptureRecord:
        """宿主会话结束钩子，用于留下生命周期审计事件。"""

        mode = self.hook_policy.mode_for("session_lifecycle")
        if mode == "skip":
            return self._skipped_record(event_type="system_message", hook_name="session_lifecycle")
        resolved_run_id = run_id or self._new_run_id()
        if mode == "audit":
            return await self._audit_event(
                hook_name="session_lifecycle",
                session_id=session_id,
                user_id=user_id,
                event_type="system_message",
                source="system",
                actor="memo_host_adapter",
                run_id=resolved_run_id,
                dedupe_key=f"session_end:{session_id}:{resolved_run_id}",
                content_text="session_end",
                content_json={"stage": "session_end", "metadata": metadata or {}},
            )
        return await self.memo_service.kernel.capture_event(
            session_id=session_id,
            user_id=user_id,
            event_type="system_message",
            source="system",
            actor="memo_host_adapter",
            status="done",
            run_id=resolved_run_id,
            dedupe_key=f"session_end:{session_id}:{resolved_run_id}",
            content_text="session_end",
            content_json={"stage": "session_end", "metadata": metadata or {}},
        )
