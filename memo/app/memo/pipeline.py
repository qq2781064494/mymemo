"""Pipeline 层：控制 L1/L2/L3 后台渐进沉淀和 checkpoint。

本文件负责：
- capture 后更新 pipeline state
- 判断是否触发 extract_l1 / build_l2 / refresh_persona
- 区分 RQ job 成功、memo task 成功、业务 checkpoint 是否推进
- 汇总卡点、空跑、失败和恢复建议

不负责：
- 具体 L1/L2/L3 生成逻辑
- LLM 调用
- demo 页面渲染
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.memo.storage import count_memories_since
from app.memo.storage import count_scenarios_since
from app.memo.storage import get_or_create_pipeline_state
from app.memo.storage import update_pipeline_state


# 这些阈值是 memo 后台沉淀节奏的核心开关，统一从 Settings 读取。
# 这样你想调整“几轮触发 L1 / 几条 L1 聚 L2 / 多久刷新 persona”时，只改 .env。
_SETTINGS = get_settings()
EXTRACT_CONVERSATION_THRESHOLD = max(1, int(getattr(_SETTINGS, "PIPELINE_EXTRACT_CONVERSATION_THRESHOLD", 1)))
PIPELINE_WARMUP_TURN_LIMIT = max(0, int(getattr(_SETTINGS, "PIPELINE_WARMUP_TURN_LIMIT", 4)))
WARMUP_L2_MEMORY_THRESHOLD = max(1, int(getattr(_SETTINGS, "PIPELINE_WARMUP_L2_MEMORY_THRESHOLD", 1)))
L2_MEMORY_THRESHOLD = max(1, int(getattr(_SETTINGS, "PIPELINE_L2_MEMORY_THRESHOLD", 3)))
L2_INTERVAL = timedelta(seconds=max(0, int(getattr(_SETTINGS, "PIPELINE_L2_INTERVAL_SECONDS", 600))))
PERSONA_SCENARIO_THRESHOLD = max(1, int(getattr(_SETTINGS, "PIPELINE_PERSONA_SCENARIO_THRESHOLD", 1)))
PERSONA_INTERVAL = timedelta(seconds=max(0, int(getattr(_SETTINGS, "PIPELINE_PERSONA_INTERVAL_SECONDS", 21600))))

TASK_STAGE_MAP = {
    "summarize_event": "summary",
    "embed_event_chunks": "embedding",
    "embed_event_summary": "embedding",
    "embed_memory": "embedding",
    "embed_scenario": "embedding",
    "embed_persona": "embedding",
    "reindex_vectors": "reindex",
    "extract_l1": "l1",
    "build_l2": "l2",
    "refresh_persona": "l3",
}
ACTIVE_TASK_STATUSES = {"queued", "pending", "running"}
FAILED_TASK_STATUSES = {"failed"}
PIPELINE_TASK_STAGE_ORDER = ["summary", "embedding", "reindex", "l1", "l2", "l3", "other"]
PIPELINE_RECOVERY_COMMANDS = {
    "summary": "memo recover --dry-run",
    "embedding": "memo reindex --dry-run",
    "reindex": "memo reindex --dry-run",
    "l1": "memo pipeline-retry --stage l1",
    "l2": "memo pipeline-retry --stage l2",
    "l3": "memo pipeline-retry --stage l3",
    "other": "memo recover --dry-run",
}


def _now() -> datetime:
    """返回去掉时区信息的 UTC 时间，便于与 MySQL datetime 对齐。"""
    return datetime.now(UTC).replace(tzinfo=None)


def is_warmup_turn(conversation_count: int | None) -> bool:
    """判断当前 session 是否仍处于 warmup 阶段。

    这里的 conversation_count 按完整 turn 计数：assistant 消息落库后才 +1。
    warmup 的目标是让新会话前几轮更快沉淀 L2，而不是改变记忆真源。
    """
    return (conversation_count or 0) <= PIPELINE_WARMUP_TURN_LIMIT


def l2_memory_threshold_for_turn(conversation_count: int | None) -> int:
    """根据当前轮次返回 L2 触发阈值。"""
    return WARMUP_L2_MEMORY_THRESHOLD if is_warmup_turn(conversation_count) else L2_MEMORY_THRESHOLD


def build_pipeline_schedule_snapshot(state: object | None) -> dict[str, object]:
    """生成可读的调度策略快照，解释为什么会触发某层流水线。

    执行步骤：
    1. 读取当前 session 已完成的 turn 数。
    2. 判断是否处于 warmup 阶段。
    3. 根据 warmup / steady 模式给出 L1/L2/L3 当前阈值。
    4. 返回面向人类的 explanation，供 demo、CLI、诊断包直接展示。
    """
    # 与阶段快照统一读取字典和对象，避免轮次与调度模式不一致。
    conversation_count = _state_get(state, "conversation_count", 0)
    warmup = is_warmup_turn(conversation_count)
    idle_timeout_seconds = max(0, get_settings().PIPELINE_L1_IDLE_TIMEOUT_SECONDS)
    warmup_remaining_turns = max(0, PIPELINE_WARMUP_TURN_LIMIT - int(conversation_count or 0))
    l2_threshold = l2_memory_threshold_for_turn(conversation_count)
    return {
        "mode": "warmup" if warmup else "steady",
        "conversation_count": conversation_count,
        "warmup_turn_limit": PIPELINE_WARMUP_TURN_LIMIT,
        "warmup_remaining_turns": warmup_remaining_turns,
        "extract_conversation_threshold": EXTRACT_CONVERSATION_THRESHOLD,
        "l2_memory_threshold": l2_threshold,
        "steady_l2_memory_threshold": L2_MEMORY_THRESHOLD,
        "warmup_l2_memory_threshold": WARMUP_L2_MEMORY_THRESHOLD,
        "l1_idle_timeout_seconds": idle_timeout_seconds,
        "l2_interval_seconds": int(L2_INTERVAL.total_seconds()),
        "persona_scenario_threshold": PERSONA_SCENARIO_THRESHOLD,
        "persona_interval_seconds": int(PERSONA_INTERVAL.total_seconds()),
        "next_thresholds": {
            "l1_turns": EXTRACT_CONVERSATION_THRESHOLD,
            "l2_effective_memories": l2_threshold,
            "l3_effective_scenarios": PERSONA_SCENARIO_THRESHOLD,
        },
        "explanation": (
            f"warmup 前 {PIPELINE_WARMUP_TURN_LIMIT} 轮会用更低 L2 阈值，"
            f"当前还剩 {warmup_remaining_turns} 轮；新增 {l2_threshold} 条有效 L1 即可推进 L2。"
            if warmup
            else f"当前处于稳定调度；新增 {l2_threshold} 条有效 L1 或超过 {int(L2_INTERVAL.total_seconds())} 秒会推进 L2。"
        ),
    }


def _state_get(state: object | dict | None, name: str, default: object = None) -> object:
    """兼容 ORM 对象和 demo dict 的轻量取值工具。"""
    if state is None:
        return default
    if isinstance(state, dict):
        return state.get(name, default)
    return getattr(state, name, default)


def _task_get(task: object | dict, name: str, default: object = None) -> object:
    """兼容 ORM task 和 dict task 的轻量取值工具。"""
    if isinstance(task, dict):
        return task.get(name, default)
    return getattr(task, name, default)


def _empty_task_stage_map() -> dict[str, dict[str, object]]:
    """初始化任务侧阶段表；这里只描述任务状态，不判断业务 checkpoint。"""
    return {
        stage: {
            "status": "idle",
            "task_count": 0,
            "active_count": 0,
            "failed_count": 0,
            "latest_task_id": None,
            "latest_task_type": None,
            "latest_status": None,
            "latest_error_message": None,
            "recovery_action": "none",
            "recovery_command": None,
        }
        for stage in PIPELINE_TASK_STAGE_ORDER
    }


def _apply_task_to_stage(stages: dict[str, dict[str, object]], task: object | dict) -> None:
    """把单条 memo_task 聚合到 summary/embedding/L1/L2/L3 等任务阶段。"""
    task_type = str(_task_get(task, "task_type", "unknown") or "unknown")
    status = str(_task_get(task, "status", "unknown") or "unknown")
    stage = TASK_STAGE_MAP.get(task_type, "other")
    item = stages[stage]
    item["task_count"] = int(item["task_count"]) + 1
    task_id = _task_get(task, "id")
    current_latest_id = item.get("latest_task_id")
    if current_latest_id is None or (task_id is not None and int(task_id) > int(current_latest_id)):
        # 这里只保留“该阶段最近一条任务”的元信息，方便诊断时快速看到最新错误和状态。
        item["latest_task_id"] = task_id
        item["latest_task_type"] = task_type
        item["latest_status"] = status
        item["latest_error_message"] = _task_get(task, "error_message")
    if status in ACTIVE_TASK_STATUSES:
        item["active_count"] = int(item["active_count"]) + 1
    if status in FAILED_TASK_STATUSES:
        item["failed_count"] = int(item["failed_count"]) + 1


def _finalize_task_stage_map(stages: dict[str, dict[str, object]]) -> tuple[bool, list[str]]:
    """把聚合计数翻译成可读状态和下一步建议。"""
    needs_attention = False
    next_actions: list[str] = []
    for stage, item in stages.items():
        # failed 优先级最高，因为它通常说明这层已经确定卡住，而不是单纯还在处理中。
        if int(item["failed_count"]) > 0:
            item["status"] = "failed"
            item["recovery_action"] = "inspect_error_then_retry"
            item["recovery_command"] = PIPELINE_RECOVERY_COMMANDS.get(stage)
            needs_attention = True
            next_actions.append(f"{stage} 阶段存在 failed task，先查看 latest_error_message，再决定是否 pipeline-retry/reindex。")
        elif int(item["active_count"]) > 0:
            # active 不一定是故障，但对运维视角来说需要提醒“别误以为流程已经停住”。
            item["status"] = "active"
            item["recovery_action"] = "ensure_worker_or_recover_stale_running"
            item["recovery_command"] = "memo recover --dry-run"
            needs_attention = True
            next_actions.append(f"{stage} 阶段仍有 queued/pending/running task，确认 RQ worker 是否运行。")
        elif int(item["task_count"]) > 0:
            item["status"] = "done"
            item["recovery_action"] = "none"
    if not next_actions:
        next_actions.append("任务侧 summary/embedding/reindex 没有待处理或失败记录。")
    return needs_attention, next_actions


def build_pipeline_task_stage_snapshot(tasks: list[object | dict] | None) -> dict[str, object]:
    """把 memo_tasks 归类成流水线侧任务状态。

    `memo_pipeline_states` 解释 L1/L2/L3 业务 checkpoint；但 Tencent 风格的
    recovery 面板还需要知道是否卡在 summary、embedding、reindex 这些副作用
    任务。这里只读 memo_tasks，不修改状态，供 Service/CLI/Demo/诊断包复用。
    """
    stages = _empty_task_stage_map()
    # 先逐条归并任务，再统一计算“failed/active/done”这类面向人的阶段结论。
    for task in tasks or []:
        _apply_task_to_stage(stages, task)
    needs_attention, next_actions = _finalize_task_stage_map(stages)
    return {
        "has_tasks": bool(tasks),
        "needs_attention": needs_attention,
        "stages": stages,
        "next_actions": next_actions,
    }


def summarize_pipeline_checkpoint_outcomes(
    checkpoint_outcomes: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """汇总 L1/L2/L3 最近 checkpoint 结果。

    worker task 的 `done` 只代表代码执行完，不代表 L1/L2/L3 业务游标真的推进。
    Tencent 主干更关心“这一层是否真的沉淀了有效产物”。这里把 L1 的
    “输入已消费但无新 atom”、L2/L3 的“任务 done 但 checkpoint skipped”
    单独整理出来，供 Service、CLI、Demo 共用。
    """

    latest_by_stage = {
        stage: outcomes[0] if outcomes else None
        for stage, outcomes in checkpoint_outcomes.items()
    }
    # 这里只看每个阶段最近一次结果，目标是快速回答
    # “当前最主要卡点在哪”，而不是完整展示所有历史。
    skipped_stages: list[str] = []
    advanced_stages: list[str] = []
    next_actions: list[str] = []
    observed_stages: list[str] = []

    for stage, latest in latest_by_stage.items():
        if not latest:
            continue
        observed_stages.append(stage)
        if latest.get("business_output_advanced") or latest.get("checkpoint_advanced"):
            # 这一层最近一次确实推进了业务产物或 checkpoint，不算当前阻塞点。
            advanced_stages.append(stage)
            continue
        skipped_stages.append(stage)
        if stage == "l1":
            next_actions.append("L1 最近只消费了输入但没有新 atom；如果持续发生，检查提取 prompt、过滤和去重。")
        elif stage == "l2":
            next_actions.append("L2 最近没有推进 checkpoint；优先检查 scene_hint 分组、重复场景治理和有效证据数量。")
        elif stage == "l3":
            next_actions.append("L3 最近没有推进 checkpoint；优先检查 persona 是否相似跳过、漂移需 review 或缺少稳定 L2。")

    if not observed_stages:
        # 一次都没跑过时，不应该误报失败；更准确的结论是“还没有足够历史可判断”。
        checkpoint_health = "no_checkpoint_history"
        primary_blocked_stage = None
        next_actions.append("还没有可判断的 L1/L2/L3 checkpoint 结果；先完成至少一轮后台任务。")
    elif skipped_stages and advanced_stages:
        checkpoint_health = "partial_business_advance"
        primary_blocked_stage = skipped_stages[0]
    elif skipped_stages:
        checkpoint_health = "no_business_advance"
        primary_blocked_stage = skipped_stages[0]
    else:
        checkpoint_health = "all_business_advanced"
        primary_blocked_stage = None

    return {
        "latest_by_stage": latest_by_stage,
        "observed_stages": observed_stages,
        "advanced_stages": advanced_stages,
        "skipped_stages": skipped_stages,
        "skipped_count": len(skipped_stages),
        "advanced_count": len(advanced_stages),
        "checkpoint_health": checkpoint_health,
        "primary_blocked_stage": primary_blocked_stage,
        "needs_attention": bool(skipped_stages),
        "next_actions": next_actions,
    }


def _l1_checkpoint_outcome(task: object | dict, status: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """从 extract_l1 task payload 中提取 L1 是否真实新增 atom。"""
    metrics = payload.get("quality_metrics") if isinstance(payload.get("quality_metrics"), dict) else {}
    l1_quality = metrics.get("l1_quality_summary") if isinstance(metrics.get("l1_quality_summary"), dict) else None
    if not isinstance(l1_quality, dict):
        # 老任务或异常任务可能没有这段质量摘要；此时不强行猜测业务推进结果。
        return None
    inserted_count = int(l1_quality.get("inserted_count") or 0)
    return {
        "id": _task_get(task, "id"),
        "task_status": status,
        "updated_at": _task_get(task, "updated_at"),
        "checkpoint_status": "output_advanced" if inserted_count > 0 else "input_consumed_no_new_l1",
        "input_checkpoint_advanced": status == "done",
        "business_output_advanced": inserted_count > 0,
        "inserted_count": inserted_count,
        "skip_reason": None if inserted_count > 0 else l1_quality.get("status"),
        "next_action": l1_quality.get("next_action"),
    }


def _l2_checkpoint_outcome(task: object | dict, status: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """从 build_l2 task payload 中提取 L2 场景 checkpoint 是否推进。"""
    if "l2_checkpoint_advanced" not in payload:
        # 没有显式 checkpoint 字段时，说明这条任务还不满足白盒诊断所需的信息粒度。
        return None
    advanced = bool(payload.get("l2_checkpoint_advanced"))
    return {
        "id": _task_get(task, "id"),
        "task_status": status,
        "updated_at": _task_get(task, "updated_at"),
        "checkpoint_status": "advanced" if advanced else "skipped",
        "checkpoint_advanced": advanced,
        "skip_reason": payload.get("checkpoint_skip_reason"),
        "built_count": payload.get("built_count", 0),
        "updated_count": payload.get("updated_count", 0),
        "merged_count": payload.get("merged_count", 0),
        "next_action": "continue_to_persona" if advanced else "keep_l1_cursor_for_future_l2_retry",
    }


def _l3_checkpoint_outcome(task: object | dict, status: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """从 refresh_persona task payload 中提取 L3 persona checkpoint 是否推进。"""
    if "l3_checkpoint_advanced" not in payload:
        return None
    advanced = bool(payload.get("l3_checkpoint_advanced"))
    return {
        "id": _task_get(task, "id"),
        "task_status": status,
        "updated_at": _task_get(task, "updated_at"),
        "checkpoint_status": "advanced" if advanced else "skipped",
        "checkpoint_advanced": advanced,
        "skip_reason": payload.get("checkpoint_skip_reason"),
        "result_status": payload.get("status"),
        "persona_id": payload.get("persona_id"),
        "next_action": "use_active_persona_in_recall" if advanced else "review_persona_or_wait_for_stable_l2",
    }


def build_pipeline_checkpoint_outcome_summary(tasks: list[object | dict] | None) -> dict[str, Any]:
    """从 memo_tasks 直接生成 L1/L2/L3 业务推进摘要。

    这个函数只读任务 payload，不改数据库。它把任务状态和业务 checkpoint 拆开：
    - L1：`done` 可能只是消费了输入，只有 `inserted_count > 0` 才有新 atom。
    - L2：`done` 可能没有 create/update/merge，需看 `l2_checkpoint_advanced`。
    - L3：`done` 可能因为相似/漂移 review 跳过，需看 `l3_checkpoint_advanced`。
    """

    checkpoint_outcomes: dict[str, list[dict[str, Any]]] = {"l1": [], "l2": [], "l3": []}
    sorted_tasks = sorted(
        tasks or [],
        key=lambda task: int(_task_get(task, "id", 0) or 0),
        reverse=True,
    )
    # 按 id 倒序看最新任务，保证“最近一次业务推进情况”总能排在最前面。

    for task in sorted_tasks:
        task_type = str(_task_get(task, "task_type", "") or "")
        status = str(_task_get(task, "status", "") or "")
        payload = _task_get(task, "payload", {})
        payload = payload if isinstance(payload, dict) else {}
        outcome = None
        if task_type == "extract_l1":
            outcome = _l1_checkpoint_outcome(task, status, payload)
            target_stage = "l1"
        elif task_type == "build_l2":
            outcome = _l2_checkpoint_outcome(task, status, payload)
            target_stage = "l2"
        elif task_type == "refresh_persona":
            outcome = _l3_checkpoint_outcome(task, status, payload)
            target_stage = "l3"
        else:
            # 这里只关心会推进业务游标的主链任务；
            # summary/embedding/reindex 之类的派生任务交给 task_stage_snapshot 处理。
            continue
        if outcome:
            # 保留每个阶段按新到旧的结果列表，便于后续 UI 同时展示“最近一次结果”和短历史。
            checkpoint_outcomes[target_stage].append(outcome)

    summary = summarize_pipeline_checkpoint_outcomes(checkpoint_outcomes)
    summary["outcomes_by_stage"] = checkpoint_outcomes
    return summary


def _stage_status(stages: object, stage: str, *, default: str) -> str:
    """从阶段快照中安全读取 status，兼容缺字段的旧调试数据。"""
    item = stages.get(stage) if isinstance(stages, dict) else None
    if not isinstance(item, dict):
        return default
    return str(item.get("status") or default)


def _command_from_retry_actions(retry_actions: object, stage: str) -> str | None:
    """从 retry_actions 中找到某个 L1/L2/L3 阶段对应的 dry-run 命令。"""
    if not isinstance(retry_actions, list):
        return None
    for action in retry_actions:
        if isinstance(action, dict) and action.get("stage") == stage:
            # 先给 dry-run 命令，其次才退回 execute 命令，避免诊断页默认展示危险动作。
            return str(action.get("dry_run_command") or action.get("execute_command") or "")
    return None


def _task_stage_blocker(stage: str, *, status: str, command: str | None) -> dict[str, object] | None:
    """把任务侧 failed/active 状态翻译成阻塞摘要。"""
    if status == "failed":
        return {
            "has_blocker": True,
            "blocking_area": "task",
            "blocking_stage": stage,
            "severity": "error",
            "reason": f"{stage} 阶段存在 failed task。",
            "recommended_action": "先查看该阶段 latest_error_message；修复外部依赖后再按阶段重试或 reindex。",
            "recommended_command": command or ("memo reindex --dry-run" if stage == "reindex" else f"memo pipeline-retry --stage {stage}"),
        }
    if status == "active":
        return {
            "has_blocker": True,
            "blocking_area": "task",
            "blocking_stage": stage,
            "severity": "warning",
            "reason": f"{stage} 阶段仍有 queued/pending/running task。",
            "recommended_action": "保持 RQ worker 运行；如果长时间不动，再执行 memo recover --dry-run。",
            "recommended_command": "memo recover --dry-run",
        }
    return None


def _pipeline_stage_blocker(stage: str, *, status: str, command: str | None) -> dict[str, object] | None:
    """把 L1/L2/L3 checkpoint failed/ready 状态翻译成阻塞摘要。"""
    if status == "failed":
        return {
            "has_blocker": True,
            "blocking_area": "pipeline",
            "blocking_stage": stage,
            "severity": "error",
            "reason": f"{stage} checkpoint 标记为 failed。",
            "recommended_action": "先查看 last_failure 和 memo_tasks 错误，再用 pipeline-retry dry-run 确认重试范围。",
            "recommended_command": command or f"memo pipeline-retry --stage {stage}",
        }
    if status == "ready":
        return {
            "has_blocker": True,
            "blocking_area": "pipeline",
            "blocking_stage": stage,
            "severity": "info",
            "reason": f"{stage} 已满足推进条件，但还没有完成。",
            "recommended_action": "可以等待自动 worker，也可以用 pipeline-retry dry-run 检查将要入队的任务。",
            "recommended_command": command or f"memo pipeline-retry --stage {stage}",
        }
    return None


def build_pipeline_blocking_summary(
    stage_snapshot: dict[str, object],
    task_stage_snapshot: dict[str, object],
) -> dict[str, object]:
    """把业务 checkpoint 和任务侧状态合成一个“最先处理什么”的摘要。

    TencentDB-Agent-Memory 的恢复体验不是让用户分别看 L1/L2/L3、summary、
    embedding、reindex 多张表，而是要能快速判断当前最大阻塞点。这个函数
    不执行任何恢复，只把已经计算好的两个快照合成一个优先级判断，供
    Service、CLI、Demo、诊断包共用。
    """
    task_stages = task_stage_snapshot.get("stages") if isinstance(task_stage_snapshot.get("stages"), dict) else {}
    pipeline_stages = stage_snapshot.get("stages") if isinstance(stage_snapshot.get("stages"), dict) else {}
    retry_actions = stage_snapshot.get("retry_actions") if isinstance(stage_snapshot.get("retry_actions"), list) else []

    # 先处理明确失败：副作用任务失败通常会阻断索引/摘要；业务阶段失败会阻断 L1/L2/L3。
    for stage in ("summary", "embedding", "reindex", "l1", "l2", "l3"):
        blocker = _task_stage_blocker(
            stage,
            status=_stage_status(task_stages, stage, default="idle"),
            command=_command_from_retry_actions(retry_actions, stage),
        )
        if blocker and blocker["severity"] == "error":
            return blocker

    for stage in ("l1", "l2", "l3"):
        blocker = _pipeline_stage_blocker(
            stage,
            status=_stage_status(pipeline_stages, stage, default="waiting"),
            command=_command_from_retry_actions(retry_actions, stage),
        )
        if blocker and blocker["severity"] == "error":
            return blocker

    # 其次处理 active：说明 worker/队列仍在跑，用户需要等或检查 worker。
    for stage in ("summary", "embedding", "reindex", "l1", "l2", "l3"):
        blocker = _task_stage_blocker(
            stage,
            status=_stage_status(task_stages, stage, default="idle"),
            command=_command_from_retry_actions(retry_actions, stage),
        )
        if blocker and blocker["severity"] == "warning":
            return blocker

    # 最后处理 ready：说明没有失败，但下一层还没推进。
    for stage in ("l1", "l2", "l3"):
        blocker = _pipeline_stage_blocker(
            stage,
            status=_stage_status(pipeline_stages, stage, default="waiting"),
            command=_command_from_retry_actions(retry_actions, stage),
        )
        if blocker and blocker["severity"] == "info":
            return blocker

    return {
        "has_blocker": False,
        "blocking_area": None,
        "blocking_stage": None,
        "severity": "ok",
        "reason": "当前没有明显阻塞点。",
        "recommended_action": "继续对话并观察 L1/L2/L3 渐进沉淀。",
        "recommended_command": None,
    }


def _task_recovery_steps(task_stages: object) -> list[dict[str, object]]:
    """生成 summary/embedding/reindex 这些副作用任务的恢复步骤。"""
    steps: list[dict[str, object]] = []
    for stage in ("summary", "embedding", "reindex"):
        item = task_stages.get(stage) if isinstance(task_stages, dict) else None
        if not isinstance(item, dict):
            continue
        status = str(item.get("status") or "idle")
        if status not in {"failed", "active"}:
            # 这里只关心需要动作的阶段；done/idle 不进入恢复计划。
            continue
        steps.append(
            {
                "order": len(steps) + 1,
                "area": "task",
                "stage": stage,
                "status": status,
                "reason": "failed_task" if status == "failed" else "active_task",
                "action": item.get("recovery_action") or "inspect",
                "command": item.get("recovery_command"),
                "latest_task_id": item.get("latest_task_id"),
                "latest_error_message": item.get("latest_error_message"),
            }
        )
    return steps


def _pipeline_recovery_steps(pipeline_stages: object, retry_actions: object, *, start_order: int) -> list[dict[str, object]]:
    """生成 L1/L2/L3 业务 checkpoint 的恢复步骤。"""
    steps: list[dict[str, object]] = []
    for stage in ("l1", "l2", "l3"):
        item = pipeline_stages.get(stage) if isinstance(pipeline_stages, dict) else None
        if not isinstance(item, dict):
            continue
        status = str(item.get("status") or "waiting")
        if status not in {"failed", "ready"}:
            # 业务层恢复只处理“明确失败”或“已经满足推进条件但尚未执行”的阶段。
            continue
        steps.append(
            {
                "order": start_order + len(steps),
                "area": "pipeline",
                "stage": stage,
                "status": status,
                "reason": item.get("reason"),
                "action": "retry_stage" if status == "failed" else "enqueue_or_wait",
                "command": _command_from_retry_actions(retry_actions, stage) or f"memo pipeline-retry --stage {stage}",
                "last_input_cursor": item.get("last_input_cursor"),
                "upstream_cursor": item.get("upstream_cursor"),
            }
        )
    return steps


def _default_recovery_steps() -> list[dict[str, object]]:
    """没有阻塞时返回稳定的 ok 步骤，避免调用方再做空列表判断。"""
    return [
        {
            "order": 1,
            "area": "pipeline",
            "stage": "all",
            "status": "ok",
            "reason": "no_recovery_needed",
            "action": "observe",
            "command": None,
        }
    ]


def build_pipeline_recovery_plan(
    stage_snapshot: dict[str, object],
    task_stage_snapshot: dict[str, object],
) -> dict[str, object]:
    """生成可展示的 pipeline 恢复计划。

    `blocking_summary` 只回答“最先处理什么”；Tencent 风格 checkpoint 面板还
    需要一串有顺序的恢复步骤，让用户知道：先修副作用任务，还是先重试
    L1/L2/L3。这里不执行恢复，只把现有状态翻译成稳定计划字段。
    """

    blocking_summary = build_pipeline_blocking_summary(stage_snapshot, task_stage_snapshot)
    task_stages = task_stage_snapshot.get("stages") if isinstance(task_stage_snapshot.get("stages"), dict) else {}
    pipeline_stages = stage_snapshot.get("stages") if isinstance(stage_snapshot.get("stages"), dict) else {}
    retry_actions = stage_snapshot.get("retry_actions") if isinstance(stage_snapshot.get("retry_actions"), list) else []

    # 副作用任务会影响摘要、向量和回表证据，优先放在业务 L1/L2/L3 前面。
    steps = _task_recovery_steps(task_stages)
    steps.extend(_pipeline_recovery_steps(pipeline_stages, retry_actions, start_order=len(steps) + 1))
    if not steps:
        # 没有恢复动作时返回稳定 ok 步骤，调用方渲染逻辑可以保持一致。
        steps = _default_recovery_steps()

    return {
        "has_recovery_work": any(step["status"] != "ok" for step in steps),
        "primary_step": steps[0],
        "steps": steps,
        "blocking_summary": blocking_summary,
    }


def _empty_pipeline_stage_snapshot(schedule: dict[str, object]) -> dict[str, object]:
    """返回尚未创建 pipeline_state 时的阶段视图。

    这个状态通常出现在新 session 第一轮对话之前。单独抽出来可以让
    `build_pipeline_stage_snapshot()` 只关注已有 state 的 L1/L2/L3 判断。
    """
    return {
        "has_state": False,
        "needs_attention": True,
        "mode": schedule.get("mode"),
        "checkpoint": {},
        "progress": {"conversation_count": 0, "pending_conversation_count": 0},
        "stages": {
            "l1": {"status": "waiting", "reason": "no_pipeline_state", "last_output_id": None},
            "l2": {"status": "waiting", "reason": "no_pipeline_state", "last_output_id": None},
            "l3": {"status": "waiting", "reason": "no_pipeline_state", "last_output_id": None},
        },
        "next_actions": ["当前 session 还没有流水线状态；发送一轮对话后会自动创建。"],
        "retry_actions": [],
        "last_failure": None,
    }


def _pipeline_checkpoint_snapshot(state: object | dict) -> dict[str, object]:
    """把 pipeline_state 的游标字段整理成统一 checkpoint 字典。

    checkpoint 不是单纯记录“某层曾经产出过什么”，更重要的是记录下一层
    是否已经消费到最新输入。例如 L1 产生了新的 memory_id，而 L2 还没消费，
    那 L2 就应该显示 ready。
    """
    return {
        "l1_last_memory_id": _state_get(state, "last_l1_memory_id"),
        "l2_last_scenario_id": _state_get(state, "last_l2_scenario_id"),
        "l3_last_persona_id": _state_get(state, "last_persona_id"),
        "l1_last_event_id": _state_get(state, "last_l1_event_id"),
        "l1_last_turn_id": _state_get(state, "last_l1_turn_id"),
        "l2_last_memory_id": _state_get(state, "last_l2_memory_id"),
        "l3_last_scenario_id": _state_get(state, "last_l3_scenario_id"),
        "last_extract_at": _state_get(state, "last_extract_at"),
        "last_l2_at": _state_get(state, "last_l2_at"),
        "last_persona_at": _state_get(state, "last_persona_at"),
    }


def _l1_stage_state(*, checkpoint: dict[str, object], pending_count: int, failed_stage: object) -> dict[str, object]:
    """判断 L1 是否 waiting/ready/done/failed。"""
    l1_memory_id = checkpoint["l1_last_memory_id"]
    has_input_checkpoint = bool(checkpoint["l1_last_event_id"] or checkpoint["l1_last_turn_id"])
    if failed_stage == "extract_l1":
        status, reason = "failed", "failed"
    elif pending_count > 0:
        # 只要还有未消费对话，L1 就应视作 ready，而不是简单 waiting。
        status, reason = "ready", "pending_conversations"
    elif l1_memory_id:
        status, reason = "done", "has_l1_memory_checkpoint"
    elif has_input_checkpoint:
        # 没有新 memory 但有输入游标，说明 L1 已处理过这批输入，只是没有沉淀出 atom。
        status, reason = "done", "processed_no_new_l1_memory"
    else:
        status, reason = "waiting", "waiting_for_capture"
    return {
        "status": status,
        "reason": reason,
        "last_output_id": checkpoint["l1_last_memory_id"],
        "last_input_cursor": checkpoint["l1_last_event_id"] or checkpoint["l1_last_turn_id"],
    }


def _l2_stage_state(*, checkpoint: dict[str, object], failed_stage: object) -> dict[str, object]:
    """判断 L2 是否还有未消费的新 L1 memory。"""
    l1_memory_id = checkpoint["l1_last_memory_id"]
    l2_memory_id = checkpoint["l2_last_memory_id"]
    l2_scenario_id = checkpoint["l2_last_scenario_id"]
    # L2 的 ready 判断基于“上游 L1 游标是否领先于 L2 已消费游标”，而不是只看时间戳。
    has_unconsumed_l1 = bool(l1_memory_id and (l2_memory_id is None or int(l1_memory_id) > int(l2_memory_id)))
    if failed_stage == "build_l2":
        status, reason = "failed", "failed"
    elif has_unconsumed_l1:
        status, reason = "ready", "new_l1_memory_since_l2_checkpoint"
    elif l2_scenario_id or l2_memory_id:
        status, reason = "done", "has_l2_checkpoint"
    else:
        status, reason = "waiting", "waiting_for_l1"
    return {
        "status": status,
        "reason": reason,
        "last_output_id": checkpoint["l2_last_scenario_id"],
        "last_input_cursor": checkpoint["l2_last_memory_id"],
        "upstream_cursor": checkpoint["l1_last_memory_id"],
    }


def _l3_stage_state(*, checkpoint: dict[str, object], failed_stage: object) -> dict[str, object]:
    """判断 L3 persona 是否还有未消费的新 L2 scenario。"""
    l2_scenario_id = checkpoint["l2_last_scenario_id"]
    l3_scenario_id = checkpoint["l3_last_scenario_id"]
    l3_persona_id = checkpoint["l3_last_persona_id"]
    # L3 跟 L2 的关系与 L2 跟 L1 一样：关键是“有没有新上游产物尚未被消费”。
    has_unconsumed_l2 = bool(l2_scenario_id and (l3_scenario_id is None or int(l2_scenario_id) > int(l3_scenario_id)))
    if failed_stage == "refresh_persona":
        status, reason = "failed", "failed"
    elif has_unconsumed_l2:
        status, reason = "ready", "new_l2_scenario_since_l3_checkpoint"
    elif l3_persona_id or l3_scenario_id:
        status, reason = "done", "has_l3_checkpoint"
    else:
        status, reason = "waiting", "waiting_for_l2"
    return {
        "status": status,
        "reason": reason,
        "last_output_id": checkpoint["l3_last_persona_id"],
        "last_input_cursor": checkpoint["l3_last_scenario_id"],
        "upstream_cursor": checkpoint["l2_last_scenario_id"],
    }


def _build_pipeline_stage_states(
    *,
    checkpoint: dict[str, object],
    pending_count: int,
    failed_stage: object,
) -> dict[str, dict[str, object]]:
    """根据 checkpoint 判断 L1/L2/L3 当前状态。

    执行规则：
    1. L1 看 pending conversation 或 L1 输入游标。
    2. L2 看是否有未被 L2 消费的新 L1 memory。
    3. L3 看是否有未被 L3 消费的新 L2 scenario。
    4. failed_stage 优先级最高，直接覆盖对应层状态。
    """
    return {
        "l1": _l1_stage_state(checkpoint=checkpoint, pending_count=pending_count, failed_stage=failed_stage),
        "l2": _l2_stage_state(checkpoint=checkpoint, failed_stage=failed_stage),
        "l3": _l3_stage_state(checkpoint=checkpoint, failed_stage=failed_stage),
    }


def _build_pipeline_next_actions(*, failed_stage: object, pending_count: int, stages: dict[str, dict[str, object]]) -> list[str]:
    """生成给人看的下一步建议；只解释 checkpoint 状态，不执行任何恢复。"""
    next_actions: list[str] = []
    if failed_stage:
        next_actions.append(f"最近失败阶段是 {failed_stage}，优先看 memo_tasks 的 error_message 并重试该阶段。")
    if pending_count > 0:
        next_actions.append(f"还有 {pending_count} 条新对话等待 L1 提取；确认 RQ worker 是否在运行。")
    if stages["l2"]["status"] == "ready":
        next_actions.append("L1 已经有产物但 L2 还没推进；可以等待或手动触发 build_l2。")
    if stages["l3"]["status"] == "ready":
        next_actions.append("L2 已经有场景但 persona 还没刷新；可以等待或手动触发 refresh_persona。")
    if not next_actions:
        next_actions.append("流水线 checkpoint 正常；继续对话即可观察 L1/L2/L3 渐进沉淀。")
    return next_actions


def _build_pipeline_retry_actions(*, failed_stage: object, pending_count: int, stages: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    """生成可执行的阶段重试建议，区分“任务失败”和“业务 checkpoint 未推进”。"""
    retry_actions: list[dict[str, object]] = []
    stage_to_task = {
        "l1": "extract_l1",
        "l2": "build_l2",
        "l3": "refresh_persona",
    }

    def add_retry_action(stage_key: str, *, reason: str) -> None:
        if any(item["stage"] == stage_key for item in retry_actions):
            return
        retry_actions.append(
            {
                "stage": stage_key,
                "task_type": stage_to_task[stage_key],
                "reason": reason,
                "dry_run_command": f"memo pipeline-retry --stage {stage_key}",
                "execute_command": f"memo pipeline-retry --stage {stage_key} --execute",
            }
        )

    failed_stage_to_key = {
        "extract_l1": "l1",
        "build_l2": "l2",
        "refresh_persona": "l3",
    }
    if failed_stage in failed_stage_to_key:
        add_retry_action(failed_stage_to_key[str(failed_stage)], reason="last_failed_stage")
    if pending_count > 0:
        add_retry_action("l1", reason="pending_conversations")
    if stages["l2"]["status"] == "ready":
        add_retry_action("l2", reason="l1_ready")
    if stages["l3"]["status"] == "ready":
        add_retry_action("l3", reason="l2_ready")
    return retry_actions


def build_pipeline_stage_snapshot(
    state: object | dict | None,
    schedule_snapshot: dict[str, object] | None = None,
) -> dict[str, object]:
    """把流水线 checkpoint 转成 L1/L2/L3 状态机视图。

    TencentDB-Agent-Memory 的 pipeline 强调“知道卡在哪一层”。这个函数不执行
    任何调度，只把当前状态解释成可读阶段：L1 提取、L2 场景、L3 persona
    分别是 waiting / ready / done / failed，便于 Demo、诊断导出和 CLI 复用。
    """
    schedule = schedule_snapshot or build_pipeline_schedule_snapshot(state)
    if state is None:
        return _empty_pipeline_stage_snapshot(schedule)

    pending_count = int(_state_get(state, "pending_conversation_count", 0) or 0)
    failed_stage = _state_get(state, "last_failed_stage")
    last_error = _state_get(state, "last_error_message")
    checkpoint = _pipeline_checkpoint_snapshot(state)

    # 先把底层 cursor 翻译成三层状态，再派生出 next_actions / retry_actions 这类运维解释字段。
    stages = _build_pipeline_stage_states(
        checkpoint=checkpoint,
        pending_count=pending_count,
        failed_stage=failed_stage,
    )
    next_actions = _build_pipeline_next_actions(
        failed_stage=failed_stage,
        pending_count=pending_count,
        stages=stages,
    )
    retry_actions = _build_pipeline_retry_actions(
        failed_stage=failed_stage,
        pending_count=pending_count,
        stages=stages,
    )

    return {
        "has_state": True,
        "needs_attention": bool(failed_stage or pending_count > 0 or stages["l2"]["status"] == "ready" or stages["l3"]["status"] == "ready"),
        "mode": schedule.get("mode"),
        "checkpoint": checkpoint,
        "progress": {
            "conversation_count": _state_get(state, "conversation_count"),
            "pending_conversation_count": pending_count,
            "updated_at": _state_get(state, "updated_at"),
        },
        "stages": stages,
        "next_actions": next_actions,
        "retry_actions": retry_actions,
        "last_failure": (
            {"stage": failed_stage, "error_message": last_error}
            if failed_stage or last_error
            else None
        ),
    }


def should_schedule_idle_extract(state: object, *, now: datetime | None = None) -> bool:
    """判断某个 pipeline_state 是否因用户空闲而需要补发 L1 提取。

    Tencent 的 pipeline 支持 idle timeout：用户停住后也能沉淀当前上下文。
    这里保持保守：只有 pending_conversation_count > 0 且状态更新时间超过阈值，
    才触发补偿入队，避免和正常 capture 后立即提取重复。
    """
    pending_count = int(getattr(state, "pending_conversation_count", 0) or 0)
    if pending_count <= 0:
        return False
    idle_timeout_seconds = max(0, get_settings().PIPELINE_L1_IDLE_TIMEOUT_SECONDS)
    if idle_timeout_seconds <= 0:
        return False
    updated_at = getattr(state, "updated_at", None)
    if updated_at is None:
        return False
    current_time = now or _now()
    return current_time - updated_at >= timedelta(seconds=idle_timeout_seconds)


async def mark_idle_extract_scheduled(
    session: AsyncSession,
    *,
    state: object,
) -> None:
    """空闲扫描入队后预留 checkpoint，避免下一次扫描重复入队同一批 turn。"""
    await update_pipeline_state(
        session,
        state,  # type: ignore[arg-type]
        pending_conversation_count=0,
        last_extract_at=_now(),
        last_failed_stage=None,
        last_error_message=None,
    )


async def mark_capture_and_check_extract(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    allow_extract: bool = True,
) -> bool:
    """在 capture 后累计待提取轮次，并判断是否该触发 L1。

    执行步骤：
    1. 找到或创建当前 user/session 的 pipeline state。
    2. 把本次完整 assistant 输出记为 1 个可提取 turn。
    3. 如果 pending turn 达到 L1 阈值，则清零 pending 并更新时间戳。
    4. 返回是否需要 enqueue `extract_l1`。

    `allow_extract=False` 现在只作为外部维护、测试或宿主适配的安全阀：
    memo 主链默认允许提取，不再读取 adapters/task_context 的短期状态。
    如果外部明确关闭提取，只累计 pending turn，不清零游标、不更新时间戳。
    """
    state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id)
    state.conversation_count += 1
    state.pending_conversation_count += 1

    should_extract = allow_extract and state.pending_conversation_count >= EXTRACT_CONVERSATION_THRESHOLD
    if should_extract:
        state.pending_conversation_count = 0
        state.last_extract_at = _now()

    await session.commit()
    await session.refresh(state)
    return should_extract


async def should_schedule_l2(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    last_l2_at: datetime | None,
    conversation_count: int | None = None,
) -> bool:
    """根据 L1 累积量与时间间隔判断是否应该触发 L2。"""
    if last_l2_at is None:
        # 从未跑过 L2 时直接允许首次构建，避免新用户长期卡在只有 L1 的状态。
        return True
    memory_count = await count_memories_since(session, user_id=user_id, session_id=session_id, since=last_l2_at)
    if memory_count >= l2_memory_threshold_for_turn(conversation_count):
        return True
    # 即使新增 L1 不足阈值，也允许按时间窗口做一次补偿聚合，避免场景长期不刷新。
    return _now() - last_l2_at >= L2_INTERVAL


async def should_schedule_persona(
    session: AsyncSession,
    *,
    user_id: str,
    last_persona_at: datetime | None,
) -> bool:
    """根据场景累积量与时间间隔判断是否应该刷新 persona。"""
    if last_persona_at is None:
        return True
    scenario_count = await count_scenarios_since(session, user_id=user_id, since=last_persona_at)
    if scenario_count >= PERSONA_SCENARIO_THRESHOLD:
        return True
    # persona 更新频率更低，因此除了数量阈值外，还允许按长时间间隔兜底刷新。
    return _now() - last_persona_at >= PERSONA_INTERVAL


async def mark_l2_completed(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    scenario_ids: list[int] | None = None,
    source_memory_ids: list[int] | None = None,
) -> None:
    """记录 L2 完成 checkpoint。

    这里记录两类信息：
    - 本次 L2 最后消费到哪个 L1 memory。
    - 本次 L2 真实推进到了哪个 scenario。

    后续 pipeline 会用这些游标判断“是否还有新 L1 没被 L2 消费”。
    """
    state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id)
    # 这里同时推进“输出游标”和“已消费输入游标”，后续才能准确判断是否还有新 L1 待消费。
    await update_pipeline_state(
        session,
        state,
        last_l2_at=_now(),
        last_l2_scenario_id=max(scenario_ids) if scenario_ids else state.last_l2_scenario_id,
        last_l2_memory_id=max(source_memory_ids) if source_memory_ids else state.last_l2_memory_id,
        last_failed_stage=None,
        last_error_message=None,
    )


async def mark_persona_completed(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    persona_id: int | None = None,
    source_scenario_ids: list[int] | None = None,
) -> None:
    """记录 L3 persona 完成 checkpoint。

    L3 checkpoint 不只看是否生成了 persona，还要记录它消费到哪个 L2
    scenario。这样当新 scenario 出现时，系统能判断 persona 是否需要再刷新。
    """
    state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id)
    # persona 完成后既要记录 persona 版本，也要记住消费到了哪个 scenario。
    await update_pipeline_state(
        session,
        state,
        last_persona_at=_now(),
        last_persona_id=persona_id if persona_id is not None else state.last_persona_id,
        last_l3_scenario_id=max(source_scenario_ids) if source_scenario_ids else state.last_l3_scenario_id,
        last_failed_stage=None,
        last_error_message=None,
    )


async def mark_l1_completed(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    memory_ids: list[int] | None = None,
    source_event_ids: list[int] | None = None,
    source_turn_ids: list[str] | None = None,
) -> None:
    """记录 L1 提取 checkpoint。

    执行步骤：
    1. 清零 pending conversation，表示这一批 turn 已经被 L1 尝试处理。
    2. 如果产生新 memory，记录最新 memory_id。
    3. 同时记录 source event/turn 游标，即使本轮没有新 memory，也能说明
       L1 已经处理过这些输入，避免无限重复入队。
    """
    state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id)
    normalized_turn_ids = [turn_id for turn_id in (source_turn_ids or []) if turn_id]
    await update_pipeline_state(
        session,
        state,
        last_extract_at=_now(),
        pending_conversation_count=0,
        last_l1_memory_id=max(memory_ids) if memory_ids else state.last_l1_memory_id,
        last_l1_event_id=max(source_event_ids) if source_event_ids else state.last_l1_event_id,
        last_l1_turn_id=normalized_turn_ids[-1] if normalized_turn_ids else state.last_l1_turn_id,
        last_failed_stage=None,
        last_error_message=None,
    )


async def mark_pipeline_failed(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    stage: str,
    error_message: str,
) -> None:
    """记录流水线失败位置，避免 worker 异常后只剩一条 failed task 难排查。"""
    state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id)
    # 错误信息截断到 2000 字符，既保留关键异常，又避免状态表被超长堆栈污染。
    await update_pipeline_state(
        session,
        state,
        last_failed_stage=stage,
        last_error_message=error_message[:2000],
    )
