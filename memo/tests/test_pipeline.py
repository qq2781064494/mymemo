"""流水线阈值测试。"""

from datetime import datetime
from datetime import timedelta
from types import SimpleNamespace

import pytest

from app.memo import pipeline as pipeline_module


def test_pipeline_thresholds_are_valid_config_values():
    """流水线阈值应随 Settings 配置读取，并保持可执行的最小边界。"""
    assert pipeline_module.EXTRACT_CONVERSATION_THRESHOLD >= 1
    assert pipeline_module.PIPELINE_WARMUP_TURN_LIMIT >= 0
    assert pipeline_module.WARMUP_L2_MEMORY_THRESHOLD >= 1
    assert pipeline_module.L2_MEMORY_THRESHOLD >= 1
    assert pipeline_module.PERSONA_SCENARIO_THRESHOLD >= 1
    assert pipeline_module.L2_INTERVAL >= timedelta(seconds=0)
    assert pipeline_module.PERSONA_INTERVAL >= timedelta(seconds=0)


def test_pipeline_warmup_schedule_snapshot_is_readable():
    """流水线状态面板应能解释当前处于 warmup 还是稳定调度。"""
    warmup_count = max(0, pipeline_module.PIPELINE_WARMUP_TURN_LIMIT - 1)
    steady_count = pipeline_module.PIPELINE_WARMUP_TURN_LIMIT + 1
    warmup = pipeline_module.build_pipeline_schedule_snapshot(SimpleNamespace(conversation_count=warmup_count))
    steady = pipeline_module.build_pipeline_schedule_snapshot(SimpleNamespace(conversation_count=steady_count))

    # warmup 与 steady 两种模式的差别必须直接体现在阈值快照里，方便运维看懂为什么
    # demo 环境会更快触发 L2/L3。
    assert warmup["mode"] == "warmup"
    assert warmup["l2_memory_threshold"] == pipeline_module.WARMUP_L2_MEMORY_THRESHOLD
    assert warmup["warmup_remaining_turns"] == max(0, pipeline_module.PIPELINE_WARMUP_TURN_LIMIT - warmup_count)
    assert warmup["next_thresholds"]["l2_effective_memories"] == pipeline_module.WARMUP_L2_MEMORY_THRESHOLD
    assert "更低 L2 阈值" in warmup["explanation"]
    assert steady["mode"] == "steady"
    assert steady["l2_memory_threshold"] == pipeline_module.L2_MEMORY_THRESHOLD
    assert steady["warmup_remaining_turns"] == 0
    assert steady["next_thresholds"]["l2_effective_memories"] == pipeline_module.L2_MEMORY_THRESHOLD
    assert "稳定调度" in steady["explanation"]
    assert "l1_idle_timeout_seconds" in warmup


@pytest.mark.parametrize(
    ("count", "mode", "remaining", "threshold_name"),
    [
        (3, "warmup", 1, "WARMUP_L2_MEMORY_THRESHOLD"),
        (4, "warmup", 0, "WARMUP_L2_MEMORY_THRESHOLD"),
        (5, "steady", 0, "L2_MEMORY_THRESHOLD"),
    ],
)
def test_pipeline_snapshots_match_for_dict_and_object(count, mode, remaining, threshold_name, monkeypatch):
    """字典与对象在预热边界两侧应给出一致的诊断和调度。"""
    # 固定验收边界，避免外部配置影响回归用例。
    monkeypatch.setattr(pipeline_module, "PIPELINE_WARMUP_TURN_LIMIT", 4)
    states = ({"conversation_count": count}, SimpleNamespace(conversation_count=count))
    schedules = [pipeline_module.build_pipeline_schedule_snapshot(state) for state in states]
    stages = [pipeline_module.build_pipeline_stage_snapshot(state) for state in states]
    threshold = getattr(pipeline_module, threshold_name)

    # 同一轮次的调度、阶段与进度均应与输入表示方式无关。
    assert schedules[0] == schedules[1]
    assert stages[0] == stages[1]
    for schedule, stage in zip(schedules, stages):
        assert schedule["mode"] == stage["mode"] == mode
        assert schedule["conversation_count"] == stage["progress"]["conversation_count"] == count
        assert schedule["warmup_remaining_turns"] == remaining
        assert schedule["l2_memory_threshold"] == threshold
        assert schedule["next_thresholds"]["l2_effective_memories"] == threshold
        assert {
            "mode", "conversation_count", "warmup_turn_limit", "warmup_remaining_turns",
            "l2_memory_threshold", "steady_l2_memory_threshold", "warmup_l2_memory_threshold",
            "next_thresholds", "explanation",
        } <= schedule.keys()
        assert {
            "has_state", "needs_attention", "mode", "checkpoint", "progress", "stages",
            "next_actions", "retry_actions", "last_failure",
        } <= stage.keys()


def test_pipeline_stage_snapshot_preserves_explicit_schedule_and_empty_state(monkeypatch):
    """显式策略的两种调用方式和无状态返回行为保持兼容。"""
    # 显式策略优先于根据轮次生成的默认策略。
    monkeypatch.setattr(pipeline_module, "PIPELINE_WARMUP_TURN_LIMIT", 4)
    state = {"conversation_count": 5}
    schedule = {"mode": "warmup"}
    positional = pipeline_module.build_pipeline_stage_snapshot(state, schedule)
    keyword = pipeline_module.build_pipeline_stage_snapshot(state, schedule_snapshot=schedule)
    assert positional == keyword
    assert positional["mode"] == "warmup"
    assert positional["progress"]["conversation_count"] == 5

    # 无状态时仍保留完整结构和三层等待原因。
    for snapshot, mode in (
        (pipeline_module.build_pipeline_stage_snapshot(None), "warmup"),
        (pipeline_module.build_pipeline_stage_snapshot(None, schedule_snapshot={"mode": "steady"}), "steady"),
    ):
        assert {
            "has_state", "needs_attention", "mode", "checkpoint", "progress", "stages",
            "next_actions", "retry_actions", "last_failure",
        } <= snapshot.keys()
        assert snapshot["mode"] == mode
        assert snapshot["has_state"] is False
        assert snapshot["progress"]["conversation_count"] == 0
        assert snapshot["progress"]["pending_conversation_count"] == 0
        for name in ("l1", "l2", "l3"):
            assert snapshot["stages"][name]["status"] == "waiting"
            assert snapshot["stages"][name]["reason"] == "no_pipeline_state"


def test_build_pipeline_stage_snapshot_explains_ready_and_failed_stages():
    """状态机摘要应直接说明 L1/L2/L3 各自卡在哪一步。"""
    summary = pipeline_module.build_pipeline_stage_snapshot(
        {
            "conversation_count": 6,
            "pending_conversation_count": 2,
            "last_l1_memory_id": 10,
            "last_l2_scenario_id": None,
            "last_persona_id": None,
            "last_l1_event_id": 88,
            "last_l1_turn_id": "turn-2",
            "last_l2_memory_id": 10,
            "last_l3_scenario_id": None,
            "last_extract_at": "2026-07-06 10:00:00",
            "last_l2_at": None,
            "last_persona_at": None,
            "last_failed_stage": "build_l2",
            "last_error_message": "bad json",
            "updated_at": "2026-07-06 10:01:00",
        },
        {"mode": "steady"},
    )

    # 这个摘要的目标不是简单吐字段，而是把 L1/L2/L3 当前是 ready / failed / waiting
    # 的原因翻译成人可读状态。
    assert summary["has_state"] is True
    assert summary["needs_attention"] is True
    assert summary["checkpoint"]["l1_last_event_id"] == 88
    assert summary["checkpoint"]["l1_last_turn_id"] == "turn-2"
    assert summary["checkpoint"]["l2_last_memory_id"] == 10
    assert summary["stages"]["l1"]["status"] == "ready"
    assert summary["stages"]["l2"]["status"] == "failed"
    assert summary["stages"]["l3"]["status"] == "waiting"
    assert summary["last_failure"]["stage"] == "build_l2"
    assert {item["stage"] for item in summary["retry_actions"]} == {"l1", "l2"}
    assert any(item["reason"] == "last_failed_stage" for item in summary["retry_actions"])
    assert any(item["reason"] == "pending_conversations" for item in summary["retry_actions"])
    assert any("build_l2" in item for item in summary["next_actions"])


def test_build_pipeline_stage_snapshot_marks_l3_ready_after_l2():
    """L2 有产物但 L3 未刷新时，应明确提示 refresh_persona。"""
    summary = pipeline_module.build_pipeline_stage_snapshot(
        {
            "conversation_count": 3,
            "pending_conversation_count": 0,
            "last_l1_memory_id": 5,
            "last_l2_memory_id": 5,
            "last_l2_scenario_id": 8,
            "last_persona_id": None,
            "last_failed_stage": None,
            "last_error_message": None,
        },
        {"mode": "warmup"},
    )

    assert summary["stages"]["l1"]["status"] == "done"
    assert summary["stages"]["l2"]["status"] == "done"
    assert summary["stages"]["l3"]["status"] == "ready"
    assert any("refresh_persona" in item for item in summary["next_actions"])


def test_build_pipeline_stage_snapshot_uses_input_cursors_for_l2_l3_readiness():
    """新上游产物出现后，下游阶段应重新 ready，而不是停留在旧 done。"""
    summary = pipeline_module.build_pipeline_stage_snapshot(
        {
            "conversation_count": 8,
            "pending_conversation_count": 0,
            "last_l1_memory_id": 20,
            "last_l2_memory_id": 12,
            "last_l2_scenario_id": 7,
            "last_l3_scenario_id": 7,
            "last_persona_id": 3,
            "last_failed_stage": None,
            "last_error_message": None,
        },
        {"mode": "steady"},
    )
    l3_ready = pipeline_module.build_pipeline_stage_snapshot(
        {
            "conversation_count": 8,
            "pending_conversation_count": 0,
            "last_l1_memory_id": 20,
            "last_l2_memory_id": 20,
            "last_l2_scenario_id": 9,
            "last_l3_scenario_id": 7,
            "last_persona_id": 3,
            "last_failed_stage": None,
            "last_error_message": None,
        },
        {"mode": "steady"},
    )

    # 新上游产物出现后，下游不应继续显示 done，而要根据 input cursor 差值重新变 ready。
    assert summary["stages"]["l2"]["status"] == "ready"
    assert summary["stages"]["l2"]["reason"] == "new_l1_memory_since_l2_checkpoint"
    assert summary["stages"]["l2"]["upstream_cursor"] == 20
    assert summary["stages"]["l2"]["last_input_cursor"] == 12
    assert any(item["stage"] == "l2" and item["reason"] == "l1_ready" for item in summary["retry_actions"])
    assert l3_ready["stages"]["l3"]["status"] == "ready"
    assert l3_ready["stages"]["l3"]["reason"] == "new_l2_scenario_since_l3_checkpoint"
    assert l3_ready["stages"]["l3"]["upstream_cursor"] == 9
    assert l3_ready["stages"]["l3"]["last_input_cursor"] == 7


def test_build_pipeline_stage_snapshot_marks_processed_l1_without_memory_done():
    """L1 处理过事件但没有插入新 memory 时，也应显示有输入 checkpoint。"""
    summary = pipeline_module.build_pipeline_stage_snapshot(
        {
            "conversation_count": 2,
            "pending_conversation_count": 0,
            "last_l1_memory_id": None,
            "last_l1_event_id": 55,
            "last_l1_turn_id": "turn-2",
            "last_l2_memory_id": None,
            "last_l2_scenario_id": None,
            "last_l3_scenario_id": None,
            "last_persona_id": None,
            "last_failed_stage": None,
            "last_error_message": None,
        },
        {"mode": "warmup"},
    )

    assert summary["stages"]["l1"]["status"] == "done"
    assert summary["stages"]["l1"]["reason"] == "processed_no_new_l1_memory"
    assert summary["stages"]["l1"]["last_input_cursor"] == 55
    assert summary["stages"]["l2"]["status"] == "waiting"


def test_build_pipeline_task_stage_snapshot_explains_side_effect_tasks():
    """任务侧状态机应解释 summary / embedding / reindex 是否卡住。"""
    snapshot = pipeline_module.build_pipeline_task_stage_snapshot(
        [
            {"id": 1, "task_type": "summarize_event", "status": "done", "error_message": None},
            {"id": 2, "task_type": "embed_memory", "status": "running", "error_message": None},
            {"id": 3, "task_type": "reindex_vectors", "status": "failed", "error_message": "milvus down"},
            {"id": 4, "task_type": "extract_l1", "status": "queued", "error_message": None},
        ]
    )

    # 任务侧摘要要把“业务主流程阶段”和“副作用任务阶段”分开解释，尤其是 embedding /
    # reindex 这类异步后台任务。
    assert snapshot["has_tasks"] is True
    assert snapshot["needs_attention"] is True
    assert snapshot["stages"]["summary"]["status"] == "done"
    assert snapshot["stages"]["embedding"]["status"] == "active"
    assert snapshot["stages"]["embedding"]["recovery_action"] == "ensure_worker_or_recover_stale_running"
    assert snapshot["stages"]["embedding"]["recovery_command"] == "memo recover --dry-run"
    assert snapshot["stages"]["reindex"]["status"] == "failed"
    assert snapshot["stages"]["reindex"]["recovery_action"] == "inspect_error_then_retry"
    assert snapshot["stages"]["reindex"]["recovery_command"] == "memo reindex --dry-run"
    assert snapshot["stages"]["summary"]["recovery_action"] == "none"
    assert snapshot["stages"]["l1"]["latest_task_type"] == "extract_l1"
    assert any("reindex" in item for item in snapshot["next_actions"])


def test_build_pipeline_blocking_summary_prioritizes_failed_side_effect_task():
    """合成阻塞摘要应优先指出最需要先处理的失败副作用任务。"""
    stage_snapshot = pipeline_module.build_pipeline_stage_snapshot(
        {
            "conversation_count": 3,
            "pending_conversation_count": 1,
            "last_l1_memory_id": 11,
            "last_l2_scenario_id": None,
            "last_persona_id": None,
            "last_failed_stage": None,
            "last_error_message": None,
        },
        {"mode": "warmup"},
    )
    task_snapshot = pipeline_module.build_pipeline_task_stage_snapshot(
        [
            {"id": 1, "task_type": "extract_l1", "status": "queued", "error_message": None},
            {"id": 2, "task_type": "reindex_vectors", "status": "failed", "error_message": "milvus down"},
        ]
    )

    blocking = pipeline_module.build_pipeline_blocking_summary(stage_snapshot, task_snapshot)

    # 如果副作用任务已经 failed，应优先把它当 blocker，而不是继续提示先跑 L1/L2。
    assert blocking["has_blocker"] is True
    assert blocking["blocking_area"] == "task"
    assert blocking["blocking_stage"] == "reindex"
    assert blocking["severity"] == "error"
    assert "failed task" in blocking["reason"]
    assert "reindex" in blocking["recommended_command"]


def test_build_pipeline_recovery_plan_orders_task_before_pipeline_retry():
    """恢复计划应先处理副作用失败，再处理 L1/L2/L3 checkpoint。"""
    stage_snapshot = pipeline_module.build_pipeline_stage_snapshot(
        {
            "conversation_count": 3,
            "pending_conversation_count": 1,
            "last_l1_memory_id": 11,
            "last_l2_scenario_id": None,
            "last_persona_id": None,
            "last_failed_stage": None,
            "last_error_message": None,
        },
        {"mode": "warmup"},
    )
    task_snapshot = pipeline_module.build_pipeline_task_stage_snapshot(
        [
            {"id": 1, "task_type": "extract_l1", "status": "queued", "error_message": None},
            {"id": 2, "task_type": "reindex_vectors", "status": "failed", "error_message": "milvus down"},
        ]
    )

    plan = pipeline_module.build_pipeline_recovery_plan(stage_snapshot, task_snapshot)

    # 恢复计划应先处理失败任务，再重试主流水线 checkpoint，顺序反了会导致重复失败。
    assert plan["has_recovery_work"] is True
    assert plan["primary_step"]["area"] == "task"
    assert plan["primary_step"]["stage"] == "reindex"
    assert plan["primary_step"]["latest_error_message"] == "milvus down"
    assert any(step["area"] == "pipeline" and step["stage"] == "l1" for step in plan["steps"])
    assert plan["blocking_summary"]["blocking_stage"] == "reindex"


def test_build_pipeline_recovery_plan_reports_observe_when_clean():
    """没有失败、ready 或 active 任务时，恢复计划应明确无需恢复。"""
    stage_snapshot = pipeline_module.build_pipeline_stage_snapshot(
        {
            "conversation_count": 3,
            "pending_conversation_count": 0,
            "last_l1_memory_id": 11,
            "last_l2_memory_id": 11,
            "last_l2_scenario_id": 8,
            "last_l3_scenario_id": 8,
            "last_persona_id": 3,
            "last_failed_stage": None,
            "last_error_message": None,
        },
        {"mode": "warmup"},
    )
    task_snapshot = pipeline_module.build_pipeline_task_stage_snapshot([])

    plan = pipeline_module.build_pipeline_recovery_plan(stage_snapshot, task_snapshot)

    assert plan["has_recovery_work"] is False
    assert plan["primary_step"]["stage"] == "all"
    assert plan["primary_step"]["action"] == "observe"
    assert plan["blocking_summary"]["severity"] == "ok"


def test_build_pipeline_checkpoint_outcome_summary_separates_task_done_from_business_advance():
    """业务 checkpoint 摘要应区分 task done 和 L1/L2/L3 是否真的推进。"""
    summary = pipeline_module.build_pipeline_checkpoint_outcome_summary(
        [
            {
                "id": 1,
                "task_type": "extract_l1",
                "status": "done",
                "updated_at": "2026-07-07 10:00:00",
                "payload": {
                    "quality_metrics": {
                        "l1_quality_summary": {
                            "status": "empty",
                            "inserted_count": 0,
                            "next_action": "adjust_prompt_or_wait_for_more_context",
                        }
                    }
                },
            },
            {
                "id": 2,
                "task_type": "build_l2",
                "status": "done",
                "updated_at": "2026-07-07 10:01:00",
                "payload": {
                    "l2_checkpoint_advanced": False,
                    "checkpoint_skip_reason": "no_effective_scenario_change",
                    "built_count": 0,
                    "updated_count": 0,
                    "merged_count": 0,
                },
            },
            {
                "id": 3,
                "task_type": "refresh_persona",
                "status": "done",
                "updated_at": "2026-07-07 10:02:00",
                "payload": {
                    "l3_checkpoint_advanced": False,
                    "checkpoint_skip_reason": "persona_drift_needs_review",
                    "status": "needs_review",
                },
            },
        ]
    )

    assert summary["needs_attention"] is True
    assert summary["checkpoint_health"] == "no_business_advance"
    assert summary["primary_blocked_stage"] == "l1"
    assert summary["observed_stages"] == ["l1", "l2", "l3"]
    assert summary["skipped_stages"] == ["l1", "l2", "l3"]
    assert summary["advanced_stages"] == []
    assert summary["latest_by_stage"]["l1"]["checkpoint_status"] == "input_consumed_no_new_l1"
    assert summary["latest_by_stage"]["l1"]["input_checkpoint_advanced"] is True
    assert summary["latest_by_stage"]["l1"]["business_output_advanced"] is False
    assert summary["latest_by_stage"]["l2"]["checkpoint_status"] == "skipped"
    assert summary["latest_by_stage"]["l2"]["skip_reason"] == "no_effective_scenario_change"
    assert summary["latest_by_stage"]["l3"]["result_status"] == "needs_review"
    assert summary["outcomes_by_stage"]["l3"][0]["next_action"] == "review_persona_or_wait_for_stable_l2"
    assert any("L2 最近没有推进 checkpoint" in item for item in summary["next_actions"])


def test_build_pipeline_checkpoint_outcome_summary_marks_advanced_outputs():
    """有真实 L1/L2/L3 产出时，应明确显示 advanced 而不是误报需要恢复。"""
    summary = pipeline_module.build_pipeline_checkpoint_outcome_summary(
        [
            {
                "id": 10,
                "task_type": "extract_l1",
                "status": "done",
                "payload": {
                    "quality_metrics": {
                        "l1_quality_summary": {
                            "status": "inserted",
                            "inserted_count": 2,
                            "next_action": "continue_to_l2",
                        }
                    }
                },
            },
            {
                "id": 11,
                "task_type": "build_l2",
                "status": "done",
                "payload": {
                    "l2_checkpoint_advanced": True,
                    "built_count": 1,
                    "updated_count": 1,
                    "merged_count": 0,
                },
            },
            {
                "id": 12,
                "task_type": "refresh_persona",
                "status": "done",
                "payload": {
                    "l3_checkpoint_advanced": True,
                    "status": "done",
                    "persona_id": 99,
                },
            },
        ]
    )

    assert summary["needs_attention"] is False
    assert summary["checkpoint_health"] == "all_business_advanced"
    assert summary["primary_blocked_stage"] is None
    assert summary["advanced_stages"] == ["l1", "l2", "l3"]
    assert summary["skipped_stages"] == []
    assert summary["latest_by_stage"]["l1"]["checkpoint_status"] == "output_advanced"
    assert summary["latest_by_stage"]["l2"]["next_action"] == "continue_to_persona"
    assert summary["latest_by_stage"]["l3"]["persona_id"] == 99


def test_pipeline_checkpoint_outcome_summary_reports_partial_and_missing_history():
    """checkpoint 健康状态应能区分部分推进和完全没有历史。"""
    partial = pipeline_module.build_pipeline_checkpoint_outcome_summary(
        [
            {
                "id": 31,
                "task_type": "extract_l1",
                "status": "done",
                "payload": {
                    "quality_metrics": {
                        "l1_quality_summary": {
                            "status": "inserted",
                            "inserted_count": 1,
                            "next_action": "continue_l2_grouping",
                        }
                    }
                },
            },
            {
                "id": 32,
                "task_type": "build_l2",
                "status": "done",
                "payload": {
                    "l2_checkpoint_advanced": False,
                    "checkpoint_skip_reason": "no_effective_scenario_change",
                },
            },
        ]
    )
    missing = pipeline_module.build_pipeline_checkpoint_outcome_summary([])

    assert partial["checkpoint_health"] == "partial_business_advance"
    assert partial["advanced_stages"] == ["l1"]
    assert partial["skipped_stages"] == ["l2"]
    assert partial["primary_blocked_stage"] == "l2"
    assert missing["checkpoint_health"] == "no_checkpoint_history"
    assert missing["observed_stages"] == []
    assert missing["primary_blocked_stage"] is None
    assert missing["needs_attention"] is False


def test_should_schedule_idle_extract_respects_pending_and_timeout(monkeypatch):
    """只有存在 pending turn 且超过空闲阈值时，才应补发 L1。"""

    monkeypatch.setattr(
        pipeline_module,
        "get_settings",
        lambda: SimpleNamespace(PIPELINE_L1_IDLE_TIMEOUT_SECONDS=600),
    )
    now = datetime(2026, 7, 6, 12, 0, 0)
    idle_state = SimpleNamespace(pending_conversation_count=1, updated_at=now - timedelta(seconds=601))
    fresh_state = SimpleNamespace(pending_conversation_count=1, updated_at=now - timedelta(seconds=30))
    empty_state = SimpleNamespace(pending_conversation_count=0, updated_at=now - timedelta(seconds=999))

    assert pipeline_module.should_schedule_idle_extract(idle_state, now=now)
    assert not pipeline_module.should_schedule_idle_extract(fresh_state, now=now)
    assert not pipeline_module.should_schedule_idle_extract(empty_state, now=now)


@pytest.mark.asyncio
async def test_mark_capture_can_delay_l1_for_l15_boundary(monkeypatch):
    """L1.5 gate 触发时，只累计 pending turn，不自动清零并触发 L1。"""

    state = SimpleNamespace(
        conversation_count=0,
        pending_conversation_count=0,
        last_extract_at=None,
    )
    calls: list[str] = []

    async def fake_get_or_create_pipeline_state(*_args, **_kwargs):
        return state

    class FakeSession:
        async def commit(self):
            calls.append("commit")

        async def refresh(self, item):
            calls.append("refresh")
            assert item is state

    monkeypatch.setattr(pipeline_module, "get_or_create_pipeline_state", fake_get_or_create_pipeline_state)

    should_extract = await pipeline_module.mark_capture_and_check_extract(
        FakeSession(),
        user_id="u1",
        session_id="s1",
        allow_extract=False,
    )

    assert should_extract is False
    assert state.conversation_count == 1
    assert state.pending_conversation_count == 1
    assert state.last_extract_at is None
    assert calls == ["commit", "refresh"]


@pytest.mark.asyncio
async def test_should_schedule_l2_uses_lower_threshold_during_warmup(monkeypatch):
    """warmup 阶段用 warmup 阈值，稳定后仍按正常阈值。"""
    counts = iter([pipeline_module.WARMUP_L2_MEMORY_THRESHOLD, max(0, pipeline_module.L2_MEMORY_THRESHOLD - 1)])

    async def fake_count_memories_since(*_args, **_kwargs):
        return next(counts)

    monkeypatch.setattr(pipeline_module, "count_memories_since", fake_count_memories_since)
    last_l2_at = datetime.now()

    assert await pipeline_module.should_schedule_l2(
        object(),
        user_id="u1",
        session_id="s1",
        last_l2_at=last_l2_at,
        conversation_count=max(0, pipeline_module.PIPELINE_WARMUP_TURN_LIMIT - 1),
    )
    assert not await pipeline_module.should_schedule_l2(
        object(),
        user_id="u1",
        session_id="s1",
        last_l2_at=last_l2_at,
        conversation_count=pipeline_module.PIPELINE_WARMUP_TURN_LIMIT + 1,
    )
