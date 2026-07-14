"""记忆注入文本格式测试。"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.memo import persona as persona_module
from app.memo import scenario as scenario_module
from app.ops import persona_ops as persona_ops_module
from app.ops import scenario_ops as scenario_ops_module
from app.memo.prompting import build_memory_context
from app.memo.prompting import build_memory_tools_guide
from app.memo.prompting import build_model_input
from app.memo.prompting import build_persona_context
from app.memo.prompting import build_persona_refresh_messages
from app.memo.prompting import build_l2_scenario_messages
from app.memo.prompting import build_scenario_context
from app.memo.scenario import _parse_scenarios
from app.memo.scenario import _find_existing_scenario
from app.memo.scenario import _find_normalized_title_duplicate
from app.memo.scenario import _find_pre_build_merge_recommendation
from app.memo.scenario import _find_scene_hint_duplicate
from app.memo.scenario import _scenario_action_record
from app.memo.scenario import _resolve_scenario_build_status
from app.memo.scenario import _summarize_scenario_action_records
from app.memo.scenario import _build_l2_quality_summary
from app.memo.scenario import build_l2_evolution_summary
from app.memo.scenario import build_l2_governance_summary
from app.memo.scenario import build_scene_hint_group_snapshot
from app.memo.scenario import build_scene_hint_quality_summary
from app.memo.scenario import build_scenario_inflation_diagnostics
from app.memo.scenario import read_scene_workspace_snapshot
from app.memo.scenario import write_scenario_snapshot
from app.memo.scenario import write_scenario_index_projection
from app.memo.scenario import write_scenario_markdown_projection
from app.memo.persona import write_persona_markdown_projection
from app.memo.persona import write_persona_snapshot
from app.memo.persona import build_persona_drift_metrics
from app.memo.persona import refresh_persona_for_user
from app.ops.persona_ops import accept_persona_review_from_snapshot
from app.ops.persona_ops import build_persona_status_report
from app.ops.persona_ops import list_persona_review_snapshots
from app.ops.persona_ops import reject_persona_review_snapshot
from app.ops.persona_ops import rollback_persona_from_snapshot
from app.ops.scenario_ops import rollback_scenario_from_snapshot


def test_build_memory_context_returns_empty_when_no_memory():
    """无召回结果时不应该生成空标题块。"""
    assert build_memory_context([]) == ""


def test_build_memory_context_formats_fixed_block():
    """有召回结果时应输出稳定的固定文本块。"""
    memories = [
        SimpleNamespace(content="用户偏好先做本地模块。"),
        SimpleNamespace(content="项目保留 MySQL 和 Redis。"),
    ]
    context = build_memory_context(memories)
    assert context.startswith("[相关长期记忆]")
    assert "- 用户偏好先做本地模块。" in context
    assert "- 项目保留 MySQL 和 Redis。" in context


def test_build_memory_context_limits_items_to_three():
    """注入层默认最多保留 3 条 L1，避免重复堆叠。"""
    memories = [
        SimpleNamespace(content="1"),
        SimpleNamespace(content="2"),
        SimpleNamespace(content="3"),
        SimpleNamespace(content="4"),
    ]
    context = build_memory_context(memories)
    assert "- 1" in context
    assert "- 2" in context
    assert "- 3" in context
    assert "- 4" not in context


def test_build_model_input_contains_layered_sections():
    """最终模型输入应按 persona、scenario、memory、user_input 顺序拼接。"""
    result = build_model_input(
        "请总结我的偏好",
        persona_context=build_persona_context("偏好中文注释。"),
        scenario_context=build_scenario_context([SimpleNamespace(title="协作风格", summary="偏好简洁说明。")]),
        memory_context=build_memory_context([SimpleNamespace(content="项目保留 MySQL 和 Redis。")]),
        include_memory_tools_guide=True,
    )
    assert "[稳定用户画像]" in result
    assert "[相关场景]" in result
    assert "[相关长期记忆]" in result
    assert "[记忆工具使用指南]" in result
    assert "memo_memory_search" in result
    assert result.endswith("请总结我的偏好")


def test_build_memory_tools_guide_names_drilldown_tools():
    """工具指南要明确告诉模型何时下钻 memory、conversation 和 trace。"""
    guide = build_memory_tools_guide()

    assert "memo_memory_search" in guide
    assert "memo_conversation_search" in guide
    assert "memo_trace_search" in guide
    assert "证据补充" in guide


def test_build_model_input_can_disable_memory_tools_guide():
    """少数纯文本测试或外部宿主不想注入工具说明时，可以关闭指南。"""
    result = build_model_input(
        "只回答问题",
        persona_context="",
        scenario_context="",
        memory_context="",
        include_memory_tools_guide=False,
    )

    assert "[记忆工具使用指南]" not in result
    assert result == "[当前用户输入]\n只回答问题"


def test_l2_prompt_includes_existing_scenarios_and_scene_hint():
    """L2 prompt 应让模型看见已有场景和 L1 的 scene_hint，才能做 update/merge。"""
    messages = build_l2_scenario_messages(
        user_id="u1",
        session_id="s1",
        existing_scenarios=[
            SimpleNamespace(id=7, title="中文协作偏好", summary="用户偏好中文注释。", scenario_type="preference", heat=2, evidence_count=3)
        ],
        max_scene_blocks=15,
        memories=[
            SimpleNamespace(id=11, memory_type="preference", priority=88, scene_hint="中文协作与简洁表达偏好", content="用户偏好解释简洁。"),
            SimpleNamespace(id=12, memory_type="preference", priority=82, scene_hint="中文协作与简洁表达偏好", content="用户偏好中文注释。"),
            SimpleNamespace(id=13, memory_type="constraint", priority=90, scene_hint="项目存储方案约束", content="memo 项目保留 MySQL。"),
        ],
    )
    prompt = messages[-1]["content"]
    assert "[existing_scenarios]" in prompt
    assert "[scenario_id=7]" in prompt
    assert "max_scene_blocks=15" in prompt
    assert "必须优先 update/merge" in prompt
    assert "[scene_hint_groups]" in prompt
    assert "[scene_hint=中文协作与简洁表达偏好] [memory_ids=[11, 12]]" in prompt
    assert "[scene_hint=项目存储方案约束] [memory_ids=[13]]" in prompt
    assert "[scene_hint=中文协作与简洁表达偏好]" in prompt


def test_l2_prompt_includes_scene_workspace_snapshot():
    """L2 prompt 应包含 scene_blocks 工作区，促使模型优先 update/merge。"""
    messages = build_l2_scenario_messages(
        user_id="u1",
        session_id="s1",
        memories=[
            SimpleNamespace(id=11, memory_type="preference", priority=88, scene_hint="中文协作偏好", content="用户偏好中文注释。"),
            SimpleNamespace(id=12, memory_type="preference", priority=86, scene_hint="中文协作偏好", content="用户偏好解释简洁。"),
        ],
        scene_workspace={
            "scene_index": {"active_count": 1, "scenario_ids": [7]},
            "scenario_blocks": [
                {
                    "relative_path": "scenario_blocks/u1/7-中文协作偏好.md",
                    "scenario_id": 7,
                    "title": "中文协作偏好",
                    "preview": "# 中文协作偏好\n用户偏好中文注释和简洁解释。",
                }
            ],
        },
    )

    prompt = messages[-1]["content"]

    assert "[scene_workspace]" in prompt
    assert "[scene_index]" in prompt
    assert "'active_count': 1" in prompt
    assert "scenario_blocks/u1/7-中文协作偏好.md" in prompt
    assert "# 中文协作偏好" in prompt


def test_l2_prompt_highlights_recommended_merge_groups():
    """scene_index 给出合并建议时，L2 prompt 应单独强调 merge，而不是继续 create。"""
    messages = build_l2_scenario_messages(
        user_id="u1",
        session_id="s1",
        memories=[
            SimpleNamespace(id=11, memory_type="preference", priority=88, scene_hint="中文协作偏好", content="用户偏好中文注释。"),
            SimpleNamespace(id=12, memory_type="preference", priority=86, scene_hint="中文协作偏好", content="用户偏好解释简洁。"),
        ],
        scene_workspace={
            "scene_index": {
                "active_count": 2,
                "governance": {
                    "recommended_merge_groups": [
                        {
                            "primary_scenario_id": 7,
                            "absorb_scenario_ids": [8],
                            "reason": "normalized_title_duplicate",
                            "titles": ["中文协作偏好", "中文协作"],
                        }
                    ]
                },
            },
            "scenario_blocks": [],
        },
    )

    prompt = messages[-1]["content"]

    assert "[recommended_merge_groups]" in prompt
    assert "'primary_scenario_id': 7" in prompt
    assert "'absorb_scenario_ids': [8]" in prompt
    assert "必须优先输出 action=merge" in prompt
    assert "merge_scenario_ids" in prompt


def test_l2_parser_accepts_create_update_merge_actions():
    """L2 parser 应能接受 create/update/merge 三类场景演化动作。"""
    raw = """
[
  {"action":"create","title":"项目存储约束","summary":"memo 项目保留 MySQL 和 Redis。","source_memory_ids":[1,2],"scenario_type":"project_constraint"},
  {"action":"update","scenario_id":7,"title":"中文协作偏好","summary":"用户偏好中文注释和简洁解释。","source_memory_ids":[3,4],"scenario_type":"preference"},
  {"action":"merge","merge_scenario_ids":[7,8],"title":"中文协作偏好","summary":"合并重复中文协作场景。","source_memory_ids":[3,4,5],"scenario_type":"preference"}
]
"""
    parsed = _parse_scenarios(raw)
    assert [item.action for item in parsed] == ["create", "update", "merge"]
    assert parsed[1].scenario_id == 7
    assert parsed[2].merge_scenario_ids == [7, 8]


def test_l2_parser_accepts_recommended_merge_group_fields():
    """L2 parser 应兼容 scene_index 推荐合并组的 primary/absorb 字段。

    L2 prompt 会把 recommended_merge_groups 暴露给模型。模型可能直接输出
    primary_scenario_id / absorb_scenario_ids，而不是手动转换成旧协议的
    merge_scenario_ids。这里在 parser 层归一，保证合并建议不会丢。
    """
    raw = """
[
  {
    "action": "merge",
    "primary_scenario_id": 7,
    "absorb_scenario_ids": [8, 9],
    "title": "中文协作偏好",
    "summary": "合并中文注释与简洁解释相关场景。",
    "source_memory_ids": [1, 2, 3],
    "scenario_type": "preference"
  }
]
"""
    parsed = _parse_scenarios(raw)

    assert len(parsed) == 1
    assert parsed[0].action == "merge"
    assert parsed[0].scenario_id == 7
    assert parsed[0].merge_scenario_ids == [7, 8, 9]


def test_build_scene_hint_group_snapshot_explains_l2_input_groups():
    """L2 质量指标应记录本次按 scene_hint 看到的候选场景簇。"""
    memories = [
        SimpleNamespace(id=1, memory_type="preference", priority=80, scene_hint="中文协作偏好"),
        SimpleNamespace(id=2, memory_type="constraint", priority=95, scene_hint="项目存储约束"),
        SimpleNamespace(id=3, memory_type="preference", priority=88, scene_hint="中文协作偏好"),
        SimpleNamespace(id=4, memory_type="fact", priority=60, scene_hint=None),
    ]

    groups = build_scene_hint_group_snapshot(memories)

    assert groups[0]["scene_hint"] == "中文协作偏好"
    assert groups[0]["memory_ids"] == [1, 3]
    assert groups[0]["memory_count"] == 2
    assert groups[0]["max_priority"] == 88
    assert groups[0]["memory_types"] == ["preference"]
    assert any(group["scene_hint"] == "未分组" and group["memory_ids"] == [4] for group in groups)


def test_build_scene_hint_quality_summary_reports_l2_readiness():
    """L2 应正式报告 scene_hint 覆盖率，避免只在 Demo 里临时猜测分组质量。"""
    groups = [
        {"scene_hint": "中文协作偏好", "memory_ids": [1, 2], "memory_count": 2, "max_priority": 90},
        {"scene_hint": "项目存储约束", "memory_ids": [3], "memory_count": 1, "max_priority": 88},
        {"scene_hint": "未分组", "memory_ids": [4], "memory_count": 1, "max_priority": 60},
    ]

    summary = build_scene_hint_quality_summary(groups, source_memory_count=4)

    assert summary["status"] == "partial"
    assert summary["next_action"] == "improve_l1_scene_hint_coverage"
    assert summary["scene_hint_group_count"] == 3
    assert summary["grouped_memory_count"] == 3
    assert summary["ungrouped_memory_count"] == 1
    assert summary["ungrouped_scene_hint_count"] == 1
    assert summary["multi_memory_group_count"] == 1
    assert summary["scene_hint_coverage_rate"] == 0.75
    assert summary["l2_ready"] is False

    ready = build_scene_hint_quality_summary(groups[:2], source_memory_count=3)

    assert ready["status"] == "ready"
    assert ready["next_action"] == "build_l2_from_scene_hint_groups"
    assert ready["l2_ready"] is True


def test_read_scene_workspace_snapshot_reads_index_and_blocks(monkeypatch, tmp_path):
    """L2 构建前应能读取现有 scene_index 和 Markdown 场景块。"""
    monkeypatch.setattr(scenario_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    scene_dir = tmp_path / "scenario_blocks" / "u1"
    scene_dir.mkdir(parents=True)
    (scene_dir / "scene_index.json").write_text(json.dumps({"active_count": 1, "scenario_ids": [7]}), encoding="utf-8")
    (scene_dir / "7-中文协作偏好.md").write_text("# 中文协作偏好\n用户偏好中文注释。", encoding="utf-8")

    snapshot = read_scene_workspace_snapshot("u1")

    assert snapshot["scene_index_exists"] is True
    assert snapshot["scene_index"]["active_count"] == 1
    assert snapshot["scenario_blocks"][0]["scenario_id"] == 7
    assert snapshot["scenario_blocks"][0]["relative_path"] == "scenario_blocks/u1/7-中文协作偏好.md"
    assert "用户偏好中文注释" in snapshot["scenario_blocks"][0]["preview"]


def test_build_scenario_inflation_diagnostics_finds_fragmented_scenes():
    """L2 诊断应发现重复标题和低证据场景，避免 scene_blocks 越建越碎。"""
    scenarios = [
        SimpleNamespace(id=1, title="中文协作偏好", status="active", scenario_type="preference", evidence_count=1, heat=1, last_touched_at=None),
        SimpleNamespace(id=2, title="中文协作", status="active", scenario_type="preference", evidence_count=3, heat=2, last_touched_at="2026-07-06"),
        SimpleNamespace(id=3, title="项目存储约束", status="active", scenario_type="constraint", evidence_count=1, heat=1, last_touched_at="2026-07-06"),
        SimpleNamespace(id=4, title="旧场景", status="merged", scenario_type="general", evidence_count=5, heat=1, last_touched_at="2026-07-06"),
    ]

    diagnostics = build_scenario_inflation_diagnostics(scenarios, max_active_scenarios=4)

    assert diagnostics["needs_attention"] is True
    assert diagnostics["active_count"] == 3
    assert diagnostics["merged_count"] == 1
    assert diagnostics["low_evidence_count"] == 2
    assert diagnostics["missing_last_touched_count"] == 1
    assert diagnostics["duplicate_title_group_count"] == 1
    assert diagnostics["duplicate_topic_group_count"] == 1
    assert diagnostics["duplicate_title_groups"][0]["scenario_ids"] == [1, 2]
    assert diagnostics["duplicate_topic_groups"][0]["topics"] == ["zh_comments"]
    assert any("merge" in item for item in diagnostics["next_actions"])


def test_build_scenario_inflation_diagnostics_recommends_merge_for_topic_overlap():
    """标题不近似但主题相同的 L2，也应进入 recommended_merge_groups。"""
    scenarios = [
        SimpleNamespace(
            id=10,
            title="中文交流方式",
            summary="用户偏好用中文沟通。",
            status="active",
            scenario_type="preference",
            evidence_count=2,
            heat=1,
            last_touched_at="2026-07-06",
        ),
        SimpleNamespace(
            id=11,
            title="中文说明规范",
            summary="用户希望解释和说明使用中文。",
            status="active",
            scenario_type="preference",
            evidence_count=4,
            heat=3,
            last_touched_at="2026-07-06",
        ),
    ]

    diagnostics = build_scenario_inflation_diagnostics(scenarios)

    assert diagnostics["duplicate_title_group_count"] == 0
    assert diagnostics["duplicate_topic_group_count"] == 1
    assert diagnostics["duplicate_topic_groups"][0]["topics"] == ["zh_comments"]
    assert diagnostics["recommended_merge_groups"] == [
        {
            "primary_scenario_id": 11,
            "absorb_scenario_ids": [10],
            "reason": "topic_overlap_duplicate",
            "titles": ["中文交流方式", "中文说明规范"],
            "topics": ["zh_comments"],
        }
    ]
    assert any("同主题不同标题" in item for item in diagnostics["next_actions"])


def test_find_normalized_title_duplicate_turns_near_create_into_update_candidate():
    """模型想 create 近似标题时，应先命中已有 active 场景，减少 L2 碎片。"""
    existing = [
        SimpleNamespace(id=7, title="中文协作偏好", status="active"),
        SimpleNamespace(id=8, title="旧项目约束", status="merged"),
    ]
    item = scenario_module.ScenarioPayload(
        action="create",
        title="中文协作",
        summary="用户偏好中文注释和简洁解释。",
        source_memory_ids=[1, 2],
        scenario_type="preference",
    )

    matched = _find_normalized_title_duplicate(existing, item)

    assert matched.id == 7


def test_find_scene_hint_duplicate_turns_new_title_into_existing_scene():
    """同一 scene_hint 已有 active 场景时，即使标题变了也不应继续 create。"""
    existing = [
        SimpleNamespace(
            id=7,
            title="中文协作与简洁表达偏好",
            summary="用户偏好中文注释和简洁解释。",
            scenario_type="preference",
            status="active",
        ),
        SimpleNamespace(id=8, title="项目存储方案约束", summary="memo 保留 MySQL。", scenario_type="project_constraint", status="active"),
    ]
    memories = {
        1: SimpleNamespace(id=1, scene_hint="中文协作与简洁表达偏好"),
        2: SimpleNamespace(id=2, scene_hint="中文协作与简洁表达偏好"),
    }
    item = scenario_module.ScenarioPayload(
        action="create",
        title="协作说明风格",
        summary="用户希望后续说明保持中文且简洁。",
        source_memory_ids=[1, 2],
        scenario_type="preference",
    )

    matched = _find_scene_hint_duplicate(existing, item, memories)

    assert matched.id == 7


def test_find_scene_hint_duplicate_uses_topic_overlap_when_words_change():
    """scene_hint 换成近义表达时，也应命中已有 scene block，减少 L2 碎片。"""
    existing = [
        SimpleNamespace(
            id=7,
            title="中文协作与简洁表达偏好",
            summary="用户偏好中文协作，说明风格保持简洁直接。",
            scenario_type="preference",
            status="active",
        )
    ]
    memories = {
        1: SimpleNamespace(id=1, scene_hint="中文注释与简洁回答偏好"),
        2: SimpleNamespace(id=2, scene_hint="中文注释与简洁回答偏好"),
    }
    item = scenario_module.ScenarioPayload(
        action="create",
        title="代码说明习惯",
        summary="用户希望代码注释优先中文，回答不要冗长。",
        source_memory_ids=[1, 2],
        scenario_type="preference",
    )

    matched = _find_scene_hint_duplicate(existing, item, memories)

    assert matched.id == 7


@pytest.mark.asyncio
async def test_find_existing_scenario_reports_scene_hint_duplicate(monkeypatch):
    """L2 主匹配链应把 scene_hint 重复作为可解释的 update 原因。"""
    existing = [
        SimpleNamespace(
            id=7,
            user_id="u1",
            title="中文协作与简洁表达偏好",
            summary="用户偏好中文注释和简洁解释。",
            scenario_type="preference",
            status="active",
        )
    ]
    memories = {
        1: SimpleNamespace(id=1, scene_hint="中文协作与简洁表达偏好"),
        2: SimpleNamespace(id=2, scene_hint="中文协作与简洁表达偏好"),
    }
    item = scenario_module.ScenarioPayload(
        action="create",
        title="协作说明风格",
        summary="用户希望后续说明保持中文且简洁。",
        source_memory_ids=[1, 2],
        scenario_type="preference",
    )

    async def fake_find_duplicate_scenario(*args, **kwargs):
        return None

    monkeypatch.setattr(scenario_module, "find_duplicate_scenario", fake_find_duplicate_scenario)

    matched, reason = await _find_existing_scenario(
        object(),
        user_id="u1",
        item=item,
        existing_scenarios=existing,
        memory_by_id=memories,
    )

    assert matched.id == 7
    assert reason == "scene_hint_duplicate"


def test_scenario_action_records_explain_model_override():
    """L2 操作记录应说明模型动作、系统实际动作和纠偏原因。"""
    item = scenario_module.ScenarioPayload(
        action="create",
        title="中文协作",
        summary="用户偏好中文注释和简洁解释。",
        source_memory_ids=[1, 2],
        scenario_type="preference",
    )

    record = _scenario_action_record(
        item,
        effective_action="update",
        reason="normalized_title_duplicate",
        target_scenario_id=7,
    )
    summary = _summarize_scenario_action_records([record])

    assert record["model_action"] == "create"
    assert record["effective_action"] == "update"
    assert record["reason"] == "normalized_title_duplicate"
    assert record["target_scenario_id"] == 7
    assert record["system_overrode_model_action"] is True
    assert summary["by_model_action"]["create"] == 1
    assert summary["by_effective_action"]["update"] == 1
    assert summary["by_reason"]["normalized_title_duplicate"] == 1
    assert summary["system_override_count"] == 1
    assert summary["create_pressure_count"] == 1
    assert summary["prevented_duplicate_create_count"] == 1
    assert summary["create_to_update_or_merge_rate"] == 1.0
    assert "scene_hint_duplicate" in summary["duplicate_prevention_reasons"]


def test_l2_quality_summary_reports_duplicate_prevention():
    """L2 质量摘要应直接说明重复 create 已被系统拦截。"""
    item = scenario_module.ScenarioPayload(
        action="create",
        title="中文协作",
        summary="用户偏好中文注释和简洁解释。",
        source_memory_ids=[1, 2],
        scenario_type="preference",
    )
    records = [
        _scenario_action_record(
            item,
            effective_action="update",
            reason="scene_hint_duplicate",
            target_scenario_id=7,
        )
    ]
    action_summary = _summarize_scenario_action_records(records)
    summary = _build_l2_quality_summary(
        build_status="no_effective_changes",
        parsed_count=1,
        accepted_count=1,
        built_count=0,
        updated_count=0,
        merged_count=0,
        rejected_single_source_count=0,
        rejected_no_evidence_count=0,
        skipped_create_limit_count=0,
        skipped_non_create_count=0,
        action_summary=action_summary,
    )

    assert summary["status"] == "deduped"
    assert summary["next_action"] == "no_new_scene_needed"
    assert summary["system_override_count"] == 1
    assert summary["prevented_duplicate_create_count"] == 1
    assert summary["create_to_update_or_merge_rate"] == 1.0


def test_l2_quality_summary_reports_effective_scene_evolution():
    """L2 有真实 create/update/merge 时，应提示继续刷新 persona。"""
    summary = _build_l2_quality_summary(
        build_status="done",
        parsed_count=2,
        accepted_count=2,
        built_count=1,
        updated_count=1,
        merged_count=0,
        rejected_single_source_count=0,
        rejected_no_evidence_count=0,
        skipped_create_limit_count=0,
        skipped_non_create_count=0,
        action_summary={
            "system_override_count": 0,
            "prevented_duplicate_create_count": 0,
            "create_pressure_count": 1,
            "create_to_update_or_merge_rate": 0.0,
        },
    )

    assert summary["status"] == "evolved"
    assert summary["next_action"] == "continue_persona_refresh"
    assert summary["effective_change_count"] == 2
    assert summary["built_count"] == 1
    assert summary["updated_count"] == 1


def test_l2_evolution_summary_reports_tencent_style_scene_block_readiness():
    """L2 演化摘要应把 scene_hint、snapshot、投影和重复拦截收成主功能状态。"""
    item = scenario_module.ScenarioPayload(
        action="create",
        title="中文协作",
        summary="用户偏好中文注释和简洁解释。",
        source_memory_ids=[1, 2],
        scenario_type="preference",
    )
    record = _scenario_action_record(
        item,
        effective_action="update",
        reason="scene_hint_duplicate",
        target_scenario_id=7,
        snapshot_path="/tmp/memo/snapshots/scenarios/u1/before-update.json",
    )
    action_summary = _summarize_scenario_action_records([record])
    l2_quality_summary = _build_l2_quality_summary(
        build_status="done",
        parsed_count=1,
        accepted_count=1,
        built_count=0,
        updated_count=1,
        merged_count=0,
        rejected_single_source_count=0,
        rejected_no_evidence_count=0,
        skipped_create_limit_count=0,
        skipped_non_create_count=0,
        action_summary=action_summary,
    )

    summary = build_l2_evolution_summary(
        l2_quality_summary=l2_quality_summary,
        action_records=[record],
        scene_hint_quality_summary={"status": "ready", "l2_ready": True},
        scene_workspace_summary={"scene_index_exists": True, "scenario_block_count": 3},
        projection_written=True,
    )

    assert summary["status"] == "evolved"
    assert summary["next_action"] == "refresh_persona_from_l2_scene_blocks"
    assert summary["tencent_l2_ready"] is True
    assert summary["scene_hint_ready"] is True
    assert summary["has_update_or_merge"] is True
    assert summary["snapshot_ready"] is True
    assert summary["snapshot_record_count"] == 1
    assert summary["duplicate_prevention_count"] == 1
    assert summary["checklist"]["white_box_projection_written"] is True
    assert summary["checklist"]["duplicate_create_guard_active"] is True


def test_l2_governance_summary_prioritizes_recommended_merge_groups():
    """L2 治理摘要应把 scene_index 的推荐合并组提升成主链状态。"""
    summary = build_l2_governance_summary(
        pre_build_governance={
            "recommended_merge_groups": [
                {
                    "primary_scenario_id": 7,
                    "absorb_scenario_ids": [8],
                    "reason": "normalized_title_duplicate",
                    "titles": ["中文协作偏好", "中文协作"],
                }
            ]
        },
        action_summary={
            "create_pressure_count": 2,
            "prevented_duplicate_create_count": 1,
            "system_override_count": 1,
            "create_to_update_or_merge_rate": 0.5,
            "create_pressure_records": [
                {
                    "title": "中文协作",
                    "effective_action": "merge",
                    "reason": "pre_build_normalized_title_duplicate",
                    "target_scenario_id": 7,
                    "absorbed_scenario_ids": [8],
                    "source_memory_ids": [1, 2],
                }
            ],
            "duplicate_prevention_records": [
                {
                    "title": "中文协作",
                    "effective_action": "merge",
                    "reason": "pre_build_normalized_title_duplicate",
                    "target_scenario_id": 7,
                    "absorbed_scenario_ids": [8],
                    "source_memory_ids": [1, 2],
                }
            ],
        },
        l2_evolution_summary={"has_update_or_merge": True},
    )

    assert summary["status"] == "merge_recommended"
    assert summary["next_action"] == "merge_recommended_scene_blocks_before_more_create"
    assert summary["recommended_merge_group_count"] == 1
    assert summary["needs_merge"] is True
    assert summary["needs_attention"] is True
    assert summary["create_pressure_count"] == 2
    assert summary["prevented_duplicate_create_count"] == 1
    assert summary["create_pressure_records"][0]["title"] == "中文协作"
    assert summary["duplicate_prevention_records"][0]["target_scenario_id"] == 7
    assert summary["duplicate_prevention_records"][0]["absorbed_scenario_ids"] == [8]


def test_find_pre_build_merge_recommendation_blocks_same_topic_create():
    """已有重复场景组时，同主题 create 应被转向推荐 merge。"""
    item = scenario_module.ScenarioPayload(
        action="create",
        title="中文注释协作方式",
        summary="用户希望代码注释优先中文，解释保持简洁。",
        source_memory_ids=[10, 11],
        scenario_type="preference",
    )

    group = _find_pre_build_merge_recommendation(
        {
            "recommended_merge_groups": [
                {
                    "primary_scenario_id": 7,
                    "absorb_scenario_ids": [8],
                    "reason": "topic_overlap_duplicate",
                    "titles": ["中文交流方式", "中文说明规范"],
                    "topics": ["zh_comments"],
                }
            ]
        },
        item,
    )

    assert group is not None
    assert group["primary_scenario_id"] == 7
    assert group["absorb_scenario_ids"] == [8]
    assert group["reason"] == "topic_overlap_duplicate"


def test_action_summary_counts_pre_build_duplicate_prevention():
    """pre_build 治理把 create 转成 merge 时，也应算作重复 create 拦截。"""
    item = scenario_module.ScenarioPayload(
        action="create",
        title="中文协作偏好",
        summary="用户偏好中文注释和简洁解释。",
        source_memory_ids=[1, 2],
        scenario_type="preference",
    )
    record = _scenario_action_record(
        item,
        effective_action="merge",
        reason="pre_build_topic_overlap_duplicate",
        target_scenario_id=7,
        absorbed_scenario_ids=[8],
    )

    summary = _summarize_scenario_action_records([record])

    assert summary["create_pressure_count"] == 1
    assert summary["prevented_duplicate_create_count"] == 1
    assert summary["by_effective_action"]["merge"] == 1
    assert summary["create_pressure_records"] == [
        {
            "title": "中文协作偏好",
            "effective_action": "merge",
            "reason": "pre_build_topic_overlap_duplicate",
            "target_scenario_id": 7,
            "absorbed_scenario_ids": [8],
            "source_memory_ids": [1, 2],
        }
    ]
    assert summary["duplicate_prevention_records"] == summary["create_pressure_records"]


def test_scenario_action_record_keeps_merge_before_after_state():
    """merge 审计记录应保留合并前后的摘要和证据，避免 scene block 变黑盒。"""
    item = scenario_module.ScenarioPayload(
        action="merge",
        title="中文协作",
        summary="用户偏好中文注释和简洁解释。",
        source_memory_ids=[1, 2, 3],
        scenario_type="preference",
        merge_scenario_ids=[7, 8],
    )

    record = _scenario_action_record(
        item,
        effective_action="merge",
        reason="merge_primary_scenario_id",
        target_scenario_id=7,
        absorbed_scenario_ids=[8],
        target_before={"scenario_id": 7, "title": "中文注释偏好", "summary": "用户偏好中文注释。", "source_memory_ids": [1]},
        target_after={"scenario_id": 7, "title": "中文协作", "summary": "用户偏好中文注释和简洁解释。", "source_memory_ids": [1, 2, 3]},
        absorbed_scenarios=[
            {"scenario_id": 8, "title": "简洁解释偏好", "summary": "用户偏好解释简洁。", "source_memory_ids": [2]},
        ],
    )

    assert record["target_before"]["source_memory_ids"] == [1]
    assert record["target_after"]["source_memory_ids"] == [1, 2, 3]
    assert record["absorbed_scenarios"][0]["summary"] == "用户偏好解释简洁。"
    assert record["target_source_memory_ids_before"] == [1]
    assert record["absorbed_source_memory_ids"] == [2]
    assert record["combined_source_memory_ids_after_merge"] == [1, 2, 3]


def test_resolve_scenario_build_status_reports_no_effective_changes():
    """L2 候选被上限等护栏全部跳过时，不应伪装成普通 done。"""
    item = scenario_module.ScenarioPayload(
        action="create",
        title="第十六个重复场景",
        summary="这个场景因为数量上限被跳过。",
        source_memory_ids=[1, 2],
        scenario_type="general",
    )
    records = [_scenario_action_record(item, effective_action="skipped", reason="active_scenario_limit")]

    status = _resolve_scenario_build_status(
        parsed_count=1,
        accepted_count=1,
        built_count=0,
        updated_count=0,
        merged_count=0,
        action_records=records,
    )

    assert status == "no_effective_changes"


def test_resolve_scenario_build_status_reports_rejected_candidates():
    """L2 候选全部被证据规则拒绝时，应返回明确诊断状态。"""
    item = scenario_module.ScenarioPayload(
        action="create",
        title="临时任务步骤",
        summary="只有一次性任务步骤，不应成为长期场景。",
        source_memory_ids=[1, 2],
        scenario_type="general",
    )
    records = [_scenario_action_record(item, effective_action="rejected", reason="no_scene_evidence")]

    status = _resolve_scenario_build_status(
        parsed_count=1,
        accepted_count=0,
        built_count=0,
        updated_count=0,
        merged_count=0,
        action_records=records,
    )

    assert status == "no_accepted_scenarios"


def test_scenario_snapshot_keeps_old_state_before_update(monkeypatch, tmp_path):
    """L2 更新前应把旧场景状态写入 snapshot，方便坏输出后人工回滚。"""
    monkeypatch.setattr(scenario_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    scenario = SimpleNamespace(
        id=7,
        user_id="u1",
        session_id="s1",
        title="旧协作偏好",
        summary="旧摘要",
        source_memory_ids=[1, 2],
        scenario_type="preference",
        heat=3,
        evidence_count=2,
        status="active",
        embedding_status="done",
        created_at=None,
        updated_at=None,
        last_touched_at=None,
    )

    path = write_scenario_snapshot(scenario, reason="before_update", payload={"new_title": "新标题"})
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert path.exists()
    assert payload["before"]["title"] == "旧协作偏好"
    assert payload["before"]["source_memory_ids"] == [1, 2]
    assert payload["payload"]["new_title"] == "新标题"


def test_scenario_index_projection_lists_active_scenes(monkeypatch, tmp_path):
    """L2 应生成 scene_index.json，方便像 Tencent 一样导航所有场景块。"""
    monkeypatch.setattr(scenario_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    scenarios = [
        SimpleNamespace(
            id=1,
            user_id="u1",
            session_id="s1",
            title="低热度场景",
            scenario_type="general",
            heat=1,
            evidence_count=2,
            source_memory_ids=[1, 2],
            status="active",
            last_touched_at=None,
            updated_at=None,
        ),
        SimpleNamespace(
            id=2,
            user_id="u1",
            session_id="s1",
            title="高热度场景",
            scenario_type="preference",
            heat=5,
            evidence_count=4,
            source_memory_ids=[3, 4, 5, 6],
            status="active",
            last_touched_at=None,
            updated_at=None,
        ),
        SimpleNamespace(
            id=3,
            user_id="u1",
            session_id="s1",
            title="高热度主题",
            scenario_type="preference",
            heat=2,
            evidence_count=1,
            source_memory_ids=[7],
            status="active",
            last_touched_at=None,
            updated_at=None,
        ),
    ]

    path = write_scenario_index_projection(
        "u1",
        scenarios,
        operation_records_by_scenario={
            2: [
                {"id": 10, "model_action": "create", "effective_action": "create", "reason": "new_scene_created"},
                {
                    "id": 11,
                    "model_action": "create",
                    "effective_action": "update",
                    "reason": "scene_hint_duplicate",
                    "snapshot_path": "/tmp/memo/snapshots/scenarios/u1/before-update.json",
                    "absorbed_snapshot_paths": ["/tmp/memo/snapshots/scenarios/u1/before-merge-3.json"],
                },
            ]
        },
    )
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert path.name == "scene_index.json"
    assert payload["active_count"] == 3
    assert payload["scenarios"][0]["title"] == "高热度场景"
    assert payload["scenarios"][0]["markdown_path"].endswith("2-高热度场景.md")
    assert payload["scenarios"][0]["operation_count"] == 2
    assert payload["scenarios"][0]["last_operation"]["effective_action"] == "update"
    assert payload["scenarios"][0]["last_operation"]["reason"] == "scene_hint_duplicate"
    assert payload["scenarios"][0]["last_operation"]["snapshot_path"] == "/tmp/memo/snapshots/scenarios/u1/before-update.json"
    assert payload["scenarios"][0]["last_operation"]["absorbed_snapshot_paths"] == ["/tmp/memo/snapshots/scenarios/u1/before-merge-3.json"]
    assert payload["navigation"]["top_scenarios"][0]["scenario_id"] == 2
    assert payload["navigation"]["top_scenarios"][0]["last_operation"]["effective_action"] == "update"
    assert payload["navigation"]["top_scenarios"][0]["last_operation"]["snapshot_path"].endswith("before-update.json")
    assert payload["navigation"]["by_type"]["preference"][0]["title"] == "高热度场景"
    assert payload["navigation"]["drilldown_order"] == [2, 3, 1]
    assert "[2] 高热度场景" in payload["navigation"]["context_block"]
    assert "last=update" in payload["navigation"]["context_block"]
    assert payload["governance"]["active_count"] == 3
    assert payload["governance"]["missing_last_touched_count"] == 3
    assert payload["governance"]["duplicate_title_group_count"] == 1
    assert payload["governance"]["recommended_merge_groups"] == [
        {
            "primary_scenario_id": 2,
            "absorb_scenario_ids": [3],
            "reason": "normalized_title_duplicate",
            "titles": ["高热度场景", "高热度主题"],
        }
    ]
    assert any("recommended_merge_groups" in item for item in payload["navigation"]["next_actions"])
    assert any("last_touched_at" in item for item in payload["navigation"]["next_actions"])


@pytest.mark.asyncio
async def test_scenario_index_projection_with_history_groups_recent_operations(monkeypatch, tmp_path):
    """scene_index 应能汇总 scenario_operations，先给人一个演化导航视图。"""
    monkeypatch.setattr(scenario_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    scenarios = [
        SimpleNamespace(
            id=7,
            user_id="u1",
            session_id="s1",
            title="中文协作偏好",
            scenario_type="preference",
            heat=3,
            evidence_count=2,
            source_memory_ids=[1, 2],
            status="active",
            last_touched_at=None,
            updated_at=None,
        )
    ]

    async def fake_list_scenario_operations(session, *, user_id, scenario_id, limit):
        assert user_id == "u1"
        assert scenario_id is None
        assert limit == 100
        return [
            SimpleNamespace(
                id=2,
                target_scenario_id=7,
                model_action="create",
                effective_action="update",
                reason="scene_hint_duplicate",
                created_at=None,
                operation_payload={"snapshot_path": "/tmp/memo/snapshots/scenarios/u1/orm-before-update.json"},
            ),
            SimpleNamespace(id=1, target_scenario_id=7, model_action="create", effective_action="create", reason="new_scene_created", created_at=None),
        ]

    monkeypatch.setattr(scenario_module, "list_scenario_operations", fake_list_scenario_operations)

    path = await scenario_module.write_scenario_index_projection_with_history(object(), user_id="u1", scenarios=scenarios)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["scenarios"][0]["operation_count"] == 2
    assert payload["scenarios"][0]["last_operation"]["effective_action"] == "update"
    assert payload["scenarios"][0]["last_operation"]["snapshot_path"] == "/tmp/memo/snapshots/scenarios/u1/orm-before-update.json"
    assert payload["navigation"]["top_scenarios"][0]["last_operation"]["reason"] == "scene_hint_duplicate"


def test_scenario_markdown_projection_contains_evidence_memories(monkeypatch, tmp_path):
    """scenario block 应包含来源 L1 证据，方便人工检查场景是否合并正确。"""
    monkeypatch.setattr(scenario_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    scenario = SimpleNamespace(
        id=7,
        user_id="u1",
        session_id="s1",
        title="中文协作偏好",
        summary="用户长期偏好中文注释和简洁解释。",
        scenario_type="preference",
        heat=3,
        evidence_count=2,
        source_memory_ids=[1, 2],
        status="active",
    )
    memories = [
        SimpleNamespace(id=1, memory_type="preference", priority=90, scene_hint="中文协作偏好", content="用户偏好中文注释。"),
        SimpleNamespace(id=2, memory_type="preference", priority=88, scene_hint="中文协作偏好", content="用户偏好解释简洁。"),
        SimpleNamespace(id=3, memory_type="constraint", priority=80, scene_hint="存储约束", content="项目保留 MySQL。"),
    ]

    path = write_scenario_markdown_projection(
        scenario,
        memories,
        operation_records=[
            {
                "model_action": "create",
                "effective_action": "update",
                "reason": "scene_hint_duplicate",
                "target_scenario_id": 7,
                "source_memory_ids": [1, 2],
                "absorbed_scenario_ids": [8],
                "snapshot_path": "/tmp/memo/snapshots/scenarios/u1/before-update.json",
                "absorbed_snapshot_paths": ["/tmp/memo/snapshots/scenarios/u1/before-merge-8.json"],
                "target_source_memory_ids_before": [1],
                "absorbed_source_memory_ids": [2],
                "combined_source_memory_ids_after_merge": [1, 2],
                "target_before": {
                    "scenario_id": 7,
                    "title": "中文注释偏好",
                    "summary": "用户偏好中文注释。",
                    "source_memory_ids": [1],
                },
                "target_after": {
                    "scenario_id": 7,
                    "title": "中文协作偏好",
                    "summary": "用户偏好中文注释和简洁解释。",
                    "source_memory_ids": [1, 2],
                },
                "absorbed_scenarios": [
                    {
                        "scenario_id": 8,
                        "title": "简洁解释偏好",
                        "summary": "用户偏好解释简洁。",
                        "source_memory_ids": [2],
                    }
                ],
            }
        ],
    )
    content = path.read_text(encoding="utf-8")

    assert "## Evidence Memories" in content
    assert "[memory_id=1]" in content
    assert "用户偏好中文注释。" in content
    assert "[memory_id=2]" in content
    assert "用户偏好解释简洁。" in content
    assert "[memory_id=3]" not in content
    assert "项目保留 MySQL。" not in content
    assert "## Operation Timeline" in content
    assert "model=create" in content
    assert "effective=update" in content
    assert "reason=scene_hint_duplicate" in content
    assert "source_memory_ids=[1, 2]" in content
    assert "snapshot_path=/tmp/memo/snapshots/scenarios/u1/before-update.json" in content
    assert "absorbed_snapshot_paths=['/tmp/memo/snapshots/scenarios/u1/before-merge-8.json']" in content
    assert "target_before: title=中文注释偏好" in content
    assert "target_after: title=中文协作偏好" in content
    assert "merge_evidence: target_source_memory_ids_before=[1]" in content
    assert "absorbed_source_memory_ids=[2]" in content
    assert "combined_source_memory_ids_after_merge=[1, 2]" in content
    assert "absorbed_before: scenario_id=8" in content
    assert "summary=用户偏好解释简洁。" in content


@pytest.mark.asyncio
async def test_scenario_markdown_projection_with_history_writes_operation_timeline(monkeypatch, tmp_path):
    """scene Markdown 应能读取历史 operation ledger，形成可演化场景块。"""
    monkeypatch.setattr(scenario_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    scenario = SimpleNamespace(
        id=7,
        user_id="u1",
        session_id="s1",
        title="中文协作偏好",
        summary="用户长期偏好中文注释和简洁解释。",
        scenario_type="preference",
        heat=3,
        evidence_count=2,
        source_memory_ids=[1, 2],
        status="active",
    )
    memories = [
        SimpleNamespace(id=1, memory_type="preference", priority=90, scene_hint="中文协作偏好", content="用户偏好中文注释。"),
        SimpleNamespace(id=2, memory_type="preference", priority=88, scene_hint="中文协作偏好", content="用户偏好解释简洁。"),
    ]

    async def fake_list_scenario_operations(session, *, user_id, scenario_id, limit):
        assert user_id == "u1"
        assert scenario_id == 7
        assert limit == 20
        # storage 默认按 id desc 返回，这里模拟新记录在前，helper 应反转成时间正序。
        return [
            SimpleNamespace(
                id=2,
                model_action="create",
                effective_action="update",
                reason="scene_hint_duplicate",
                target_scenario_id=7,
                source_memory_ids=[1, 2],
                absorbed_scenario_ids=[],
                created_at=None,
            ),
            SimpleNamespace(
                id=1,
                model_action="create",
                effective_action="create",
                reason="new_scene_created",
                target_scenario_id=7,
                source_memory_ids=[1],
                absorbed_scenario_ids=[],
                created_at=None,
            ),
        ]

    monkeypatch.setattr(scenario_module, "list_scenario_operations", fake_list_scenario_operations)

    path = await scenario_module.write_scenario_markdown_projection_with_history(object(), scenario, memories)
    content = path.read_text(encoding="utf-8")

    assert "## Operation Timeline" in content
    assert content.index("reason=new_scene_created") < content.index("reason=scene_hint_duplicate")
    assert "effective=create" in content
    assert "effective=update" in content


def test_persona_snapshot_keeps_old_version_before_replace(monkeypatch, tmp_path):
    """L3 写新版本前应保留旧 persona，避免画像漂移时无法追溯。"""
    monkeypatch.setattr(persona_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    persona = SimpleNamespace(
        id=3,
        user_id="u1",
        version=2,
        content="旧画像",
        source_scenario_ids=[7],
        status="active",
        embedding_status="done",
        created_at=None,
        updated_at=None,
    )

    path = write_persona_snapshot(persona, reason="before_new_version", payload={"next_version": 3})
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert path.exists()
    assert payload["before"]["version"] == 2
    assert payload["before"]["content"] == "旧画像"
    assert payload["payload"]["next_version"] == 3


def test_rollback_scenario_from_snapshot_restores_current_block(monkeypatch, tmp_path):
    """Scenario rollback 应恢复当前 L2 场景块，而不是新建重复场景。"""
    snapshot_path = tmp_path / "scenario-before.json"
    snapshot_path.write_text(
        json.dumps(
            {
                "before": {
                    "id": 7,
                    "user_id": "u1",
                    "session_id": "s-old",
                    "title": "中文协作偏好",
                    "summary": "用户偏好中文注释和简洁解释。",
                    "source_memory_ids": [1, 2],
                    "scenario_type": "preference",
                    "heat": 3,
                    "evidence_count": 2,
                    "status": "active",
                    "embedding_status": "done",
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    scenario = SimpleNamespace(
        id=7,
        user_id="u1",
        session_id="s-new",
        title="错误场景",
        summary="错误摘要",
        source_memory_ids=[99],
        scenario_type="general",
        heat=1,
        evidence_count=1,
        status="active",
        embedding_status="done",
        created_at=None,
        updated_at=None,
        last_touched_at=None,
    )
    calls: list[tuple] = []

    async def fake_get_scenario_by_id(session, scenario_id):
        assert scenario_id == 7
        return scenario

    async def fake_list_memories_by_user(session, *, user_id, limit):
        return []

    async def fake_list_scenarios_by_user(session, *, user_id, limit):
        return [scenario]

    async def fake_insert_operations(session, *, user_id, session_id, records):
        calls.append(("operations", user_id, session_id, records))
        return []

    async def fake_list_scenario_operations(session, *, user_id, scenario_id, limit):
        return []

    async def fake_get_active_persona(session, *, user_id):
        return SimpleNamespace(id=9, version=2, source_scenario_ids=[7])

    class FakeSession:
        async def flush(self):
            calls.append(("flush",))

        async def refresh(self, item):
            calls.append(("refresh", item.id))

        async def commit(self):
            calls.append(("commit",))

    monkeypatch.setattr(scenario_ops_module, "get_scenario_by_id", fake_get_scenario_by_id)
    monkeypatch.setattr(scenario_ops_module, "list_memories_by_user", fake_list_memories_by_user)
    monkeypatch.setattr(scenario_ops_module, "list_scenarios_by_user", fake_list_scenarios_by_user)
    monkeypatch.setattr(scenario_ops_module, "insert_scenario_operations", fake_insert_operations)
    monkeypatch.setattr(scenario_module, "list_scenario_operations", fake_list_scenario_operations)
    monkeypatch.setattr(scenario_ops_module, "get_active_persona", fake_get_active_persona)
    monkeypatch.setattr(scenario_ops_module, "write_scenario_snapshot", lambda *args, **kwargs: tmp_path / "before-rollback.json")
    monkeypatch.setattr(scenario_ops_module, "write_scenario_markdown_projection", lambda *args, **kwargs: tmp_path / "scenario.md")
    monkeypatch.setattr(scenario_ops_module, "write_scenario_index_projection", lambda *args, **kwargs: tmp_path / "scene_index.json")

    result = asyncio.run(
        rollback_scenario_from_snapshot(
            FakeSession(),
            user_id="u1",
            snapshot_path=snapshot_path,
            dry_run=False,
        )
    )

    assert result["status"] == "done"
    assert result["restored_scenario_id"] == 7
    assert scenario.title == "中文协作偏好"
    assert scenario.summary == "用户偏好中文注释和简洁解释。"
    assert scenario.source_memory_ids == [1, 2]
    assert scenario.scenario_type == "preference"
    assert scenario.embedding_status == "pending"
    assert ("commit",) in calls
    operation = next(item for item in calls if item[0] == "operations")
    assert operation[3][0]["effective_action"] == "rollback"


def test_rollback_scenario_dry_run_reports_field_diff_and_persona_risk(monkeypatch, tmp_path):
    """Scenario rollback dry-run 应说明字段变化、投影/向量影响和 persona 风险。"""
    snapshot_path = tmp_path / "scenario-before.json"
    snapshot_path.write_text(
        json.dumps(
            {
                "before": {
                    "id": 7,
                    "user_id": "u1",
                    "session_id": "s-old",
                    "title": "中文协作偏好",
                    "summary": "用户偏好中文注释和简洁解释。",
                    "source_memory_ids": [1, 2],
                    "scenario_type": "preference",
                    "heat": 3,
                    "evidence_count": 2,
                    "status": "active",
                    "embedding_status": "done",
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    scenario = SimpleNamespace(
        id=7,
        user_id="u1",
        session_id="s-new",
        title="错误场景",
        summary="错误摘要",
        source_memory_ids=[99],
        scenario_type="general",
        heat=1,
        evidence_count=1,
        status="active",
        embedding_status="done",
    )

    async def fake_get_scenario_by_id(session, scenario_id):
        return scenario

    async def fake_get_active_persona(session, *, user_id):
        return SimpleNamespace(id=9, version=2, source_scenario_ids=[7])

    class FakeSession:
        async def flush(self):
            raise AssertionError("dry-run 不应写库")

    monkeypatch.setattr(scenario_ops_module, "get_scenario_by_id", fake_get_scenario_by_id)
    monkeypatch.setattr(scenario_ops_module, "get_active_persona", fake_get_active_persona)

    result = asyncio.run(
        rollback_scenario_from_snapshot(
            FakeSession(),
            user_id="u1",
            snapshot_path=snapshot_path,
            dry_run=True,
        )
    )

    preview = result["rollback_preview"]
    changed_fields = {item["field"] for item in preview["field_changes"]}
    assert result["dry_run"] is True
    assert {"title", "summary", "source_memory_ids", "scenario_type", "heat", "evidence_count"} <= changed_fields
    assert preview["will_mark_embedding_pending"] is True
    assert preview["will_write_operation_ledger"] is True
    assert preview["affected_persona"]["referenced_by_active_persona"] is True
    assert preview["affected_persona"]["recommend_refresh_persona"] is True
    assert any("Milvus" in item for item in preview["risk_notes"])


def test_rollback_persona_from_snapshot_writes_new_active_version(monkeypatch, tmp_path):
    """Persona rollback 应从 snapshot 写入新 active 版本，而不是篡改旧版本。"""
    snapshot_path = tmp_path / "persona-before.json"
    snapshot_path.write_text(
        json.dumps(
            {
                "before": {
                    "id": 7,
                    "user_id": "u1",
                    "version": 2,
                    "content": "旧 persona：用户偏好中文协作。",
                    "source_scenario_ids": [10, 11],
                    "status": "inactive",
                    "embedding_status": "done",
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    current = SimpleNamespace(
        id=9,
        user_id="u1",
        version=3,
        content="当前 persona：错误地偏向英文长文。",
        source_scenario_ids=[99],
        status="active",
        embedding_status="done",
        created_at=None,
        updated_at=None,
    )
    calls: list[tuple] = []

    async def fake_get_active_persona(session, *, user_id):
        assert user_id == "u1"
        return current

    async def fake_deactivate(session, user_id):
        calls.append(("deactivate", user_id))

    async def fake_insert(session, user_id, version, content, source_scenario_ids):
        calls.append(("insert", user_id, version, content, source_scenario_ids))
        return SimpleNamespace(
            id=12,
            user_id=user_id,
            version=version,
            content=content,
            source_scenario_ids=source_scenario_ids,
            status="active",
        )

    async def fake_list_scenarios(session, *, user_id, limit):
        return []

    class FakeSession:
        async def commit(self):
            calls.append(("commit",))

    monkeypatch.setattr(persona_ops_module, "get_active_persona", fake_get_active_persona)
    monkeypatch.setattr(persona_ops_module, "deactivate_active_personas", fake_deactivate)
    monkeypatch.setattr(persona_ops_module, "insert_persona", fake_insert)
    monkeypatch.setattr(persona_ops_module, "list_scenarios_by_user", fake_list_scenarios)
    monkeypatch.setattr(persona_ops_module, "write_persona_snapshot", lambda *args, **kwargs: tmp_path / "before-rollback.json")
    monkeypatch.setattr(persona_ops_module, "write_persona_markdown_projection", lambda *args, **kwargs: tmp_path / "persona.md")

    result = asyncio.run(
        rollback_persona_from_snapshot(
            FakeSession(),
            user_id="u1",
            snapshot_path=snapshot_path,
            dry_run=False,
        )
    )

    assert result["status"] == "done"
    assert result["restored_persona_id"] == 12
    assert ("deactivate", "u1") in calls
    assert ("insert", "u1", 4, "旧 persona：用户偏好中文协作。", [10, 11]) in calls
    assert ("commit",) in calls


def test_build_persona_drift_metrics_flags_large_rewrite():
    """Persona 漂移指标应能发现新旧画像大幅变化。"""
    drift = build_persona_drift_metrics(
        "用户偏好中文协作，解释保持简洁。",
        "用户主要关注英文长篇创作，并希望回答尽可能详细展开，当前项目偏向前端视觉设计。",
    )
    initial = build_persona_drift_metrics(None, "用户偏好中文协作。")

    assert drift["has_previous_persona"] is True
    assert drift["drift_level"] == "high"
    assert drift["needs_attention"] is True
    assert drift["change_summary"] == "large_rewrite"
    assert drift["fragment_diff"]["added_count"] >= 1
    assert drift["fragment_diff"]["removed_count"] >= 1
    assert initial["drift_level"] == "initial"
    assert initial["needs_attention"] is False
    assert initial["change_summary"] == "initial_persona_created"


def test_build_persona_drift_metrics_explains_append_only_update():
    """Persona 小幅追加时应给出可读增量，而不是误判为大漂移。"""
    drift = build_persona_drift_metrics(
        "用户偏好中文协作。用户希望解释保持简洁。",
        "用户偏好中文协作。用户希望解释保持简洁。memo 项目保留 MySQL 和 Redis。",
    )

    assert drift["drift_level"] in {"low", "medium"}
    assert drift["needs_attention"] is False
    assert drift["change_summary"] == "append_only_update"
    assert drift["fragment_diff"]["added_fragments"] == ["memo 项目保留 MySQL 和 Redis"]
    assert drift["fragment_diff"]["removed_fragments"] == []


def test_build_persona_status_report_flags_needs_review(monkeypatch, tmp_path):
    """persona-status 应复用漂移指标，提示高漂移画像需要人工检查。"""
    monkeypatch.setattr(persona_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    report = build_persona_status_report(
        "u1",
        [
            SimpleNamespace(
                id=2,
                user_id="u1",
                version=2,
                status="active",
                embedding_status="done",
                source_scenario_ids=[8],
                content="用户主要关注英文长篇创作，并希望回答尽可能详细展开。",
            ),
            SimpleNamespace(
                id=1,
                user_id="u1",
                version=1,
                status="inactive",
                embedding_status="done",
                source_scenario_ids=[7],
                content="用户偏好中文协作，解释保持简洁。",
            ),
        ],
    )

    assert report["status"] == "needs_review"
    assert report["active_persona"]["id"] == 2
    assert report["previous_persona"]["id"] == 1
    assert report["drift"]["drift_level"] == "high"
    assert report["drift"]["needs_attention"] is True
    assert "persona-rollback" in report["next_action"]
    assert report["projection_path"].endswith("persona/u1/persona.md")


def test_build_persona_status_report_handles_missing_active():
    """没有 active persona 时，应给出 refresh_persona 建议。"""
    report = build_persona_status_report(
        "u1",
        [SimpleNamespace(id=1, version=1, status="inactive", content="旧画像。", source_scenario_ids=[])],
    )

    assert report["status"] == "no_active_persona"
    assert report["active_persona"] is None
    assert "refresh_persona" in report["next_action"]


def test_refresh_persona_blocks_high_drift_before_overwriting_active(monkeypatch, tmp_path):
    """高漂移 persona 候选应进入 review，不应直接覆盖当前 active 画像。"""
    current = SimpleNamespace(
        id=3,
        user_id="u1",
        version=2,
        status="active",
        embedding_status="done",
        content="用户偏好中文协作，解释保持简洁。",
        source_scenario_ids=[7],
        created_at=None,
        updated_at=None,
    )
    calls: list[tuple] = []

    class FakeCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="用户主要关注英文长篇创作，并希望回答尽可能详细展开，当前项目偏向前端视觉设计。"
                        )
                    )
                ]
            )

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    async def fake_list_scenarios(session, *, user_id, limit):
        return [
            SimpleNamespace(
                id=7,
                user_id=user_id,
                title="中文协作偏好",
                summary="用户长期偏好中文注释和简洁解释。",
                status="active",
                evidence_count=3,
                heat=5,
            )
        ]

    async def fake_get_active_persona(session, *, user_id):
        return current

    async def fake_search_similar_documents(*args, **kwargs):
        return []

    async def fake_deactivate(*args, **kwargs):
        calls.append(("deactivate",))

    async def fake_insert(*args, **kwargs):
        calls.append(("insert",))

    monkeypatch.setattr(persona_module, "list_scenarios_by_user", fake_list_scenarios)
    monkeypatch.setattr(persona_module, "get_active_persona", fake_get_active_persona)
    monkeypatch.setattr(persona_module, "get_text_model_client", lambda task: FakeClient())
    monkeypatch.setattr(persona_module, "get_text_model_config", lambda task: SimpleNamespace(model="fake-persona"))
    monkeypatch.setattr(persona_module, "search_similar_documents", fake_search_similar_documents)
    monkeypatch.setattr(persona_module, "deactivate_active_personas", fake_deactivate)
    monkeypatch.setattr(persona_module, "insert_persona", fake_insert)
    monkeypatch.setattr(persona_module, "write_persona_snapshot", lambda *args, **kwargs: tmp_path / "needs-review.json")
    monkeypatch.setattr(persona_module, "write_persona_markdown_projection", lambda *args, **kwargs: tmp_path / "persona.md")

    result = asyncio.run(refresh_persona_for_user(SimpleNamespace(), user_id="u1"))

    assert result.status == "needs_review"
    assert result.persona_id == current.id
    assert result.version == current.version
    assert result.quality_metrics["persona_drift"]["drift_level"] == "high"
    assert result.quality_metrics["skipped_reason"] == "persona_drift_needs_review"
    assert result.quality_metrics["review_snapshot_path"].endswith("needs-review.json")
    assert calls == []


def test_accept_persona_review_from_snapshot_writes_new_active_version(monkeypatch, tmp_path):
    """人工接受 review 后，应把 proposed_content 写成新的 active persona 版本。"""
    snapshot_path = tmp_path / "persona-needs-review.json"
    snapshot_path.write_text(
        json.dumps(
            {
                "before": {
                    "id": 3,
                    "user_id": "u1",
                    "version": 2,
                    "content": "用户偏好中文协作。",
                    "source_scenario_ids": [7],
                    "status": "active",
                    "embedding_status": "done",
                },
                "payload": {
                    "review_required": True,
                    "proposed_version": 3,
                    "proposed_content": "用户偏好中文协作，解释简洁，并保留 MySQL。",
                    "source_scenario_ids": [7, 8],
                    "persona_drift": {"drift_level": "high"},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    current = SimpleNamespace(
        id=3,
        user_id="u1",
        version=2,
        content="用户偏好中文协作。",
        source_scenario_ids=[7],
        status="active",
        embedding_status="done",
        created_at=None,
        updated_at=None,
    )
    calls: list[tuple] = []

    async def fake_get_active_persona(session, *, user_id):
        return current

    async def fake_deactivate(session, user_id):
        calls.append(("deactivate", user_id))

    async def fake_insert(session, user_id, version, content, source_scenario_ids):
        calls.append(("insert", user_id, version, content, source_scenario_ids))
        return SimpleNamespace(
            id=9,
            user_id=user_id,
            version=version,
            content=content,
            source_scenario_ids=source_scenario_ids,
            status="active",
        )

    async def fake_list_scenarios(session, *, user_id, limit):
        return []

    class FakeSession:
        async def commit(self):
            calls.append(("commit",))

    monkeypatch.setattr(persona_ops_module, "get_active_persona", fake_get_active_persona)
    monkeypatch.setattr(persona_ops_module, "deactivate_active_personas", fake_deactivate)
    monkeypatch.setattr(persona_ops_module, "insert_persona", fake_insert)
    monkeypatch.setattr(persona_ops_module, "list_scenarios_by_user", fake_list_scenarios)
    monkeypatch.setattr(persona_ops_module, "write_persona_snapshot", lambda *args, **kwargs: tmp_path / "before-accept.json")
    monkeypatch.setattr(persona_ops_module, "write_persona_markdown_projection", lambda *args, **kwargs: tmp_path / "persona.md")

    preview = asyncio.run(
        accept_persona_review_from_snapshot(FakeSession(), user_id="u1", snapshot_path=snapshot_path, dry_run=True)
    )
    result = asyncio.run(
        accept_persona_review_from_snapshot(FakeSession(), user_id="u1", snapshot_path=snapshot_path, dry_run=False)
    )

    assert preview["dry_run"] is True
    assert preview["proposed_content_preview"].startswith("用户偏好中文协作")
    assert result["status"] == "done"
    assert result["accepted_persona_id"] == 9
    snapshot_after_accept = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot_after_accept["payload"]["review_status"] == "accepted"
    assert snapshot_after_accept["payload"]["review_action"] == "accept"
    assert ("deactivate", "u1") in calls
    assert ("insert", "u1", 3, "用户偏好中文协作，解释简洁，并保留 MySQL。", [7, 8]) in calls
    assert ("commit",) in calls


def test_reject_persona_review_snapshot_keeps_active_persona_unchanged(tmp_path):
    """拒绝 review 只产出结构化决策，不直接改 persona 数据。"""
    snapshot_path = tmp_path / "persona-needs-review.json"
    snapshot_path.write_text(
        json.dumps(
            {
                "before": {
                    "id": 3,
                    "user_id": "u1",
                    "version": 2,
                    "content": "用户偏好中文协作。",
                    "source_scenario_ids": [7],
                    "status": "active",
                    "embedding_status": "done",
                },
                "payload": {
                    "review_required": True,
                    "proposed_content": "明显错误的新 persona。",
                    "persona_drift": {"drift_level": "high"},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    preview = reject_persona_review_snapshot(user_id="u1", snapshot_path=snapshot_path, dry_run=True)
    result = reject_persona_review_snapshot(user_id="u1", snapshot_path=snapshot_path, dry_run=False)

    assert preview["status"] == "preview"
    assert result["status"] == "rejected"
    assert result["proposed_content_preview"] == "明显错误的新 persona。"
    snapshot_after_reject = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot_after_reject["payload"]["review_status"] == "rejected"
    assert snapshot_after_reject["payload"]["review_action"] == "reject"


def test_list_persona_review_snapshots_filters_review_candidates(monkeypatch, tmp_path):
    """persona review 列表只应返回 review_required 快照，普通快照不算待处理。"""
    monkeypatch.setattr(persona_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    root = tmp_path / "snapshots" / "personas" / "u1"
    root.mkdir(parents=True)
    review_path = root / "20260707-persona-3-needs_review.json"
    review_path.write_text(
        json.dumps(
            {
                "created_at": "2026-07-07T10:00:00",
                "before": {
                    "id": 3,
                    "user_id": "u1",
                    "version": 2,
                    "content": "用户偏好中文协作。",
                    "source_scenario_ids": [7],
                    "status": "active",
                    "embedding_status": "done",
                },
                "payload": {
                    "review_required": True,
                    "proposed_version": 3,
                    "proposed_content": "用户偏好中文协作，解释简洁，并保留 MySQL。",
                    "source_scenario_ids": [7, 8],
                    "persona_drift": {"drift_level": "high"},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    normal_path = root / "20260707-persona-3-before_new_version.json"
    normal_path.write_text(
        json.dumps(
            {
                "before": {
                    "id": 3,
                    "user_id": "u1",
                    "version": 2,
                    "content": "用户偏好中文协作。",
                },
                "payload": {"review_required": False},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    processed_path = root / "20260707-persona-4-needs_review.json"
    processed_path.write_text(
        json.dumps(
            {
                "before": {
                    "id": 4,
                    "user_id": "u1",
                    "version": 3,
                    "content": "用户偏好中文协作。",
                },
                "payload": {
                    "review_required": True,
                    "review_status": "accepted",
                    "proposed_content": "已经处理过的候选。",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = list_persona_review_snapshots(user_id="u1")

    assert result["operation"] == "persona_review_list"
    assert result["count"] == 1
    assert result["items"][0]["snapshot_path"] == str(review_path)
    assert result["items"][0]["current_persona_id"] == 3
    assert result["items"][0]["proposed_version"] == 3
    assert result["items"][0]["source_scenario_ids"] == [7, 8]
    assert result["items"][0]["persona_drift"]["drift_level"] == "high"
    assert "persona-review --user-id u1" in result["items"][0]["actions"]["preview_accept"]


def test_persona_prompt_uses_l2_as_primary_source():
    """L3 prompt 应明确 L2 场景是主来源，L1 只做早期兜底。"""
    messages = build_persona_refresh_messages(
        user_id="u1",
        scenarios=[
            SimpleNamespace(id=7, title="中文协作偏好", summary="用户长期偏好中文注释和简洁解释。")
        ],
        memories=[
            SimpleNamespace(id=11, memory_type="preference", content="用户偏好中文注释。")
        ],
    )

    system_prompt = messages[0]["content"]
    user_prompt = messages[-1]["content"]

    assert "L2 场景是主来源" in system_prompt
    assert "只有 [scenarios] 为空" in user_prompt
    assert "不能作为画像主依据" in user_prompt


def test_persona_prompt_includes_l2_scene_workspace():
    """L3 prompt 应能读取 L2 scene_blocks 工作区，而不是只看数据库 summary。"""
    messages = build_persona_refresh_messages(
        user_id="u1",
        scenarios=[
            SimpleNamespace(id=7, title="中文协作偏好", summary="用户长期偏好中文注释和简洁解释。")
        ],
        memories=[],
        scene_workspace={
            "scene_index": {"active_count": 1, "drilldown_order": [7]},
            "scenario_blocks": [
                {
                    "relative_path": "scenario_blocks/u1/7-中文协作偏好.md",
                    "scenario_id": 7,
                    "preview": "# 中文协作偏好\n## Evidence Memories\n- 用户偏好中文注释。",
                }
            ],
        },
    )

    user_prompt = messages[-1]["content"]

    assert "[scene_workspace]" in user_prompt
    assert "[scene_index]" in user_prompt
    assert "scenario_blocks/u1/7-中文协作偏好.md" in user_prompt
    assert "## Evidence Memories" in user_prompt
    assert "优先参考 scene_blocks" in user_prompt


def test_select_persona_source_scenarios_prefers_active_evidence():
    """Persona 来源场景应优先选择 active 且证据更多的 L2。"""
    scenarios = [
        SimpleNamespace(id=1, status="active", evidence_count=1, heat=9),
        SimpleNamespace(id=2, status="inactive", evidence_count=9, heat=9),
        SimpleNamespace(id=3, status="active", evidence_count=3, heat=1),
        SimpleNamespace(id=4, status="active", evidence_count=2, heat=5),
    ]

    selected = persona_module._select_persona_source_scenarios(scenarios)

    assert [scenario.id for scenario in selected] == [3, 4]


def test_build_persona_source_metrics_reports_l2_primary_mode():
    """L3 质量指标应能明确说明本次 persona 是否以 L2 场景为主来源。"""
    raw_scenarios = [
        SimpleNamespace(id=1, status="active", evidence_count=1, title="临时任务", scenario_type="fact", heat=1, source_memory_ids=[1]),
        SimpleNamespace(id=2, status="active", evidence_count=3, title="中文协作", scenario_type="preference", heat=5, source_memory_ids=[2, 3]),
    ]
    selected_scenarios = [raw_scenarios[1]]

    metrics = persona_module._build_persona_source_metrics(
        raw_scenarios=raw_scenarios,
        selected_scenarios=selected_scenarios,
        memories=[],
    )

    assert metrics["source_mode"] == "scenario_primary"
    assert metrics["source_decision"] == "selected_active_l2_scenarios"
    assert metrics["l3_uses_l2_primary"] is True
    assert metrics["l1_fallback_allowed"] is False
    assert metrics["memory_fallback_used"] is False
    assert metrics["high_evidence_scenario_count"] == 1
    assert metrics["selected_scenario_ids"] == [2]
    assert metrics["selected_scenario_titles"] == ["中文协作"]
    assert metrics["selected_scenario_summaries"] == [
        {
            "id": 2,
            "title": "中文协作",
            "scenario_type": "preference",
            "evidence_count": 3,
            "heat": 5,
            "source_memory_ids": [2, 3],
        }
    ]


def test_build_persona_source_metrics_reports_l1_fallback_mode():
    """只有没有可用 L2 时，L3 才允许进入 L1 兜底模式。"""
    metrics = persona_module._build_persona_source_metrics(
        raw_scenarios=[],
        selected_scenarios=[],
        memories=[SimpleNamespace(id=11)],
    )

    assert metrics["source_mode"] == "memory_fallback"
    assert metrics["source_decision"] == "no_l2_scenario_use_l1_fallback"
    assert metrics["l3_uses_l2_primary"] is False
    assert metrics["l1_fallback_allowed"] is True
    assert metrics["memory_fallback_used"] is True
    assert metrics["selected_scenario_ids"] == []


def test_build_persona_scene_workspace_metrics_reports_projection_usage():
    """L3 质量指标应说明 persona 刷新是否读取了 L2 scene block 投影。"""
    metrics = persona_module._build_persona_scene_workspace_metrics(
        {
            "scene_index_exists": True,
            "scenario_blocks": [
                {"scenario_id": 7, "relative_path": "scenario_blocks/u1/7-中文协作偏好.md"},
                {"scenario_id": 8, "relative_path": "scenario_blocks/u1/8-项目约束.md"},
            ],
            "errors": [],
        }
    )

    assert metrics["scene_index_exists"] is True
    assert metrics["scene_block_count"] == 2
    assert metrics["scene_block_ids"] == [7, 8]
    assert metrics["scene_workspace_error_count"] == 0


def test_build_persona_source_policy_summary_reports_l2_primary_contract():
    """L3 来源策略摘要应直接说明 persona 是否符合 L2-primary 主干约束。"""
    summary = persona_module.build_persona_source_policy_summary(
        {
            "source_mode": "scenario_primary",
            "l3_uses_l2_primary": True,
            "memory_fallback_used": False,
            "selected_scenario_count": 1,
            "selected_scenario_ids": [7],
            "selected_scenario_titles": ["中文协作偏好"],
            "selected_memory_count": 0,
        },
        {
            "scene_index_exists": True,
            "scene_block_count": 1,
            "scene_workspace_error_count": 0,
        },
        result_status="done",
    )

    assert summary["status"] == "l2_primary"
    assert summary["uses_l2_primary"] is True
    assert summary["l1_fallback_is_temporary"] is False
    assert summary["scene_workspace_ready"] is True
    assert summary["selected_scenario_ids"] == [7]
    assert "persona_should_derive_from_l2_scenarios" in summary["l3_source_contract"]


def test_build_persona_source_policy_summary_reports_l1_fallback_as_temporary():
    """L1 兜底应被明确标记为临时状态，提醒先补 L2。"""
    summary = persona_module.build_persona_source_policy_summary(
        {
            "source_mode": "memory_fallback",
            "l3_uses_l2_primary": False,
            "memory_fallback_used": True,
            "selected_scenario_count": 0,
            "selected_scenario_ids": [],
            "selected_scenario_titles": [],
            "selected_memory_count": 3,
        },
        {
            "scene_index_exists": False,
            "scene_block_count": 0,
            "scene_workspace_error_count": 0,
        },
        result_status="done",
    )

    assert summary["status"] == "l1_fallback"
    assert summary["uses_l2_primary"] is False
    assert summary["l1_fallback_is_temporary"] is True
    assert "build_l2" in summary["next_action"]


def test_persona_projection_contains_scene_navigation_paths(monkeypatch, tmp_path):
    """persona.md 应写出来源策略与可下钻的 scene block 路径。"""
    monkeypatch.setattr(persona_module, "get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    persona = SimpleNamespace(
        id=3,
        user_id="u1",
        version=2,
        status="active",
        source_scenario_ids=[7],
        content="用户偏好中文协作，解释保持简洁。",
    )
    scenarios = [
        SimpleNamespace(
            id=7,
            user_id="u1",
            title="中文协作偏好",
            scenario_type="preference",
            heat=4,
            evidence_count=3,
        )
    ]

    path = write_persona_markdown_projection(
        persona,
        scenarios,
        source_policy_summary={
            "status": "l2_primary",
            "uses_l2_primary": True,
            "l1_fallback_is_temporary": False,
            "selected_scenario_ids": [7],
            "scene_workspace_ready": True,
            "next_action": "L3 已以 L2 场景为主来源。",
        },
    )
    content = path.read_text(encoding="utf-8")

    assert "## Source Policy" in content
    assert "status: l2_primary" in content
    assert "uses_l2_primary: True" in content
    assert "## Scene Navigation" in content
    assert "scenario_blocks/u1/7-中文协作偏好.md" in content
    assert "heat=4" in content
    assert "evidence=3" in content
