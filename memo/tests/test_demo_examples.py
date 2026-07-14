"""demo 样例数据测试。"""

from pathlib import Path
import json
from types import SimpleNamespace

from app.memo.sanitize import MAX_CONTENT_TEXT_LENGTH
from app.adapters.task_context import build_task_context_summary
from app.adapters.task_context import build_l15_boundary_decision
from app.adapters.task_context import estimate_task_context_tokens
from app.adapters.task_context import maybe_offload_task_payload
from app.memo.types import RecallResult
from demo.examples import LONG_TEXT_SUMMARY_PROMPT
from demo.examples import MEMORY_TEST_QUESTION_GROUPS
from demo.state import trace_from_recall_result
from demo.debug_snapshot import build_pipeline_checkpoint_summary
from demo.debug_snapshot import build_debug_snapshot
from demo.debug_snapshot import build_scenario_operation_timeline
from demo.debug_snapshot import build_shutdown_flush_summary
from demo.debug_snapshot import build_task_recovery_summary
from demo.debug_snapshot import list_projection_files_for_debug
from demo import streamlit_app as streamlit_app_module
from demo.streamlit_app import _save_uploaded_attachments


def test_memory_test_question_groups_are_display_only_and_not_empty():
    """问题库只负责展示建议问题，不再承载自动执行脚本。"""
    # 问题库是 demo onboarding 的一部分；锁住 title/goal/questions，避免又退回按钮样例。
    assert MEMORY_TEST_QUESTION_GROUPS
    for item in MEMORY_TEST_QUESTION_GROUPS:
        assert item["title"]
        assert item["goal"]
        assert item["questions"]


def test_memory_test_question_groups_cover_main_memory_chain():
    """问题库要覆盖 L0/L1/L2/L3、证据下钻、附件和长文本这些主链能力。"""
    titles = "\n".join(str(item["title"]) for item in MEMORY_TEST_QUESTION_GROUPS)
    assert "身份" in titles
    assert "项目硬约束" in titles
    assert "L2" in titles
    assert "L0" in titles
    assert "附件" in titles
    assert "长文本" in titles
    assert sum(len(item["questions"]) for item in MEMORY_TEST_QUESTION_GROUPS) >= 30


def test_trace_from_recall_result_keeps_layer_policy_summary():
    """DemoTrace 必须保留 recall 的分层策略摘要，页面才能白盒检查高层优先/证据下钻。"""
    recall_result = RecallResult(
        recall_route="scenario_query",
        recall_quality="strong",
        used_fallback=False,
        covered_topics=["中文协作"],
        dropped_memory_ids=[],
        dropped_summary_event_ids=[],
        dropped_raw_chunk_keys=[],
        ephemeral_memories=[],
        recalled_memories=[],
        recalled_scenarios=[],
        recalled_persona=None,
        recalled_summaries=[],
        recalled_conversations=[],
        recalled_summary_event_ids=[],
        recalled_memory_ids=[],
        recalled_scenario_ids=[],
        recalled_persona_ids=[],
        recalled_conversation_ids=[],
        vector_hits=[],
        summary_vector_hits=[],
        raw_vector_hits=[],
        memory_context_text="",
        persona_context_text="",
        scenario_context_text="",
        summary_context_text="",
        task_context_text="",
        task_context_refs=[],
        raw_chunk_context_text="",
        conversation_context_text="",
        stable_context_text="",
        model_input="[当前用户输入]\n记得我的偏好吗？",
        recall_trace={
            "layer_policy_summary": {
                "status": "high_level_first",
                "next_action": "answer_from_persona_scenario_memory",
                "enabled_layers": ["persona", "scenario"],
            },
            "decision_summary": {"route": "scenario_query"},
            "context_budget_summary": {"total_model_input_chars": 10},
            "drop_reasons": {},
        },
    )

    trace = trace_from_recall_result("记得我的偏好吗？", recall_result)

    # DemoTrace 必须把这些白盒摘要原样保留下来，否则页面就无法解释“为什么高层优先”。
    assert trace.layer_policy_summary == {
        "status": "high_level_first",
        "next_action": "answer_from_persona_scenario_memory",
        "enabled_layers": ["persona", "scenario"],
    }
    assert trace.recall_decision_summary == {"route": "scenario_query"}
    assert trace.context_budget_summary == {"total_model_input_chars": 10}


def test_long_text_summary_example_exceeds_clip_threshold():
    """长文本摘要测试样例应稳定超过裁剪阈值，确保能触发摘要任务。"""
    assert len(LONG_TEXT_SUMMARY_PROMPT) > MAX_CONTENT_TEXT_LENGTH


def test_save_uploaded_attachments_writes_files_and_returns_refs(monkeypatch, tmp_path):
    """页面上传附件后，应落到 sandbox 并生成可回放的附件真源引用。"""
    monkeypatch.setattr("demo.streamlit_app.ensure_sandbox", lambda: tmp_path)
    uploaded = SimpleNamespace(
        name="note.txt",
        type="text/plain",
        getvalue=lambda: b"hello attachment",
    )

    refs = _save_uploaded_attachments([uploaded], session_id="s1", user_id="u1")

    # 页面上传附件后既要真的落文件，也要返回可回放的 attachment_refs 契约。
    assert len(refs) == 1
    ref = refs[0]
    assert ref["file_name"] == "note.txt"
    assert ref["attachment_type"] == "document"
    assert ref["session_id"] == "s1"
    assert ref["user_id"] == "u1"
    assert Path(ref["storage_path"]).exists()


def test_run_diagnostic_export_uses_current_user_and_session(monkeypatch, tmp_path):
    """Demo 一键诊断导出应默认按当前 user/session 打包现场。"""
    captured: dict = {}
    archive_path = tmp_path / "diagnostic.tar.gz"
    archive_path.write_bytes(b"diagnostic")

    def fake_export_diagnostic(*, user_id, session_id, output_dir, limit, make_archive):
        captured.update(
            {
                "user_id": user_id,
                "session_id": session_id,
                "output_dir": output_dir,
                "limit": limit,
                "make_archive": make_archive,
            }
        )
        return archive_path

    monkeypatch.setattr(
        streamlit_app_module,
        "get_settings",
        lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)),
    )
    monkeypatch.setattr(streamlit_app_module, "export_diagnostic", fake_export_diagnostic)
    monkeypatch.setattr(
        streamlit_app_module,
        "st",
        SimpleNamespace(session_state=SimpleNamespace(user_id="u1", session_id="s1")),
    )

    result = streamlit_app_module._run_diagnostic_export(session_only=True)

    # 一键诊断默认应该锁定当前会话范围，避免 demo 页面误导用户打包全量数据。
    assert result["path"] == str(archive_path)
    assert result["file_name"] == "diagnostic.tar.gz"
    assert captured["user_id"] == "u1"
    assert captured["session_id"] == "s1"
    assert captured["make_archive"] is True


def test_demo_cleanup_helper_keeps_current_user_and_session_scope(monkeypatch):
    """Demo 清理入口要把当前 user/session 范围交给 MemoService，避免误删全库。"""
    captured: dict = {}

    class FakeMemoOpsService:
        async def cleanup_user_data(self, *, user_id, session_id=None, dry_run=True):
            captured.update({"user_id": user_id, "session_id": session_id, "dry_run": dry_run})
            return {"status": "preview", "scope": "session" if session_id else "user"}

    monkeypatch.setattr(streamlit_app_module, "MemoOpsService", FakeMemoOpsService)
    monkeypatch.setattr(
        streamlit_app_module,
        "st",
        SimpleNamespace(session_state=SimpleNamespace(user_id="u1", session_id="s1")),
    )

    result = streamlit_app_module._run_cleanup(session_only=True, dry_run=True)

    # cleanup helper 这里只负责从 session_state 取 scope，再透传给 MemoOpsService。
    assert result["status"] == "preview"
    assert captured == {"user_id": "u1", "session_id": "s1", "dry_run": True}


def test_demo_reindex_helper_enqueues_scoped_vector_rebuild(monkeypatch):
    """Demo 重建索引入口只重建当前范围的 Milvus 副本，不应丢失 doc_type。"""
    captured: dict = {}

    class FakeMemoService:
        async def enqueue_reindex_vectors(self, doc_type="all", *, user_id=None, session_id=None):
            captured.update({"doc_type": doc_type, "user_id": user_id, "session_id": session_id})
            return "job-reindex-demo"

    monkeypatch.setattr(streamlit_app_module, "MemoService", FakeMemoService)
    monkeypatch.setattr(
        streamlit_app_module,
        "st",
        SimpleNamespace(session_state=SimpleNamespace(user_id="u1", session_id="s1")),
    )

    job_id = streamlit_app_module._run_reindex(session_only=True, doc_type="memory")

    # 重建索引只应该针对当前范围 enqueue 后台任务，不应偷偷扩大到 user 全量或 all doc type。
    assert job_id == "job-reindex-demo"
    assert captured == {"doc_type": "memory", "user_id": "u1", "session_id": "s1"}


def test_demo_reindex_preview_keeps_scope_without_enqueue(monkeypatch):
    """Demo 重建索引预览应只做 dry-run 统计，不创建 RQ 重建任务。"""
    captured: dict = {}

    class FakeMemoOpsService:
        async def preview_reindex_vectors(self, doc_type="all", *, user_id=None, session_id=None):
            captured.update({"doc_type": doc_type, "user_id": user_id, "session_id": session_id})
            return {"dry_run": True, "candidate_counts": {"memory": 2}}

    monkeypatch.setattr(streamlit_app_module, "MemoOpsService", FakeMemoOpsService)
    monkeypatch.setattr(
        streamlit_app_module,
        "st",
        SimpleNamespace(session_state=SimpleNamespace(user_id="u1", session_id="s1")),
    )

    result = streamlit_app_module._run_reindex_preview(session_only=True, doc_type="memory")

    assert result["dry_run"] is True
    assert result["candidate_counts"] == {"memory": 2}
    assert captured == {"doc_type": "memory", "user_id": "u1", "session_id": "s1"}


def test_demo_archive_helper_only_targets_current_session_vectors(monkeypatch):
    """Demo 归档入口只移除当前会话热向量索引，不能变成 user 级删除。"""
    captured: dict = {}

    class FakeMemoOpsService:
        async def archive_session_vectors(self, *, user_id, session_id, dry_run=True):
            captured.update({"user_id": user_id, "session_id": session_id, "dry_run": dry_run})
            return {"mysql_truth_preserved": True, "dry_run": dry_run}

    monkeypatch.setattr(streamlit_app_module, "MemoOpsService", FakeMemoOpsService)
    monkeypatch.setattr(
        streamlit_app_module,
        "st",
        SimpleNamespace(session_state=SimpleNamespace(user_id="u1", session_id="s1")),
    )

    result = streamlit_app_module._run_archive_vectors(dry_run=False)

    # archive 语义是“只动会话级热索引副本”，这里用 scope 断言防止 helper 漂成 cleanup。
    assert result["mysql_truth_preserved"] is True
    assert captured == {"user_id": "u1", "session_id": "s1", "dry_run": False}


def test_demo_cleanup_orphans_helper_keeps_scope_and_dry_run(monkeypatch):
    """Demo 孤儿清理入口应保留当前 user/session 范围，并默认可 dry-run。"""
    captured: dict = {}

    class FakeMemoOpsService:
        async def cleanup_orphan_artifacts(self, *, user_id, session_id=None, dry_run=True):
            captured.update({"user_id": user_id, "session_id": session_id, "dry_run": dry_run})
            return {"operation": "cleanup_orphans", "dry_run": dry_run}

    monkeypatch.setattr(streamlit_app_module, "MemoOpsService", FakeMemoOpsService)
    monkeypatch.setattr(
        streamlit_app_module,
        "st",
        SimpleNamespace(session_state=SimpleNamespace(user_id="u1", session_id="s1")),
    )

    result = streamlit_app_module._run_cleanup_orphans(session_only=True, dry_run=True)

    assert result["operation"] == "cleanup_orphans"
    assert captured == {"user_id": "u1", "session_id": "s1", "dry_run": True}


def test_build_pipeline_checkpoint_summary_explains_missing_state():
    """没有流水线状态时，Demo 应明确提示发送对话后才会创建 checkpoint。"""
    summary = build_pipeline_checkpoint_summary(None, {"mode": "warmup"})

    assert summary["has_state"] is False
    assert summary["needs_attention"] is True
    assert summary["mode"] == "warmup"
    assert "还没有流水线状态" in summary["next_actions"][0]


def test_build_pipeline_checkpoint_summary_explains_failure_and_pending_work():
    """有失败阶段或待处理对话时，Demo 应给出下一步检查方向。"""
    summary = build_pipeline_checkpoint_summary(
        {
            "conversation_count": 6,
            "pending_conversation_count": 2,
            "last_l1_memory_id": 10,
            "last_l2_scenario_id": None,
            "last_persona_id": None,
            "last_l1_event_id": 101,
            "last_l1_turn_id": "turn-6",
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

    assert summary["has_state"] is True
    assert summary["needs_attention"] is True
    assert summary["checkpoint"]["l1_last_memory_id"] == 10
    assert summary["checkpoint"]["l1_last_event_id"] == 101
    assert summary["checkpoint"]["l1_last_turn_id"] == "turn-6"
    assert summary["checkpoint"]["l2_last_memory_id"] == 10
    assert summary["last_failure"]["stage"] == "build_l2"
    assert any("RQ worker" in item for item in summary["next_actions"])
    assert any("build_l2" in item for item in summary["next_actions"])
    assert summary["retry_actions"][0]["stage"] == "l2"
    assert summary["retry_actions"][0]["task_type"] == "build_l2"
    assert summary["retry_actions"][0]["execute_command"].endswith("--stage l2 --execute")


def test_build_debug_snapshot_exposes_pipeline_recovery_plan(monkeypatch):
    """Debug snapshot 应同时暴露 checkpoint、任务侧阶段和有序 recovery plan。"""
    from demo import debug_snapshot as debug_snapshot_module

    monkeypatch.setattr(
        debug_snapshot_module,
        "get_pipeline_state_for_debug",
        lambda *, session_id, user_id: {
            "conversation_count": 3,
            "pending_conversation_count": 1,
            "last_l1_memory_id": 11,
            "last_l2_memory_id": None,
            "last_l2_scenario_id": None,
            "last_persona_id": None,
            "last_failed_stage": None,
            "last_error_message": None,
        },
    )
    monkeypatch.setattr(
        debug_snapshot_module,
        "list_recent_tasks_for_debug",
        lambda *, session_id, user_id: [
            {"id": 1, "task_type": "extract_l1", "status": "queued", "error_message": None},
            {"id": 2, "task_type": "reindex_vectors", "status": "failed", "error_message": "milvus down"},
        ],
    )
    monkeypatch.setattr(
        debug_snapshot_module,
        "get_settings",
        lambda: SimpleNamespace(
            recall_config_snapshot={},
            PIPELINE_L1_IDLE_TIMEOUT_SECONDS=600,
        ),
    )
    monkeypatch.setattr(debug_snapshot_module, "get_all_text_model_configs", lambda: {})
    monkeypatch.setattr(debug_snapshot_module, "get_long_text_summary_budget_snapshot", lambda: {})
    monkeypatch.setattr(debug_snapshot_module, "list_vector_documents_for_debug", lambda **kwargs: [])
    monkeypatch.setattr(debug_snapshot_module, "list_recent_events_for_debug", lambda **kwargs: [])
    monkeypatch.setattr(debug_snapshot_module, "list_recent_attachments_for_debug", lambda **kwargs: [])
    monkeypatch.setattr(debug_snapshot_module, "list_recent_event_chunks_for_debug", lambda **kwargs: [])
    monkeypatch.setattr(debug_snapshot_module, "list_projection_files_for_debug", lambda **kwargs: {})
    monkeypatch.setattr(debug_snapshot_module, "list_recent_conversations_for_debug", lambda **kwargs: [])
    monkeypatch.setattr(debug_snapshot_module, "list_recent_memories_for_debug", lambda **kwargs: [])
    monkeypatch.setattr(debug_snapshot_module, "list_recent_scenarios_for_debug", lambda **kwargs: [])
    monkeypatch.setattr(debug_snapshot_module, "list_recent_scenario_operations_for_debug", lambda **kwargs: [])
    monkeypatch.setattr(debug_snapshot_module, "get_active_persona_for_debug", lambda **kwargs: {})
    monkeypatch.setattr(debug_snapshot_module, "build_shutdown_flush_summary", lambda events: {})
    monkeypatch.setattr(debug_snapshot_module, "build_scenario_operation_timeline", lambda tasks, operations=None: {})

    snapshot = build_debug_snapshot(session_id="s1", user_id="u1")

    assert snapshot["pipeline_task_stage_snapshot"]["stages"]["reindex"]["status"] == "failed"
    assert snapshot["pipeline_recovery_plan"]["has_recovery_work"] is True
    assert snapshot["pipeline_recovery_plan"]["primary_step"]["area"] == "task"
    assert snapshot["pipeline_recovery_plan"]["primary_step"]["stage"] == "reindex"
    assert snapshot["pipeline_recovery_plan"]["primary_step"]["latest_error_message"] == "milvus down"


def test_build_task_recovery_summary_explains_stuck_task_statuses():
    """后台任务摘要应解释 queued/pending/running/failed 与 worker recovery 的关系。"""
    summary = build_task_recovery_summary(
        [
            {"id": 1, "task_type": "extract_l1", "status": "queued", "updated_at": "t1"},
            {"id": 2, "task_type": "build_l2", "status": "pending", "updated_at": "t2"},
            {"id": 3, "task_type": "refresh_persona", "status": "running", "updated_at": "t3"},
            {"id": 4, "task_type": "embed_memory", "status": "failed", "error_message": "boom", "updated_at": "t4"},
        ]
    )

    assert summary["needs_attention"] is True
    assert summary["status_counts"] == {"failed": 1, "pending": 1, "queued": 1, "running": 1}
    assert summary["active_task_count"] == 3
    assert summary["failed_task_count"] == 1
    assert any("重新入队" in item for item in summary["next_actions"])
    assert any("假运行" in item for item in summary["next_actions"])
    assert summary["failed_tasks"][0]["error_message"] == "boom"


def test_build_task_recovery_summary_reports_l2_checkpoint_skip():
    """L2 没有有效产物时，Demo 摘要应说明 checkpoint 没推进而不是假装沉淀成功。"""
    summary = build_task_recovery_summary(
        [
            {
                "id": 9,
                "task_type": "build_l2",
                "status": "done",
                "updated_at": "t9",
                "payload": {
                    "l2_checkpoint_advanced": False,
                    "checkpoint_skip_reason": "no_effective_changes",
                    "built_count": 0,
                    "updated_count": 0,
                    "merged_count": 0,
                },
            }
        ]
    )

    assert summary["l2_checkpoint_skip_count"] == 1
    assert summary["l2_checkpoint_skips"][0]["checkpoint_skip_reason"] == "no_effective_changes"
    assert summary["l2_checkpoint_skips"][0]["built_count"] == 0
    assert summary["checkpoint_outcome_summary"]["latest_by_stage"]["l2"]["checkpoint_status"] == "skipped"
    assert summary["checkpoint_outcome_summary"]["latest_by_stage"]["l2"]["skip_reason"] == "no_effective_changes"
    assert summary["checkpoint_outcome_summary"]["skipped_stages"] == ["l2"]
    assert summary["needs_attention"] is True
    assert any("没有推进 checkpoint" in item for item in summary["next_actions"])


def test_build_task_recovery_summary_reports_latest_l1_quality():
    """Demo 摘要应展示最近 L1 提取质量，而不是只显示 extract_l1 done。"""
    summary = build_task_recovery_summary(
        [
            {
                "id": 11,
                "task_type": "extract_l1",
                "status": "done",
                "updated_at": "t11",
                "payload": {
                    "quality_metrics": {
                        "l1_quality_summary": {
                            "status": "duplicates",
                            "next_action": "no_new_memory_needed",
                            "raw_candidate_count": 2,
                            "filtered_count": 0,
                            "duplicate_skipped_count": 2,
                            "inserted_count": 0,
                            "scene_hint_coverage_rate": 1.0,
                            "scene_hint_l2_ready": True,
                        }
                    }
                },
            }
        ]
    )

    assert summary["latest_l1_quality"] == {
        "id": 11,
        "status": "done",
        "updated_at": "t11",
        "quality_status": "duplicates",
        "next_action": "no_new_memory_needed",
        "raw_candidate_count": 2,
        "filtered_count": 0,
        "duplicate_skipped_count": 2,
        "inserted_count": 0,
        "scene_hint_coverage_rate": 1.0,
        "scene_hint_l2_ready": True,
    }
    assert summary["l1_quality_history"][0]["quality_status"] == "duplicates"
    assert summary["checkpoint_outcome_summary"]["latest_by_stage"]["l1"] == {
        "id": 11,
        "task_status": "done",
        "updated_at": "t11",
        "checkpoint_status": "input_consumed_no_new_l1",
        "input_checkpoint_advanced": True,
        "business_output_advanced": False,
        "skip_reason": "duplicates",
        "next_action": "no_new_memory_needed",
    }
    assert any("latest_l1_quality" in item for item in summary["next_actions"])


def test_build_task_recovery_summary_reports_checkpoint_outcomes_across_l1_l2_l3():
    """后台任务摘要应区分 task done 和业务 checkpoint 是否真的推进。"""
    summary = build_task_recovery_summary(
        [
            {
                "id": 21,
                "task_type": "extract_l1",
                "status": "done",
                "updated_at": "t21",
                "payload": {
                    "quality_metrics": {
                        "l1_quality_summary": {
                            "status": "inserted",
                            "next_action": "continue_l2_grouping",
                            "raw_candidate_count": 1,
                            "filtered_count": 0,
                            "duplicate_skipped_count": 0,
                            "inserted_count": 1,
                        }
                    }
                },
            },
            {
                "id": 22,
                "task_type": "build_l2",
                "status": "done",
                "updated_at": "t22",
                "payload": {
                    "l2_checkpoint_advanced": True,
                    "built_count": 1,
                    "updated_count": 0,
                    "merged_count": 0,
                    "quality_metrics": {},
                },
            },
            {
                "id": 23,
                "task_type": "refresh_persona",
                "status": "done",
                "updated_at": "t23",
                "payload": {
                    "status": "needs_review",
                    "persona_id": 5,
                    "l3_checkpoint_advanced": False,
                    "checkpoint_skip_reason": "needs_review",
                    "quality_metrics": {},
                },
            },
        ]
    )

    outcome = summary["checkpoint_outcome_summary"]
    assert outcome["latest_by_stage"]["l1"]["checkpoint_status"] == "output_advanced"
    assert outcome["latest_by_stage"]["l2"]["checkpoint_status"] == "advanced"
    assert outcome["latest_by_stage"]["l3"]["checkpoint_status"] == "skipped"
    assert outcome["advanced_stages"] == ["l1", "l2"]
    assert outcome["skipped_stages"] == ["l3"]
    assert any("L3 最近没有推进 checkpoint" in item for item in outcome["next_actions"])


def test_build_task_recovery_summary_reports_latest_l2_quality():
    """Demo 摘要应展示最近 L2 场景质量，而不是只显示 build_l2 done。"""
    summary = build_task_recovery_summary(
        [
            {
                "id": 12,
                "task_type": "build_l2",
                "status": "done",
                "updated_at": "t12",
                "payload": {
                    "quality_metrics": {
                        "scene_hint_groups": [
                            {
                                "scene_hint": "中文协作偏好",
                                "memory_ids": [1, 2],
                                "memory_count": 2,
                                "max_priority": 90,
                            },
                            {
                                "scene_hint": "未分组",
                                "memory_ids": [3],
                                "memory_count": 1,
                                "max_priority": 60,
                            },
                        ],
                        "scene_hint_quality_summary": {
                            "status": "partial",
                            "next_action": "improve_l1_scene_hint_coverage",
                            "scene_hint_group_count": 2,
                            "ungrouped_scene_hint_count": 1,
                            "max_scene_hint_group_memory_count": 2,
                            "scene_hint_coverage_rate": 0.6667,
                            "l2_ready": False,
                        },
                        "l2_quality_summary": {
                            "status": "deduped",
                            "next_action": "no_new_scene_needed",
                            "effective_change_count": 0,
                            "built_count": 0,
                            "updated_count": 0,
                            "merged_count": 0,
                            "system_override_count": 1,
                            "prevented_duplicate_create_count": 1,
                            "create_to_update_or_merge_rate": 1.0,
                        },
                        "l2_evolution_summary": {
                            "status": "deduped",
                            "next_action": "keep_existing_scene_block_and_skip_new_create",
                            "tencent_l2_ready": True,
                            "has_update_or_merge": False,
                            "snapshot_ready": True,
                            "projection_written": True,
                            "workspace_has_index": True,
                            "workspace_block_count": 2,
                            "duplicate_prevention_record_count": 1,
                            "checklist": {
                                "l1_scene_hint_groups_ready": False,
                                "l2_can_update_or_merge": True,
                                "snapshot_before_mutation": True,
                                "white_box_projection_written": True,
                                "duplicate_create_guard_active": True,
                            },
                        },
                        "l2_governance_summary": {
                            "status": "merge_recommended",
                            "next_action": "merge_recommended_scene_blocks_before_more_create",
                            "recommended_merge_group_count": 1,
                            "needs_merge": True,
                            "needs_attention": True,
                        },
                    }
                },
            }
        ]
    )

    assert summary["latest_l2_quality"] == {
        "id": 12,
        "status": "done",
        "updated_at": "t12",
        "quality_status": "deduped",
        "next_action": "no_new_scene_needed",
        "effective_change_count": 0,
        "built_count": 0,
        "updated_count": 0,
        "merged_count": 0,
        "system_override_count": 1,
        "prevented_duplicate_create_count": 1,
        "action_mix": "create=0 update=0 merge=0 guard=1",
        "create_to_update_or_merge_rate": 1.0,
        "evolution_status": "deduped",
        "evolution_next_action": "keep_existing_scene_block_and_skip_new_create",
        "tencent_l2_ready": True,
        "has_update_or_merge": False,
        "snapshot_ready": True,
        "projection_written": True,
        "workspace_has_index": True,
        "workspace_block_count": 2,
        "duplicate_prevention_record_count": 1,
        "evolution_checklist": {
            "l1_scene_hint_groups_ready": False,
            "l2_can_update_or_merge": True,
            "snapshot_before_mutation": True,
            "white_box_projection_written": True,
            "duplicate_create_guard_active": True,
        },
        "governance_status": "merge_recommended",
        "governance_next_action": "merge_recommended_scene_blocks_before_more_create",
        "recommended_merge_group_count": 1,
        "needs_merge": True,
        "governance_needs_attention": True,
        "scene_hint_quality_status": "partial",
        "scene_hint_next_action": "improve_l1_scene_hint_coverage",
        "scene_hint_coverage_rate": 0.6667,
        "scene_hint_l2_ready": False,
        "scene_hint_group_count": 2,
        "ungrouped_scene_hint_count": 1,
        "max_scene_hint_group_memory_count": 2,
        "scene_hint_groups": [
            {
                "scene_hint": "中文协作偏好",
                "memory_ids": [1, 2],
                "memory_count": 2,
                "max_priority": 90,
            },
            {
                "scene_hint": "未分组",
                "memory_ids": [3],
                "memory_count": 1,
                "max_priority": 60,
            },
        ],
    }
    assert summary["l2_quality_history"][0]["quality_status"] == "deduped"
    assert any("latest_l2_quality" in item for item in summary["next_actions"])


def test_build_l2_evolution_cards_summarizes_latest_l2_quality():
    """后台任务页应把 L2 可演化状态做成不用展开 JSON 的卡片。"""
    cards = streamlit_app_module._build_l2_evolution_cards(
        {
            "latest_l2_quality": {
                "quality_status": "deduped",
                "next_action": "no_new_scene_needed",
                "evolution_status": "deduped",
                "evolution_next_action": "keep_existing_scene_block_and_skip_new_create",
                "tencent_l2_ready": True,
                "snapshot_ready": True,
                "projection_written": True,
                "governance_status": "merge_recommended",
                "governance_next_action": "merge_recommended_scene_blocks_before_more_create",
                "action_mix": "create=0 update=0 merge=0 guard=1",
            }
        }
    )

    assert [card["label"] for card in cards] == [
        "L2 演化状态",
        "L2 本轮动作",
        "Tencent L2 Ready",
        "Snapshot",
        "Projection",
        "Governance",
    ]
    assert cards[0]["value"] == "deduped"
    assert cards[1]["value"] == "create=0 update=0 merge=0 guard=1"
    assert cards[2]["value"] == "是"
    assert cards[3]["value"] == "ready"
    assert cards[4]["value"] == "written"
    assert cards[5]["value"] == "merge_recommended"


def test_build_task_recovery_summary_reports_latest_l3_quality():
    """Demo 摘要应展示最近 L3 persona 质量，特别是漂移过大需要审核的情况。"""
    summary = build_task_recovery_summary(
        [
            {
                "id": 13,
                "task_type": "refresh_persona",
                "status": "done",
                "updated_at": "t13",
                "payload": {
                    "status": "needs_review",
                    "persona_id": 7,
                    "quality_metrics": {
                        "source_mode": "scenario_primary",
                        "source_decision": "selected_active_l2_scenarios",
                        "selected_scenario_count": 2,
                        "selected_scenario_ids": [7, 8],
                        "selected_scenario_titles": ["中文协作", "存储约束"],
                        "selected_scenario_summaries": [
                            {
                                "id": 7,
                                "title": "中文协作",
                                "evidence_count": 3,
                                "source_memory_ids": [1, 2],
                            }
                        ],
                        "selected_memory_count": 0,
                        "l3_uses_l2_primary": True,
                        "memory_fallback_used": False,
                        "scene_workspace": {
                            "scene_index_exists": True,
                            "scene_block_count": 2,
                            "scene_block_ids": [7, 8],
                            "scene_workspace_error_count": 0,
                        },
                        "persona_drift": {
                            "drift_level": "high",
                            "needs_attention": True,
                        },
                        "skipped_reason": "persona_drift_needs_review",
                        "review_snapshot_path": "/tmp/memo/persona-needs-review.json",
                    },
                    "l3_checkpoint_advanced": False,
                    "checkpoint_skip_reason": "needs_review",
                },
            }
        ]
    )

    assert summary["latest_l3_quality"] == {
        "id": 13,
        "status": "done",
        "updated_at": "t13",
        "quality_status": "needs_review",
        "next_action": "review_persona_snapshot_before_accepting",
        "result_status": "needs_review",
        "source_mode": "scenario_primary",
        "source_decision": "selected_active_l2_scenarios",
        "selected_scenario_count": 2,
        "selected_scenario_ids": [7, 8],
        "selected_scenario_titles": ["中文协作", "存储约束"],
        "selected_scenario_summaries": [
            {
                "id": 7,
                "title": "中文协作",
                "evidence_count": 3,
                "source_memory_ids": [1, 2],
            }
        ],
        "selected_memory_count": 0,
        "l3_uses_l2_primary": True,
        "memory_fallback_used": False,
        "scene_index_exists": True,
        "scene_block_count": 2,
        "scene_block_ids": [7, 8],
        "scene_workspace_error_count": 0,
        "drift_level": "high",
        "drift_needs_attention": True,
        "skipped_reason": "persona_drift_needs_review",
        "review_snapshot_path": "/tmp/memo/persona-needs-review.json",
        "l3_checkpoint_advanced": False,
        "checkpoint_skip_reason": "needs_review",
    }
    assert summary["l3_quality_history"][0]["quality_status"] == "needs_review"
    assert any("latest_l3_quality" in item for item in summary["next_actions"])
    assert any("没有推进 L3 checkpoint" in item for item in summary["next_actions"])


def test_build_l3_persona_cards_summarizes_l2_primary_persona():
    """后台任务页应把 L3 是否来自 L2 场景块做成主功能卡片。"""
    cards = streamlit_app_module._build_l3_persona_cards(
        {
            "latest_l3_quality": {
                "source_mode": "scenario_primary",
                "next_action": "use_active_persona_in_recall",
                "l3_uses_l2_primary": True,
                "selected_scenario_count": 2,
                "selected_scenario_ids": [7, 8],
                "scene_block_count": 3,
                "drift_level": "low",
                "quality_status": "refreshed",
                "l3_checkpoint_advanced": True,
            }
        }
    )

    assert [card["label"] for card in cards] == [
        "L3 来源模式",
        "L2 Primary",
        "Scene Blocks",
        "L2 Evidence",
        "Drift",
        "Checkpoint",
    ]
    assert cards[0]["value"] == "scenario_primary"
    assert cards[1]["value"] == "是"
    assert cards[2]["value"] == "2/3"
    assert cards[3]["value"] == "7,8"
    assert cards[4]["value"] == "low"
    assert cards[5]["value"] == "advanced"


def test_build_shutdown_flush_summary_explains_unsafe_host_shutdown():
    """Demo 应把宿主关闭时未 flush 完的后台任务解释成可读摘要。"""
    summary = build_shutdown_flush_summary(
        [
            {"id": 1, "event_type": "user_message", "content_json": {}},
            {
                "id": 9,
                "event_type": "agent_error",
                "created_at": "2026-07-06 10:00:00",
                "error_message": "MemoHostAdapter shutdown flush 未完成。",
                "content_json": {
                    "stage": "shutdown_flush",
                    "flush_report": {
                        "can_shutdown_safely": False,
                        "task_status_counts": {"running": 1},
                        "active_tasks": [{"id": 3, "task_type": "extract_l1"}],
                        "failed_tasks": [],
                        "warnings": ["仍有后台任务。"],
                        "next_actions": ["保持 RQ worker 运行。"],
                        "actions_executed": ["inspect"],
                        "wait_result": {"completed": False},
                        "pipeline_state": {"pending_conversation_count": 1},
                    },
                },
            },
        ]
    )

    assert summary["has_shutdown_flush_issue"] is True
    assert summary["needs_attention"] is True
    assert summary["event_count"] == 1
    assert summary["latest"]["event_id"] == 9
    assert summary["latest"]["active_task_count"] == 1
    assert summary["latest"]["wait_result"]["completed"] is False
    assert any("RQ worker" in item for item in summary["next_actions"])
    assert any("保持 RQ worker 运行" in item for item in summary["next_actions"])


def test_build_scenario_operation_timeline_explains_l2_actions():
    """Demo 应把 build_l2 的场景操作记录整理成可读时间线。"""
    summary = build_scenario_operation_timeline(
        [
            {
                "id": 7,
                "task_type": "build_l2",
                "status": "done",
                "updated_at": "2026-07-06 10:00:00",
                "payload": {
                    "quality_metrics": {
                        "scenario_action_records": [
                            {
                                "model_action": "create",
                                "effective_action": "update",
                                "reason": "normalized_title_duplicate",
                                "title": "中文协作",
                                "target_scenario_id": 3,
                                "source_memory_ids": [1, 2],
                                "system_overrode_model_action": True,
                            },
                            {
                                "model_action": "create",
                                "effective_action": "create",
                                "reason": "new_scene_created",
                                "title": "项目存储约束",
                                "target_scenario_id": 4,
                                "source_memory_ids": [5, 6],
                                "system_overrode_model_action": False,
                            },
                        ]
                    }
                },
            }
        ]
    )

    assert summary["record_count"] == 2
    assert summary["system_override_count"] == 1
    assert summary["records"][0]["source"] == "memo_tasks_payload"
    assert "系统改为 update" in summary["records"][0]["transition_summary"]
    assert summary["records"][0]["evidence_summary"]["source_memory_count"] == 2


def test_build_scenario_operation_timeline_prefers_operation_table_records():
    """有 scenario_operations 表记录时，Demo 应优先展示正式 L2 操作 ledger。"""
    summary = build_scenario_operation_timeline(
        [
            {
                "id": 7,
                "task_type": "build_l2",
                "status": "done",
                "payload": {
                    "quality_metrics": {
                        "scenario_action_records": [
                            {
                                "model_action": "create",
                                "effective_action": "create",
                                "reason": "old_task_payload",
                                "target_scenario_id": 99,
                                "system_overrode_model_action": False,
                            }
                        ]
                    }
                },
            }
        ],
        operations=[
            {
                "id": 3,
                "model_action": "create",
                "effective_action": "update",
                "reason": "normalized_title_duplicate",
                "target_scenario_id": 8,
                "model_scenario_id": None,
                "source_memory_ids": [1, 2],
                "merge_scenario_ids": [8, 9],
                "absorbed_scenario_ids": [9],
                "operation_payload": {
                    "system_overrode_model_action": True,
                    "title": "中文协作",
                    "absorbed_scenarios": [
                        {
                            "scenario_id": 9,
                            "title": "中文注释旧场景",
                            "summary": "旧场景记录了用户希望中文注释优先。",
                            "source_memory_ids": [3, 4],
                            "evidence_count": 2,
                        }
                    ],
                    "absorbed_snapshot_paths": ["/tmp/memo/snapshots/scenarios/u1/9-before_merge.json"],
                },
                "created_at": "2026-07-06 10:00:00",
            }
        ],
    )

    assert summary["record_count"] == 1
    assert summary["records"][0]["source"] == "scenario_operations"
    assert summary["records"][0]["operation_id"] == 3
    assert summary["records"][0]["target_scenario_id"] == 8
    assert "系统改为 update" in summary["records"][0]["transition_summary"]
    assert summary["records"][0]["evidence_summary"]["next_drilldown"]["memory_ids"] == [1, 2, 3, 4]
    assert summary["records"][0]["evidence_summary"]["absorbed_source_memory_ids"] == [3, 4]
    assert summary["records"][0]["evidence_summary"]["absorbed_scenarios"][0]["scenario_id"] == 9
    assert "中文注释" in summary["records"][0]["evidence_summary"]["absorbed_scenarios"][0]["summary_preview"]
    assert summary["records"][0]["evidence_summary"]["absorbed_snapshot_paths"] == [
        "/tmp/memo/snapshots/scenarios/u1/9-before_merge.json"
    ]
    assert summary["records"][0]["evidence_summary"]["merge_quality_summary"] == {
        "status": "auditable",
        "is_auditable": True,
        "absorbed_scenario_count": 1,
        "absorbed_detail_count": 1,
        "absorbed_source_memory_count": 2,
        "absorbed_snapshot_count": 1,
        "missing": [],
        "next_action": "merge 具备旧状态、证据和 snapshot，可沿 scenario_ids/memory_ids 下钻检查。",
    }
    assert "纠偏为 update" in summary["records"][0]["drift_hint"]
    assert summary["system_override_count"] == 1
    assert summary["by_effective_action"] == {"update": 1}
    assert summary["by_reason"]["normalized_title_duplicate"] == 1
    assert summary["records"][0]["effective_action"] == "update"
    assert summary["needs_attention"] is True
    assert any("系统纠偏" in item for item in summary["next_actions"])


def test_scenario_operation_timeline_marks_incomplete_merge_audit():
    """merge 缺少旧状态或 snapshot 时，Demo 应明确提示审计链不完整。"""
    summary = build_scenario_operation_timeline(
        [],
        operations=[
            {
                "id": 4,
                "model_action": "merge",
                "effective_action": "merge",
                "reason": "merge_primary_scenario_id",
                "target_scenario_id": 8,
                "source_memory_ids": [1, 2],
                "merge_scenario_ids": [8, 9],
                "absorbed_scenario_ids": [9],
                "operation_payload": {
                    "system_overrode_model_action": False,
                    "title": "中文协作",
                },
                "created_at": "2026-07-06 10:05:00",
            }
        ],
    )

    merge_quality = summary["records"][0]["evidence_summary"]["merge_quality_summary"]

    assert merge_quality["status"] == "incomplete"
    assert merge_quality["is_auditable"] is False
    assert merge_quality["missing"] == [
        "absorbed_scenario_old_state",
        "absorbed_source_memory_ids",
        "absorbed_snapshot_paths",
    ]
    assert "审计信息不完整" in merge_quality["next_action"]


def test_list_projection_files_for_debug_reads_white_box_files(monkeypatch, tmp_path):
    """白盒投影面板应能读取 scenario/persona/recall/snapshot 文件预览。"""
    monkeypatch.setattr("demo.debug_snapshot.get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    monkeypatch.setattr("app.adapters.task_context.get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))

    (tmp_path / "scenario_blocks" / "u1").mkdir(parents=True)
    (tmp_path / "persona" / "u1").mkdir(parents=True)
    (tmp_path / "recall_traces" / "u1" / "s1").mkdir(parents=True)
    (tmp_path / "task_context" / "u1" / "s1" / "refs").mkdir(parents=True)
    (tmp_path / "snapshots" / "scenarios" / "u1").mkdir(parents=True)
    (tmp_path / "snapshots" / "personas" / "u1").mkdir(parents=True)

    (tmp_path / "scenario_blocks" / "u1" / "scene_index.json").write_text(
        json.dumps(
            {
                "active_count": 1,
                "scenarios": [
                    {
                        "scenario_id": 12,
                        "title": "coding",
                        "scenario_type": "preference",
                        "heat": 3,
                        "evidence_count": 2,
                        "markdown_path": str(tmp_path / "scenario_blocks" / "u1" / "coding.md"),
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "scenario_blocks" / "u1" / "coding.md").write_text(
        "# coding\n\n- scenario_id: 12\n\n## Summary\n\n中文注释偏好",
        encoding="utf-8",
    )
    (tmp_path / "persona" / "u1" / "persona.md").write_text("# persona\n解释简洁", encoding="utf-8")
    (tmp_path / "recall_traces" / "u1" / "s1" / "trace.md").write_text("# trace\n命中 scenario", encoding="utf-8")
    (tmp_path / "task_context" / "u1" / "s1" / "task_graph.mmd").write_text("flowchart TD\n  a[tool]\n", encoding="utf-8")
    (tmp_path / "task_context" / "u1" / "s1" / "refs" / "tool.md").write_text("# tool\n大结果", encoding="utf-8")
    (tmp_path / "snapshots" / "scenarios" / "u1" / "before.json").write_text(
        json.dumps(
            {
                "before": {
                    "id": 12,
                    "title": "coding",
                    "summary": "旧的英文注释偏好",
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "snapshots" / "personas" / "u1" / "before.json").write_text(
        json.dumps(
            {
                "before": {"content": "旧 persona：回答可以详细展开。"},
                "payload": {
                    "review_required": True,
                    "proposed_content": "候选 persona：回答风格大幅变化。",
                    "persona_drift": {"drift_level": "high"},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = list_projection_files_for_debug(user_id="u1", session_id="s1")

    assert result["scene_index"]["name"] == "scene_index.json"
    assert result["scene_index"]["download_file_name"] == "scene_index.json"
    assert result["scene_index"]["download_mime"] == "application/json"
    assert "active_count" in result["scene_index"]["preview"]
    assert result["scene_navigation"]["has_navigation"] is True
    assert result["scene_navigation"]["top_scenarios"][0]["scenario_id"] == 12
    assert result["scene_navigation"]["by_type"]["preference"][0]["title"] == "coding"
    assert "[12] coding" in result["scene_navigation"]["context_block"]
    assert result["scenario_blocks"][0]["name"] == "coding.md"
    assert result["scenario_blocks"][0]["download_mime"] == "text/markdown"
    assert "中文注释偏好" in result["scenario_blocks"][0]["preview"]
    assert result["persona"]["name"] == "persona.md"
    assert "解释简洁" in result["persona"]["preview"]
    assert result["recall_traces"][0]["name"] == "trace.md"
    assert result["task_context_graph"]["name"] == "task_graph.mmd"
    assert result["task_context_graph"]["download_mime"] == "text/plain"
    assert result["task_context_refs"][0]["name"] == "tool.md"
    assert result["task_context_summary"]["has_offload"] is True
    assert result["task_context_summary"]["ref_count"] == 1
    assert result["scenario_snapshots"][0]["name"] == "before.json"
    assert result["scenario_snapshots"][0]["kind"] == "scenario"
    assert "scenario-rollback" in result["scenario_snapshots"][0]["rollback_execute_command"]
    assert result["persona_snapshots"][0]["name"] == "before.json"
    assert result["persona_snapshots"][0]["kind"] == "persona"
    assert result["persona_snapshots"][0]["is_persona_review"] is True
    assert result["persona_snapshots"][0]["review_drift_level"] == "high"
    assert "候选 persona" in result["persona_snapshots"][0]["review_proposed_preview"]
    assert "persona-review --action accept" in result["persona_snapshots"][0]["persona_review_accept_command"]
    assert "persona-review --action reject" in result["persona_snapshots"][0]["persona_review_reject_command"]
    assert "persona-rollback" in result["persona_snapshots"][0]["rollback_execute_command"]
    assert result["snapshot_diffs"][0]["kind"] == "scenario"
    assert "--- before/before.json" in result["snapshot_diffs"][0]["diff"]
    assert "+++ current/coding.md" in result["snapshot_diffs"][0]["diff"]
    assert "旧的英文注释偏好" in result["snapshot_diffs"][0]["diff"]
    assert "中文注释偏好" in result["snapshot_diffs"][0]["diff"]
    assert any(item["kind"] == "persona" and "旧 persona" in item["diff"] for item in result["snapshot_diffs"])


def test_task_context_offloads_large_payload_and_keeps_small_payload(monkeypatch, tmp_path):
    """短期大 payload 应写 refs 和任务图，小 payload 仍直接保留。"""
    monkeypatch.setattr("app.adapters.task_context.get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))

    small = {"items": ["short"]}
    large = {"items": ["x" * 2000]}

    assert maybe_offload_task_payload(
        user_id="u1",
        session_id="s1",
        event_type="tool_result",
        actor="search",
        payload=small,
        threshold=1000,
    ) == small

    result = maybe_offload_task_payload(
        user_id="u1",
        session_id="s1",
        event_type="tool_result",
        actor="search",
        payload=large,
        threshold=50,
    )

    assert result["offloaded"] is True
    assert Path(result["result_ref"]).exists()
    assert Path(result["task_graph_ref"]).exists()
    assert Path(result["task_events_ref"]).exists()
    assert "payload_preview" in result
    assert "content_hash" in result
    assert result["original_estimated_tokens"] > 0
    assert result["estimated_tokens_saved"] > 0
    assert result["token_estimator"] in {"tiktoken", "heuristic_cjk_char_plus_non_cjk_chars_div_4"}
    assert "token_estimator_is_exact" in result

    summary = build_task_context_summary(user_id="u1", session_id="s1")

    assert summary["has_offload"] is True
    assert summary["node_count"] == 1
    assert summary["ref_count"] == 1
    assert summary["task_event_count"] == 1
    assert summary["latest_task_events"][0]["node_id"] == result["node_id"]
    assert summary["latest_task_events"][0]["event"] == "offload_payload"
    assert summary["latest_task_events"][0]["original_estimated_tokens"] == result["original_estimated_tokens"]
    assert summary["token_tracker"]["total_original_estimated_tokens"] == result["original_estimated_tokens"]
    assert summary["token_tracker"]["total_original_chars"] == result["original_length"]
    assert summary["token_tracker"]["estimator_counts"][result["token_estimator"]] == 1
    assert summary["token_tracker"]["latest_token_estimators"] == [result["token_estimator"]]
    assert summary["l15_boundary"]["stage"] == "compact_short_term"
    assert summary["l15_boundary"]["should_delay_l1"] is True
    assert summary["l15_boundary"]["should_inject_task_graph"] is True
    assert summary["has_mermaid_graph"] is True
    assert "flowchart TD" in summary["mermaid_preview"]
    assert summary["latest_nodes"][0]["node_id"] == result["node_id"]
    assert summary["drilldown_index"][0]["node_id"] == result["node_id"]
    assert summary["drilldown_index"][0]["ref_exists"] is True
    assert "Payload" in summary["drilldown_index"][0]["ref_preview"]
    assert any("node_id" in item for item in summary["next_actions"])


def test_l15_boundary_decision_explains_idle_and_small_offload():
    """L1.5 边界判断要能区分无 offload 和小规模 offload。"""

    idle = build_l15_boundary_decision(
        has_offload=False,
        node_count=0,
        ref_count=0,
        task_event_count=0,
        total_original_tokens=0,
        latest_events=[],
    )

    assert idle["stage"] == "idle"
    assert idle["should_delay_l1"] is False
    assert idle["auto_extract_allowed"] is True

    small = build_l15_boundary_decision(
        has_offload=True,
        node_count=1,
        ref_count=1,
        task_event_count=1,
        total_original_tokens=100,
        latest_events=[{"event_type": "assistant_message"}],
    )

    assert small["stage"] == "ready_for_l1_review"
    assert small["should_delay_l1"] is False
    assert small["auto_extract_allowed"] is True
    assert small["should_inject_task_graph"] is True

    compact = build_l15_boundary_decision(
        has_offload=True,
        node_count=3,
        ref_count=3,
        task_event_count=3,
        total_original_tokens=5000,
        latest_events=[{"event_type": "tool_result"}],
        latest_offload_age_seconds=60,
    )

    assert compact["stage"] == "compact_short_term"
    assert compact["should_delay_l1"] is True
    assert compact["auto_extract_allowed"] is False
    assert compact["resume_after_seconds"] > 0

    resumed = build_l15_boundary_decision(
        has_offload=True,
        node_count=3,
        ref_count=3,
        task_event_count=3,
        total_original_tokens=5000,
        latest_events=[{"event_type": "tool_result"}],
        latest_offload_age_seconds=60 * 60,
    )

    assert resumed["stage"] == "ready_for_l1_after_cooldown"
    assert resumed["should_delay_l1"] is False
    assert resumed["auto_extract_allowed"] is True
    assert resumed["resume_after_seconds"] == 0


def test_task_context_token_counter_reports_estimator(monkeypatch):
    """短期 offload token 统计应说明自己是 tokenizer 精算还是 fallback。"""

    class FakeEncoder:
        def encode(self, text):
            return ["tok"] * max(1, len(text) // 2)

    monkeypatch.setattr("app.adapters.task_context._get_token_encoder", lambda: FakeEncoder())

    exact = estimate_task_context_tokens("abcdef")

    assert exact["tokens"] == 3
    assert exact["estimator"] == "tiktoken"
    assert exact["is_exact"] is True

    monkeypatch.setattr("app.adapters.task_context._get_token_encoder", lambda: None)

    fallback = estimate_task_context_tokens("中文abc")

    assert fallback["tokens"] > 0
    assert fallback["estimator"] == "heuristic_cjk_char_plus_non_cjk_chars_div_4"
    assert fallback["is_exact"] is False


def test_collect_drilldown_ids_from_trace_state_and_snapshot():
    """精确下钻面板应能从 trace/state/snapshot 自动收集可点击 id。"""
    trace = {
        "selected_memories": [{"id": 1}, {"memory_id": 2}],
        "selected_summaries": [{"event_id": 10}],
        "selected_conversations": [
            {
                "event_id": "evt-2",
                "attachment_refs": [{"attachment_id": "att-1"}],
            }
        ],
        "vector_hits": [{"doc_type": "conversation_summary", "sql_id": 11}],
    }
    graph_state = {
        "recalled_memories": [SimpleNamespace(id=3)],
        "recalled_scenarios": [SimpleNamespace(id=4)],
        "recalled_persona": SimpleNamespace(id=5),
    }
    snapshot = {
        "memories": [{"id": 6}],
        "scenarios": [{"id": 7}],
        "persona": {"id": 8},
        "events": [{"id": 12}],
        "attachments": [{"attachment_id": "att-2"}],
    }

    result = streamlit_app_module._collect_drilldown_ids(trace, graph_state, snapshot)

    assert result["memory"] == [1, 2, 3, 6]
    assert result["scenario"] == [4, 7]
    assert result["persona"] == [5, 8]
    assert result["event"] == [10, "evt-2", 11, 12]
    assert result["attachment"] == ["att-1", "att-2"]


def test_run_drilldown_calls_matching_service_method(monkeypatch):
    """页面下钻应调用 MemoService 对应接口，而不是直接读内部表。"""
    calls: list[tuple[str, object]] = []

    class FakeMemoOpsService:
        async def drill_down_memory(self, *, user_id, memory_id):
            calls.append((user_id, memory_id))
            return {"tool": "memo_drill_down_memory", "memory_id": memory_id}

    monkeypatch.setattr(streamlit_app_module, "MemoOpsService", FakeMemoOpsService)
    monkeypatch.setattr(
        streamlit_app_module,
        "st",
        SimpleNamespace(session_state=SimpleNamespace(user_id="u1")),
    )

    result = streamlit_app_module._run_drilldown("memory", "12")

    assert result["tool"] == "memo_drill_down_memory"
    assert calls == [("u1", 12)]
