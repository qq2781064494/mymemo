"""诊断导出脚本测试：先覆盖脱敏和序列化这些不依赖外部服务的部分。"""

from __future__ import annotations

from types import SimpleNamespace

from scripts.export_diagnostic import _build_rollback_preview_summary
from scripts.export_diagnostic import _build_projection_index
from scripts.export_diagnostic import _redact_text
from scripts.export_diagnostic import _row_to_dict
from scripts.export_diagnostic import build_rollback_preview_markdown
from scripts.export_diagnostic import build_diagnostic_markdown
from scripts import export_diagnostic as export_diagnostic_module
from scripts.export_diagnostic import build_diagnostic_summary


def test_export_diagnostic_redacts_secrets_and_home_path():
    """诊断包不能直接泄露 API key、密码和完整本机 home 路径。"""
    text = 'OPENAI_API_KEY="sk-testabcdefghijklmnop" password=123456 path=/Users/weijiaxin/tmp/a.txt'

    redacted = _redact_text(text)

    # 诊断包最底线是可分享，所以 API key、密码、本机 home 路径都不能原样保留。
    assert "sk-test" not in redacted
    assert "123456" not in redacted
    assert "/Users/weijiaxin" not in redacted
    assert "***REDACTED" in redacted


def test_export_diagnostic_row_to_dict_redacts_nested_payload():
    """ORM 行转字典时也要递归脱敏 JSON payload。"""
    row = SimpleNamespace(
        id=1,
        payload={"api_key": "sk-testabcdefghijklmnop", "nested": {"password": "abcdef"}},
    )

    payload = _row_to_dict(row, ["id", "payload"])

    # 行转字典时也要递归清洗嵌套 JSON，否则导出 ORM payload 仍可能把密钥带出去。
    assert payload["id"] == 1
    assert "sk-test" not in str(payload)
    assert "abcdef" not in str(payload)


def test_build_diagnostic_summary_highlights_pipeline_and_quality_metrics(monkeypatch):
    """诊断摘要要能一眼看出卡住的任务、失败阶段和最近质量指标。"""
    monkeypatch.setattr(
        export_diagnostic_module,
        "build_retrieval_backend_report",
        lambda: {
            "strategy": "hybrid",
            "keyword_backend": "like_bm25",
            "keyword_backend_label": "SQL LIKE candidate fetch + local BM25 rerank",
            "readiness": "fallback_keyword_lane",
            "vector_lane": {"enabled": True, "backend": "milvus", "top_k": 20, "collection": "memo_vector_docs"},
            "keyword_lane": {
                "enabled": True,
                "backend": "like_bm25",
                "description": "SQL LIKE candidate fetch + local BM25 rerank",
            },
            "fusion": {"enabled": True, "method": "RRF", "rrf_k": 60},
            "next_actions": ["关键词 lane 仍是 LIKE 候选 + 本地 BM25；下一步可接 MySQL FULLTEXT 或独立 BM25。"],
        },
    )
    rows = {
        "conversations": [{"embedding_status": "done"}],
        "memory_events": [
            {"event_type": "user_message", "summary_status": "pending"},
            {"event_type": "assistant_message", "summary_status": "done"},
            {
                "id": 99,
                "event_type": "agent_error",
                "session_id": "s1",
                "turn_id": None,
                "summary_status": "not_needed",
                "created_at": "2026-01-01 00:03:00",
                "error_message": "MemoHostAdapter shutdown flush 未完成。",
                "content_json": {
                    "stage": "shutdown_flush",
                    "flush_report": {
                        "can_shutdown_safely": False,
                        "task_status_counts": {"running": 1},
                        "active_tasks": [{"id": 10, "task_type": "build_l2"}],
                        "failed_tasks": [],
                        "warnings": ["存在未完成任务。"],
                        "next_actions": ["等待 worker 消费 running/queued 任务。"],
                        "actions_executed": ["inspect"],
                        "pipeline_state": {"last_failed_stage": "build_l2"},
                    },
                },
            },
            {
                "id": 100,
                "event_type": "system_message",
                "source": "worker",
                "session_id": "__worker__",
                "turn_id": None,
                "summary_status": "not_needed",
                "created_at": "2026-01-01 00:04:30",
                "content_json": {
                    "worker_recovery_report": {
                        "reason": "worker_restarted",
                        "scope": {"user_id": None, "session_id": None},
                        "recovered_count": 1,
                        "task_ids": [12],
                        "requeued_count": 1,
                        "requeued_task_ids": [13],
                        "next_actions": ["查看 memo_tasks。"],
                    }
                },
            },
        ],
        "attachments": [{"attachment_type": "document"}],
        "event_attachments": [],
        "event_chunks": [
            {"chunk_type": "raw"},
            {"chunk_type": "summary"},
        ],
        "memories": [
            {"memory_type": "preference", "embedding_status": "done"},
            {"memory_type": "constraint", "embedding_status": "pending"},
        ],
        "scenarios": [
            {
                "id": 1,
                "title": "项目存储约束",
                "status": "active",
                "scenario_type": "project_constraint",
                "evidence_count": 1,
                "last_touched_at": None,
                "embedding_status": "done",
            },
            {
                "id": 2,
                "title": "旧项目存储约束",
                "status": "merged",
                "scenario_type": "project_constraint",
                "evidence_count": 3,
                "last_touched_at": "2026-01-01 00:00:00",
                "embedding_status": "done",
            },
        ],
        "scenario_operations": [
            {
                "id": 3,
                "user_id": "u1",
                "session_id": "s1",
                "model_action": "create",
                "effective_action": "update",
                "reason": "normalized_title_duplicate",
                "target_scenario_id": 1,
                "model_scenario_id": None,
                "source_memory_ids": [1, 2],
                "merge_scenario_ids": [],
                "absorbed_scenario_ids": [],
                "operation_payload": {
                    "title": "项目存储约束",
                    "system_overrode_model_action": True,
                },
                "created_at": "2026-01-01 00:02:30",
            }
        ],
        "personas": [{"status": "active", "embedding_status": "done"}],
        "memo_tasks": [
            {
                "id": 9,
                "task_type": "extract_l1",
                "status": "done",
                "updated_at": "2026-01-01 00:00:00",
                "payload": {"quality_metrics": {"inserted_count": 2, "duplicate_skipped_count": 1}},
                "error_message": None,
            },
            {
                "id": 10,
                "task_type": "build_l2",
                "status": "failed",
                "updated_at": "2026-01-01 00:01:00",
                "payload": {
                    "quality_metrics": {
                        "scenario_action_summary": {
                            "total": 1,
                            "system_override_count": 1,
                            "by_effective_action": {"update": 1},
                            "by_reason": {"normalized_title_duplicate": 1},
                        }
                    }
                },
                "error_message": "bad json",
            },
            {
                "id": 12,
                "task_type": "extract_l1",
                "status": "running",
                "updated_at": "2026-01-01 00:04:00",
                "payload": {"user_id": "u1", "session_id": "s1", "stage": "extract_l1"},
                "error_message": None,
            },
            {
                "id": 13,
                "task_type": "embed_memory",
                "status": "queued",
                "updated_at": "2026-01-01 00:05:00",
                "payload": {"user_id": "u1", "session_id": "s1", "memory_id": 1},
                "error_message": None,
            },
            {
                "id": 14,
                "task_type": "reindex_vectors",
                "status": "failed",
                "updated_at": "2026-01-01 00:06:00",
                "payload": {"user_id": "u1", "session_id": "s1", "doc_type": "all"},
                "error_message": "milvus unavailable",
            },
            {
                "id": 15,
                "task_type": "build_l2",
                "status": "done",
                "updated_at": "2026-01-01 00:07:00",
                "payload": {
                    "l2_checkpoint_advanced": False,
                    "checkpoint_skip_reason": "no_effective_changes",
                    "built_count": 0,
                    "updated_count": 0,
                    "merged_count": 0,
                    "source_memory_ids": [1, 2],
                },
                "error_message": None,
            },
            {
                "id": 11,
                "task_type": "refresh_persona",
                "status": "done",
                "updated_at": "2026-01-01 00:02:00",
                "payload": {
                    "quality_metrics": {
                        "persona_drift": {
                            "has_previous_persona": True,
                            "similarity": 0.2,
                            "length_delta_ratio": 1.1,
                            "drift_level": "high",
                            "needs_attention": True,
                        }
                    }
                },
                "error_message": None,
            },
        ],
        "pipeline_states": [
            {
                "id": 1,
                "session_id": "s1",
                "conversation_count": 6,
                "pending_conversation_count": 2,
                "last_l1_event_id": 88,
                "last_l1_turn_id": "turn-2",
                "last_l1_memory_id": 10,
                "last_l2_memory_id": 10,
                "last_l2_scenario_id": None,
                "last_l3_scenario_id": None,
                "last_persona_id": None,
                "last_failed_stage": "build_l2",
                "last_error_message": "bad json",
                "updated_at": "2026-01-01 00:01:00",
            }
        ],
        "vector_documents": [
            {"doc_id": "memory:1", "doc_type": "memory", "session_id": "s1"},
            {"doc_id": "scenario:1", "doc_type": "scenario", "session_id": "s1"},
        ],
        "_playback_history": [
            {
                "created_at": "2026-01-01T00:00:00",
                "user_id": "u1",
                "session_id": "playback-old",
                "quality_gate_status": "pass",
                "quality_gate_reasons": [],
                "quality_gate_warnings": [],
                "recall_trace_missing_count": 0,
                "recall_trace_available_count": 2,
            },
            {
                "created_at": "2026-01-02T00:00:00",
                "user_id": "u1",
                "session_id": "playback-new",
                "quality_gate_status": "fail",
                "quality_gate_reasons": ["存在空召回：1 次。"],
                "quality_gate_warnings": ["存在重复 L2 场景标题：1 个。", "存在缺失 recall trace：1 次。"],
                "recall_trace_missing_count": 1,
                "recall_trace_available_count": 1,
            },
        ],
        "_task_context_summary": {
            "has_offload": True,
            "node_count": 1,
            "ref_count": 1,
            "task_event_count": 1,
            "l15_boundary": {
                "stage": "compact_short_term",
                "should_delay_l1": True,
                "should_inject_task_graph": True,
                "auto_extract_allowed": False,
                "resume_after_seconds": 600,
            },
            "token_tracker": {
                "total_original_estimated_tokens": 321,
                "estimator_counts": {"tiktoken": 1},
                "exact_event_count": 1,
                "fallback_event_count": 0,
            },
        },
        "_projection_index": {
            "recall_traces": [
                {
                    "relative_path": "recall_traces/trace.md",
                    "updated_at": "2026-01-01T00:08:00",
                    "size_bytes": 128,
                    "preview": "# Recall Trace\n- route: scenario_query",
                }
            ],
            "scenario_blocks": [{"relative_path": "scenario_blocks/scene.md"}],
            "persona": [{"relative_path": "persona/persona.md"}],
            "task_context": [],
        },
    }

    summary = build_diagnostic_summary(rows)

    assert summary["health_flags"]["has_failed_tasks"] is True
    assert summary["health_flags"]["has_pipeline_failures"] is True
    assert summary["health_flags"]["has_pending_summaries"] is True
    assert summary["health_flags"]["has_active_scenarios"] is True
    assert summary["health_flags"]["has_active_persona"] is True
    assert summary["health_flags"]["has_shutdown_flush_issue"] is True
    assert summary["health_flags"]["has_worker_recovery_events"] is True
    assert summary["health_flags"]["has_task_context_offload"] is True
    assert summary["health_flags"]["has_l2_checkpoint_skips"] is True
    assert summary["health_flags"]["has_playback_trace_gaps"] is True
    assert summary["event_type_counts"]["user_message"] == 1
    assert summary["shutdown_flush_diagnostics"]["event_count"] == 1
    assert summary["shutdown_flush_diagnostics"]["latest"]["event_id"] == 99
    assert summary["shutdown_flush_diagnostics"]["latest"]["active_task_count"] == 1
    assert summary["shutdown_flush_diagnostics"]["latest"]["next_actions"] == ["等待 worker 消费 running/queued 任务。"]
    assert summary["worker_recovery_diagnostics"]["event_count"] == 1
    assert summary["worker_recovery_diagnostics"]["latest"]["reason"] == "worker_restarted"
    assert summary["worker_recovery_diagnostics"]["latest"]["task_ids"] == [12]
    assert summary["worker_recovery_diagnostics"]["latest"]["requeued_task_ids"] == [13]
    assert summary["chunk_type_counts"]["raw"] == 1
    assert summary["memory_type_counts"]["constraint"] == 1
    assert summary["task_status_counts"]["failed"] == 2
    assert summary["latest_quality_metrics"]["extract_l1"]["quality_metrics"]["inserted_count"] == 2
    assert summary["latest_quality_metrics"]["build_l2"]["quality_metrics"]["scenario_action_summary"]["system_override_count"] == 1
    assert summary["latest_quality_metrics"]["refresh_persona"]["quality_metrics"]["persona_drift"]["drift_level"] == "high"
    assert summary["scenario_inflation_diagnostics"]["low_evidence_count"] == 1
    assert summary["scenario_inflation_diagnostics"]["needs_attention"] is True
    assert summary["scenario_operation_timeline"]["record_count"] == 1
    assert summary["scenario_operation_timeline"]["records"][0]["source"] == "scenario_operations"
    assert "系统改为 update" in summary["scenario_operation_timeline"]["records"][0]["transition_summary"]
    assert summary["scenario_operation_timeline"]["records"][0]["evidence_summary"]["next_drilldown"]["memory_ids"] == [1, 2]
    assert summary["pipeline_checkpoint_snapshot"][0]["last_l1_event_id"] == 88
    assert summary["pipeline_checkpoint_snapshot"][0]["last_l1_turn_id"] == "turn-2"
    assert summary["pipeline_checkpoint_snapshot"][0]["last_l2_memory_id"] == 10
    assert summary["pipeline_stage_snapshots"][0]["session_id"] == "s1"
    assert summary["pipeline_stage_snapshots"][0]["stages"]["l1"]["status"] == "ready"
    assert summary["pipeline_stage_snapshots"][0]["stages"]["l2"]["status"] == "failed"
    assert summary["pipeline_stage_snapshots"][0]["checkpoint"]["l1_last_event_id"] == 88
    assert summary["pipeline_stage_snapshots"][0]["task_stage_status"]["stages"]["embedding"]["status"] == "active"
    assert summary["pipeline_stage_snapshots"][0]["task_stage_status"]["stages"]["reindex"]["status"] == "failed"
    assert summary["pipeline_stage_snapshots"][0]["task_stage_status"]["stages"]["reindex"]["latest_error_message"] == "milvus unavailable"
    assert summary["pipeline_stage_snapshots"][0]["blocking_summary"]["blocking_stage"] == "reindex"
    assert summary["pipeline_stage_snapshots"][0]["blocking_summary"]["severity"] == "error"
    assert any(action["stage"] == "l2" for action in summary["pipeline_stage_snapshots"][0]["retry_actions"])
    assert summary["pipeline_failures"][0]["last_failed_stage"] == "build_l2"
    assert summary["pipeline_failures"][0]["last_l1_event_id"] == 88
    assert summary["stuck_tasks"][0]["task_type"] == "build_l2"
    assert summary["pipeline_recovery_plan"][0]["task_id"] == 10
    assert summary["pipeline_recovery_plan"][0]["recovery_action"] == "manual_fix_then_retry"
    assert summary["pipeline_recovery_plan"][1]["task_id"] == 12
    assert summary["pipeline_recovery_plan"][1]["recovery_action"] == "mark_failed_then_retry_if_needed"
    assert "--user-id u1 --session-id s1" in summary["pipeline_recovery_plan"][1]["recommended_command"]
    assert summary["l2_checkpoint_skips"][0]["task_id"] == 15
    assert summary["l2_checkpoint_skips"][0]["checkpoint_skip_reason"] == "no_effective_changes"
    assert summary["retention_policy_snapshot"]["truth_sources"]["memory_events"]
    assert summary["retention_policy_snapshot"]["hot_indexes"]["milvus_vectors"]
    assert summary["lifecycle_impact_preview"]["scope_inferred_from_export"] == "session"
    assert summary["lifecycle_impact_preview"]["vector_docs_counted"] == 2
    assert summary["lifecycle_impact_preview"]["cleanup_dry_run"]["deletes_mysql_truth"] is True
    assert summary["lifecycle_impact_preview"]["archive_dry_run"]["mysql_truth_preserved"] is True
    assert summary["playback_history_summary"]["available"] is True
    assert summary["playback_history_summary"]["record_count"] == 2
    assert summary["playback_history_summary"]["status_counts"]["fail"] == 1
    assert summary["playback_history_summary"]["latest"]["session_id"] == "playback-new"
    assert summary["playback_history_summary"]["recent_failures"][0]["reasons"] == ["存在空召回：1 次。"]
    assert summary["playback_history_summary"]["recall_trace_missing_total"] == 1
    assert summary["playback_history_summary"]["recall_trace_available_total"] == 3
    assert summary["playback_history_summary"]["latest_recall_trace_missing_count"] == 1
    assert summary["retrieval_backend_report"]["readiness"] == "fallback_keyword_lane"
    assert summary["retrieval_backend_report"]["keyword_backend"] == "like_bm25"
    assert summary["projection_readability_summary"]["file_counts"]["recall_traces"] == 1
    assert summary["projection_readability_summary"]["latest_recall_traces"][0]["relative_path"] == "recall_traces/trace.md"
    assert summary["task_context_summary"]["token_tracker"]["total_original_estimated_tokens"] == 321
    assert summary["task_context_summary"]["token_tracker"]["estimator_counts"]["tiktoken"] == 1
    assert summary["task_context_summary"]["l15_boundary"]["stage"] == "compact_short_term"
    assert summary["task_context_summary"]["l15_boundary"]["should_delay_l1"] is True
    assert summary["task_context_summary"]["l15_boundary"]["auto_extract_allowed"] is False
    action_text = " ".join(item["action"] for item in summary["diagnostic_actions"])
    assert "memo_tasks.error_message" in action_text
    assert "pipeline_failures.last_failed_stage" in action_text
    assert "shutdown flush" in action_text
    assert "worker recovery" in action_text
    assert "scenario_action_records" in action_text
    assert "Persona 本轮漂移较大" in action_text
    assert "LIKE 候选 + 本地 BM25" in action_text
    assert "RECALL_TRACE_ENABLED" in action_text
    assert "recall_trace_path" in action_text

    markdown = build_diagnostic_markdown(summary)
    assert "## Retrieval Backend" in markdown
    assert "fallback_keyword_lane" in markdown
    assert "RRF enabled=True" in markdown
    assert "## Pipeline Checkpoint" in markdown
    assert "## Pipeline Stage State" in markdown
    assert "## Pipeline Recovery Plan" in markdown
    assert "## L2 Checkpoint Skips" in markdown
    assert "no_effective_changes" in markdown
    assert "## Worker Recovery Audit" in markdown
    assert "worker_restarted" in markdown
    assert "## L2 Scene Timeline" in markdown
    assert "系统改为 update" in markdown
    assert "## Short-term Offload" in markdown
    assert "## Playback Quality Trend" in markdown
    assert "## Projection Navigation" in markdown
    assert "## Latest Recall Traces" in markdown
    assert "recall_traces/trace.md" in markdown
    assert "tiktoken" in markdown
    assert "compact_short_term" in markdown
    assert "600" in markdown
    assert "playback-new" in markdown
    assert "trace_missing_total" in markdown
    assert "failed" in markdown
    assert "mark_failed_then_retry_if_needed" in markdown
    assert "turn-2" in markdown
    assert "build_l2" in markdown
    assert "memo_tasks" in markdown


def test_build_projection_index_lists_markdown_and_redacts_preview(tmp_path):
    """诊断导出要能列出白盒投影文件，并避免预览泄露密钥和本机路径。"""
    projection_dir = tmp_path / "projections"
    recall_dir = projection_dir / "recall_traces"
    scenario_dir = projection_dir / "scenario_blocks"
    scenario_snapshot_dir = projection_dir / "snapshots" / "scenarios" / "u1"
    task_context_dir = projection_dir / "task_context"
    recall_dir.mkdir(parents=True)
    scenario_dir.mkdir(parents=True)
    scenario_snapshot_dir.mkdir(parents=True)
    task_context_dir.mkdir(parents=True)
    (recall_dir / "trace.md").write_text(
        "OPENAI_API_KEY=sk-testabcdefghijklmnop\npath=/Users/weijiaxin/private/file.txt",
        encoding="utf-8",
    )
    (scenario_dir / "scene.md").write_text("# 场景\n\nmemo 项目存储约束。", encoding="utf-8")
    (scenario_snapshot_dir / "snapshot.json").write_text('{"before":{"id":1}}', encoding="utf-8")
    (task_context_dir / "task_graph.mmd").write_text("flowchart TD\n  n1[tool]\n", encoding="utf-8")
    (task_context_dir / "task_events.jsonl").write_text('{"node_id":"n1"}\n', encoding="utf-8")

    index = _build_projection_index(projection_dir)

    assert index["recall_traces"][0]["relative_path"] == "recall_traces/trace.md"
    assert index["scenario_blocks"][0]["relative_path"] == "scenario_blocks/scene.md"
    assert {item["relative_path"] for item in index["task_context"]} >= {
        "task_context/task_graph.mmd",
        "task_context/task_events.jsonl",
    }
    assert index["scenario_snapshots"][0]["relative_path"] == "snapshots/scenarios/u1/snapshot.json"
    assert "sk-test" not in index["recall_traces"][0]["preview"]
    assert "/Users/weijiaxin" not in index["recall_traces"][0]["preview"]
    assert index["persona"] == []


def test_build_rollback_preview_summary_reports_scenario_diff_and_persona_risk(tmp_path):
    """诊断包要能在不执行回滚时说明 L2 snapshot 会改哪些字段、是否影响 active persona。"""
    projection_dir = tmp_path / "projections"
    scenario_snapshot_dir = projection_dir / "snapshots" / "scenarios" / "u1"
    persona_snapshot_dir = projection_dir / "snapshots" / "personas" / "u1"
    scenario_snapshot_dir.mkdir(parents=True)
    persona_snapshot_dir.mkdir(parents=True)
    (scenario_snapshot_dir / "scenario.json").write_text(
        """
        {
          "reason": "before_update",
          "before": {
            "id": 7,
            "user_id": "u1",
            "session_id": "s1",
            "title": "旧场景",
            "summary": "旧摘要",
            "scenario_type": "project_constraint",
            "heat": 2,
            "evidence_count": 3,
            "status": "active",
            "source_memory_ids": [1, 2]
          }
        }
        """,
        encoding="utf-8",
    )
    (persona_snapshot_dir / "persona.json").write_text(
        """
        {
          "reason": "before_refresh",
          "before": {
            "id": 5,
            "user_id": "u1",
            "version": 2,
            "content": "用户偏好中文注释。"
          }
        }
        """,
        encoding="utf-8",
    )
    projection_index = _build_projection_index(projection_dir)
    rows = {
        "scenarios": [
            {
                "id": 7,
                "session_id": "s1",
                "title": "新场景",
                "summary": "新摘要",
                "scenario_type": "project_constraint",
                "heat": 5,
                "evidence_count": 6,
                "status": "active",
                "source_memory_ids": [1, 2, 3],
            }
        ],
        "personas": [
            {
                "id": 8,
                "version": 3,
                "status": "active",
                "source_scenario_ids": [7],
            }
        ],
    }

    preview = _build_rollback_preview_summary(rows, projection_dir=projection_dir, projection_index=projection_index)

    scenario_preview = preview["scenario_rollback_previews"][0]
    persona_preview = preview["persona_rollback_previews"][0]
    assert preview["counts"]["scenario_snapshot_count"] == 1
    assert preview["counts"]["persona_snapshot_count"] == 1
    assert preview["counts"]["scenario_with_active_persona_impact"] == 1
    assert scenario_preview["field_changes"]["title"]["current"] == "新场景"
    assert scenario_preview["field_changes"]["title"]["restore_to"] == "旧场景"
    assert scenario_preview["field_changes"]["source_memory_ids"]["removed_by_rollback"] == [3]
    assert scenario_preview["recommend_refresh_persona"] is True
    assert scenario_preview["active_persona_impacts"][0]["id"] == 8
    assert persona_preview["will_create_new_active_version"] is True
    assert persona_preview["will_deactivate_current_active"] is True

    markdown = build_rollback_preview_markdown(preview)
    assert "# L2/L3 回滚预览摘要" in markdown
    assert "## L2 Scenario Snapshot 风险" in markdown
    assert "新场景" not in markdown
    assert "旧场景" in markdown
    assert "refresh_persona" in markdown
    assert "## L3 Persona Snapshot 风险" in markdown
    assert "create_new_active" in markdown
