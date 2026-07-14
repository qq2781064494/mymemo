"""固定回放脚本测试：确保回放数据能稳定覆盖核心记忆场景。"""

from __future__ import annotations

from scripts.run_memory_playback import PLAYBACK_CASES
from scripts.run_memory_playback import append_playback_history
from scripts.run_memory_playback import build_quality_gate
from scripts.run_memory_playback import build_dry_run_report
from scripts.run_memory_playback import build_playback_history_record
from scripts.run_memory_playback import load_playback_history
from scripts.run_memory_playback import summarize_playback_report
from scripts.run_memory_playback import summarize_playback_history


def test_playback_cases_cover_core_memory_risks():
    """固定回放应覆盖偏好、项目约束、persona 漂移这三类高风险场景。"""
    case_ids = {case.case_id for case in PLAYBACK_CASES}

    # 这三个 case 是当前 memo 最关键的回归面：长期偏好、项目硬约束、L2/L3 漂移。
    assert "collaboration_preferences" in case_ids
    assert "memo_project_constraints" in case_ids
    assert "scenario_persona_drift" in case_ids
    assert all(case.turns for case in PLAYBACK_CASES)
    assert all(case.recall_queries for case in PLAYBACK_CASES)


def test_build_dry_run_report_is_safe_and_informative():
    """dry-run 报告不触发真实链路，但要说明将要回放什么。"""
    report = build_dry_run_report(user_id="u1", session_id="s1")

    # dry-run 不执行真实回放，但必须把将要覆盖的 case 和质量门槛先解释清楚。
    assert report["mode"] == "dry_run"
    assert report["user_id"] == "u1"
    assert report["session_id"] == "s1"
    assert report["case_count"] == len(PLAYBACK_CASES)
    assert report["cases"]
    assert all(item["expected_topics"] for item in report["cases"])
    assert report["quality_summary"]["executed"] is False
    assert report["quality_summary"]["total_expected_topics"] > 0
    assert report["quality_summary"]["scenario_duplicate_title_count"] is None
    assert report["quality_summary"]["persona_drift_warning_count"] is None
    assert report["quality_summary"]["quality_gate"]["status"] == "not_evaluated"


def test_summarize_playback_report_counts_recall_quality_and_topics():
    """execute 报告应能汇总主题覆盖率和弱召回次数。"""
    report = {
        "mode": "execute",
        "cases": [
            {
                "case_id": "collaboration_preferences",
                "extract": {
                    "inserted_count": 2,
                    "quality_metrics": {
                        "duplicate_skipped_count": 1,
                        "short_lived_filtered_count": 1,
                        "low_long_lived_score_filtered_count": 1,
                        "within_run_dropped_count": 1,
                        "scene_hint_summary": {"present_count": 1, "missing_count": 1},
                    },
                },
                "scenario": {
                    "built_count": 1,
                    "scenario_titles": ["中文协作偏好", "中文协作偏好"],
                },
                "persona": {"version": 1, "content": "中文注释，解释简洁"},
                "recalls": [
                    {
                        "quality": "weak",
                        "used_fallback": True,
                        "covered_topics": ["中文注释", "解释简洁"],
                        "memory_ids": [1],
                        "scenario_ids": [2],
                        "persona_ids": [3],
                        "recall_trace_path": "recall_traces/u1/s1/trace.md",
                    }
                ],
            },
            {
                "case_id": "memo_project_constraints",
                "extract": {
                    "inserted_count": 1,
                    "content": "MySQL Redis Milvus 不切 SQLite 真源 向量索引副本",
                    "quality_metrics": {"duplicate_skipped_count": 2, "scene_hint_summary": {"present_count": 0, "missing_count": 1}},
                },
                "scenario": {"built_count": 1},
                "persona": {"version": 2, "content": "完全不同的股票交易偏好"},
                "recalls": [{"quality": "empty", "used_fallback": False, "covered_topics": []}],
            },
        ],
    }

    summary = summarize_playback_report(report)

    # 汇总不仅要数 recall 强弱，还要聚合 L1 过滤、scene_hint 覆盖和 trace 可用性。
    assert summary["executed"] is True
    assert summary["weak_recall_count"] == 1
    assert summary["empty_recall_count"] == 1
    assert summary["fallback_recall_count"] == 1
    assert summary["recall_trace_available_count"] == 1
    assert summary["recall_trace_missing_count"] == 1
    assert summary["topic_coverage_rate"] > 0
    assert summary["l1_inserted_count"] == 3
    assert summary["l1_duplicate_skipped_count"] == 3
    assert summary["l1_filtered_count"] == 3
    assert summary["scene_hint_present_count"] == 1
    assert summary["scene_hint_missing_count"] == 2
    assert summary["scene_hint_coverage_rate"] == 0.3333
    assert summary["scenario_duplicate_title_count"] == 1
    assert summary["persona_drift_warning_count"] == 1
    assert summary["persona_version_count"] == 2
    assert summary["quality_gate"]["status"] == "fail"
    assert any("空召回" in reason for reason in summary["quality_gate"]["reasons"])
    assert any("重复 L2 场景" in warning for warning in summary["quality_gate"]["warnings"])
    assert any("recall trace" in warning for warning in summary["quality_gate"]["warnings"])
    assert any("scene_hint" in warning for warning in summary["quality_gate"]["warnings"])
    first_case = summary["case_metrics"][0]
    # case_metrics 保留每个 case 的局部诊断，方便 CLI/页面定位是哪一段回放出问题。
    assert first_case["case_id"] == "collaboration_preferences"
    assert "中文注释" in first_case["covered_topics"]
    assert first_case["duplicate_skipped_count"] == 1
    assert first_case["filtered_count"] == 3
    assert first_case["scene_hint_summary"] == {"present_count": 1, "missing_count": 1}
    assert first_case["recall_trace_available_count"] == 1
    assert first_case["recall_trace_missing_count"] == 0


def test_build_quality_gate_passes_clean_execute_summary():
    """质量门槛应允许覆盖充分、无重复、无漂移的回放结果通过。"""
    gate = build_quality_gate(
        {
            "executed": True,
            "topic_coverage_rate": 1.0,
            "empty_recall_count": 0,
            "weak_recall_count": 0,
            "fallback_recall_count": 0,
            "recall_trace_missing_count": 0,
            "scene_hint_coverage_rate": 1.0,
            "l1_inserted_count": 3,
            "scenario_duplicate_title_count": 0,
            "persona_drift_warning_count": 0,
        }
    )

    # 质量门槛只有在执行结果足够干净时才 pass，否则宁可给 warn/fail 提醒回归风险。
    assert gate["status"] == "pass"
    assert gate["reasons"] == []
    assert gate["warnings"] == []


def test_playback_history_record_keeps_quality_trend_without_full_turns(tmp_path):
    """回放历史账本只应保留质量趋势，不把完整对话脚本写进 JSONL。"""
    report = {
        "mode": "execute",
        "user_id": "u1",
        "session_id": "s1",
        "cases": [{"case_id": "collaboration_preferences", "turns": [{"user_text": "secret long prompt"}]}],
        "quality_summary": {
            "case_count": 1,
            "topic_coverage_rate": 1.0,
            "weak_recall_count": 0,
            "empty_recall_count": 0,
            "fallback_recall_count": 0,
            "l1_inserted_count": 2,
            "l1_duplicate_skipped_count": 0,
            "l1_filtered_count": 0,
            "scene_hint_present_count": 2,
            "scene_hint_missing_count": 0,
            "scene_hint_coverage_rate": 1.0,
            "scenario_duplicate_title_count": 0,
            "persona_drift_warning_count": 0,
            "persona_version_count": 1,
            "quality_gate": {"status": "pass", "reasons": [], "warnings": []},
        },
    }

    record = build_playback_history_record(report)
    history_path = append_playback_history(report, tmp_path / "playback_history.jsonl")
    text = history_path.read_text(encoding="utf-8")

    # 历史账本只保留质量趋势，不应把完整对话脚本这种高噪声/潜在敏感内容落盘。
    assert record["quality_gate_status"] == "pass"
    assert record["topic_coverage_rate"] == 1.0
    assert record["scene_hint_coverage_rate"] == 1.0
    assert "secret long prompt" not in text
    assert "quality_gate_status" in text


def test_load_and_summarize_playback_history_tracks_recent_quality(tmp_path):
    """回放历史趋势应能独立读取，供 CLI 和诊断包复用。"""
    history_path = tmp_path / "playback_history.jsonl"
    history_path.write_text(
        "\n".join(
            [
                '{"recorded_at":"t1","session_id":"s1","quality_gate_status":"pass","quality_gate_warnings":[]}',
                '{"recorded_at":"t2","session_id":"s2","quality_gate_status":"warn","quality_gate_warnings":["弱召回"],"recall_trace_missing_count":1,"recall_trace_available_count":2,"scene_hint_present_count":1,"scene_hint_missing_count":2,"scene_hint_coverage_rate":0.3333}',
                '{"recorded_at":"t3","session_id":"s3","quality_gate_status":"fail","quality_gate_reasons":["空召回"],"recall_trace_missing_count":0,"recall_trace_available_count":3,"scene_hint_present_count":3,"scene_hint_missing_count":0,"scene_hint_coverage_rate":1.0}',
                "not-json",
            ]
        ),
        encoding="utf-8",
    )

    records = load_playback_history(history_path, limit=2)
    summary = summarize_playback_history(records)

    # load_playback_history 要忽略坏行，只返回最近 N 条有效记录，避免单行脏数据拖垮趋势页。
    assert [record["session_id"] for record in records] == ["s2", "s3"]
    assert summary["available"] is True
    assert summary["record_count"] == 2
    assert summary["latest"]["session_id"] == "s3"
    assert summary["status_counts"] == {"warn": 1, "fail": 1}
    assert summary["recall_trace_missing_total"] == 1
    assert summary["recall_trace_available_total"] == 5
    assert summary["scene_hint_missing_total"] == 2
    assert summary["scene_hint_present_total"] == 4
    assert summary["latest_recall_trace_missing_count"] == 0
    assert summary["latest_recall_trace_available_count"] == 3
    assert summary["latest_scene_hint_missing_count"] == 0
    assert summary["latest_scene_hint_coverage_rate"] == 1.0
    assert summary["recent_failures"][0]["created_at"] == "t3"
    assert summary["recent_failures"][0]["reasons"] == ["空召回"]
    assert summary["recent_warnings"][0]["warnings"] == ["弱召回"]


def test_summarize_playback_history_handles_empty_records():
    """没有历史文件时，趋势摘要应返回明确的 unavailable 状态。"""
    summary = summarize_playback_history([])

    # 空历史必须返回结构化 unavailable，而不是 None 或异常，方便 CLI/前端统一展示。
    assert summary == {
        "available": False,
        "record_count": 0,
        "latest": None,
        "status_counts": {},
        "recall_trace_missing_total": 0,
        "recall_trace_available_total": 0,
        "scene_hint_missing_total": 0,
        "scene_hint_present_total": 0,
        "recent_failures": [],
        "recent_warnings": [],
    }
