"""recall 检索策略测试：覆盖向量命中后的裁剪与分层注入行为。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import mysql

from app.db.models.memory import Memory
from app.memo import recall as recall_module
from app.ops import retrieval_ops as retrieval_ops_module


@dataclass
class FakeMemory:
    """测试用记忆对象。"""

    id: int
    content: str
    priority: int
    created_at: datetime
    updated_at: datetime
    memory_type: str = "preference"
    scene_hint: str | None = None
    scene_reason: str | None = None


def test_build_recall_plan_routes_queries_to_expected_lanes():
    """不同 query 应命中不同 recall 路由。"""
    persona_plan = recall_module.build_recall_plan("你记得我的协作偏好吗？")
    # 这里不是只测 route 字符串，而是顺带锁住 route_scores / route_matches，
    # 方便后续 trace 白盒解释为什么走这条路由。
    assert persona_plan.route == "persona_query"
    assert persona_plan.route_scores is not None
    assert persona_plan.route_scores["persona_query"] > 0
    assert persona_plan.route_matches is not None
    assert "偏好" in persona_plan.route_matches["persona_query"]
    assert recall_module.build_recall_plan("当前项目约束是什么？").route == "scenario_query"
    assert recall_module.build_recall_plan("把我上次的事实结论总结一下").route == "fact_query"
    assert recall_module.build_recall_plan("把我当时的原话和证据给我看").route == "evidence_query"


def test_bm25_scores_rank_richer_keyword_match_higher():
    """关键词 lane 应用 BM25 重排，而不是只看是否命中。"""
    scores = recall_module._bm25_scores(
        [
            "用户偏好中文注释，中文注释要优先，并且解释简洁。",
            "用户偏好中文注释。",
            "用户喜欢深色主题。",
        ],
        ["中文注释", "解释简洁"],
    )

    # richer match 应明显高于只命中部分关键词的文本，完全无关文本则应回 0。
    assert scores[0] > scores[1] > scores[2]
    assert scores[2] == 0


def test_build_recall_decision_summary_explains_route_budget_and_lanes():
    """recall trace 应能解释本轮路由、预算、lane 命中数和下钻原因。"""
    plan = recall_module.build_recall_plan("把我当时的原话和证据给我看")
    vector_hits = [
        SimpleNamespace(doc_type="conversation_chunk", sql_id=1, event_id="e1", user_id="u1", session_id="s1", chunk_index=0, role="user", score=0.9, content_hash="v1")
    ]
    keyword_hits = [
        SimpleNamespace(doc_type="memory", sql_id=2, event_id=None, user_id="u1", session_id="s1", chunk_index=0, role=None, score=0.2, content_hash="k1")
    ]
    fused_hits = vector_hits + keyword_hits

    summary = recall_module.build_recall_decision_summary(
        plan=plan,
        strategy="hybrid",
        vector_hits=vector_hits,
        keyword_hits=keyword_hits,
        fused_hits=fused_hits,
        used_fallback=False,
        recall_quality="medium",
    )

    # 这类摘要是 recall_trace 的核心白盒证据，所以要同时锁住 route、lane counts、
    # budget 和 drill-down reason。
    assert summary["route"] == "evidence_query"
    assert summary["strategy"] == "hybrid"
    assert summary["route_scores"]["evidence_query"] > 0
    assert "证据" in summary["route_matches"]["evidence_query"]
    assert summary["use_layers"]["raw_chunk"] is True
    assert summary["limit_by_type"]["conversation_chunk"] == 4
    assert summary["lane_counts"] == {"vector": 1, "keyword": 1, "fused": 2}
    assert summary["fused_doc_type_counts"]["conversation_chunk"] == 1
    assert summary["drill_down_reason"] == "route_requires_raw_evidence"


def test_build_retrieval_backend_report_explains_like_bm25_gap(monkeypatch):
    """检索状态报告应说明当前 keyword lane 只是 LIKE/BM25 兜底。"""
    fake_settings = SimpleNamespace(
        recall_strategy="hybrid",
        recall_keyword_backend="like_bm25",
        RECALL_VECTOR_TOP_K=20,
        MILVUS_COLLECTION_NAME="memo_vector_docs",
        recall_default_limits={"memory": 3, "scenario": 2},
    )
    monkeypatch.setattr(retrieval_ops_module, "get_settings", lambda: fake_settings)

    report = retrieval_ops_module.build_retrieval_backend_report()

    assert report["strategy"] == "hybrid"
    assert report["keyword_backend"] == "like_bm25"
    assert report["readiness"] == "fallback_keyword_lane"
    assert report["fusion"]["method"] == "RRF"
    assert report["keyword_lane"]["current_candidate_fetch"] == "LIKE"
    assert any("FULLTEXT" in item for item in report["next_actions"])


def test_build_retrieval_backend_report_describes_mysql_fulltext(monkeypatch):
    """配置 mysql_fulltext 后，状态报告应说明 keyword lane 已切到 MATCH AGAINST。"""
    fake_settings = SimpleNamespace(
        recall_strategy="hybrid",
        recall_keyword_backend="mysql_fulltext",
        RECALL_VECTOR_TOP_K=20,
        MILVUS_COLLECTION_NAME="memo_vector_docs",
        recall_default_limits={"memory": 3, "scenario": 2},
    )
    monkeypatch.setattr(retrieval_ops_module, "get_settings", lambda: fake_settings)

    report = retrieval_ops_module.build_retrieval_backend_report()

    assert report["readiness"] == "production_fts_ready"
    assert report["keyword_lane"]["current_candidate_fetch"] == "MATCH_AGAINST"
    assert report["keyword_lane"]["current_reranker"] == "mysql_fulltext_score+local_bm25"
    assert any("20260706_0014" in item for item in report["next_actions"])


def test_build_retrieval_backend_report_describes_external_bm25(monkeypatch):
    """配置 external_bm25 后，状态报告应展示独立 BM25 索引状态。"""
    fake_settings = SimpleNamespace(
        recall_strategy="hybrid",
        recall_keyword_backend="external_bm25",
        RECALL_VECTOR_TOP_K=20,
        MILVUS_COLLECTION_NAME="memo_vector_docs",
        recall_default_limits={"memory": 3, "scenario": 2},
    )

    class FakeKeywordIndex:
        def status(self):
            return {"path": "/tmp/memo/keyword_index/memo_bm25.sqlite3", "exists": True, "document_count": 7}

    monkeypatch.setattr(retrieval_ops_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(retrieval_ops_module, "get_keyword_index", lambda: FakeKeywordIndex())

    report = retrieval_ops_module.build_retrieval_backend_report()

    assert report["keyword_backend"] == "external_bm25"
    assert report["readiness"] == "production_fts_ready"
    assert report["keyword_lane"]["index_path"].endswith("memo_bm25.sqlite3")
    assert report["keyword_lane"]["document_count"] == 7


def test_fulltext_score_expr_compiles_to_match_against():
    """FULLTEXT 后端应生成真实 MySQL MATCH AGAINST，而不是继续拼 LIKE。"""
    score_expr = recall_module._fulltext_score_expr(Memory.content, Memory.scene_hint, query="中文注释")
    compiled = str(select(Memory.id, score_expr.label("keyword_score")).where(score_expr > 0).compile(dialect=mysql.dialect()))

    assert "MATCH (memories.content, memories.scene_hint) AGAINST" in compiled
    assert "LIKE" not in compiled


@pytest.mark.asyncio
async def test_search_keyword_hits_uses_external_bm25(monkeypatch):
    """RECALL_KEYWORD_BACKEND=external_bm25 时应调用独立 BM25 索引。"""
    captured = {}
    hit = SimpleNamespace(
        doc_type="memory",
        sql_id=42,
        event_id=None,
        user_id="u1",
        session_id="s1",
        chunk_index=0,
        role=None,
        score=1.2,
        content_hash="bm25:42",
    )

    def fake_search_external_bm25(query, *, user_id, session_id, limit_by_type, top_k):
        captured.update(
            {
                "query": query,
                "user_id": user_id,
                "session_id": session_id,
                "limit_by_type": limit_by_type,
                "top_k": top_k,
            }
        )
        return [hit]

    monkeypatch.setattr(recall_module, "get_settings", lambda: SimpleNamespace(recall_keyword_backend="external_bm25", BM25_TOP_K=25))
    monkeypatch.setattr(recall_module, "_search_external_bm25_index", fake_search_external_bm25)

    hits = await recall_module.search_keyword_hits(
        session=None,
        query="中文偏好",
        user_id="u1",
        session_id="s1",
        limit_by_type={"memory": 3},
    )

    assert hits == [hit]
    assert captured == {
        "query": "中文偏好",
        "user_id": "u1",
        "session_id": "s1",
        "limit_by_type": {"memory": 3},
        "top_k": 25,
    }


def test_hit_to_dict_keeps_lane_specific_scores():
    """trace 应区分 vector / keyword / RRF 分数，便于解释 hybrid recall。"""
    hit = SimpleNamespace(
        doc_type="memory",
        sql_id=11,
        event_id=None,
        user_id="u1",
        session_id="s1",
        chunk_index=0,
        role=None,
        score=0.1234567,
        content_hash="memory:11",
    )

    vector_hit = recall_module._hit_to_dict(hit, lane="vector")
    keyword_hit = recall_module._hit_to_dict(hit, lane="keyword")
    fused_hit = recall_module._hit_to_dict(hit, lane="fused")

    assert vector_hit["score"] == 0.123457
    assert vector_hit["vector_score"] == 0.123457
    assert "keyword_score" not in vector_hit
    assert keyword_hit["keyword_score"] == 0.123457
    assert fused_hit["rrf_score"] == 0.123457


def test_build_context_budget_summary_reports_layer_usage():
    """recall trace 应说明最终上下文预算花在哪些层。"""
    selected_context = {
        "persona_context_text": "[稳定用户画像]\n偏好中文协作。",
        "scenario_context_text": "[相关场景]\n项目约束。",
        "memory_context_text": "",
        "summary_context_text": "[相关长文本摘要]\n摘要证据。",
        "raw_chunk_context_text": "[相关原始片段]\n原文证据。",
        "task_context_text": "",
    }
    model_input = "\n".join([text for text in selected_context.values() if text]) + "\n[当前用户输入]\n问题"

    summary = recall_module.build_context_budget_summary(selected_context, model_input=model_input)

    # budget summary 要能说明哪些层启用、总字符花了多少、最大头部在哪一层。
    assert summary["total_model_input_chars"] == len(model_input)
    assert summary["layers"]["persona"]["enabled"] is True
    assert summary["layers"]["memory"]["enabled"] is False
    assert summary["high_level_chars"] > 0
    assert summary["evidence_chars"] > 0
    assert summary["largest_layer"] in {"persona", "summary", "raw_chunk", "scenario"}


def test_build_layer_policy_summary_reports_high_level_first_and_drilldown():
    """recall trace 应直接说明本轮是否遵守高层优先、证据下钻策略。"""
    high_level_summary = recall_module.build_layer_policy_summary(
        decision_summary={
            "need_evidence": False,
            "used_fallback": False,
            "drill_down_reason": "high_level_first",
        },
        context_budget_summary={
            "layers": {
                "persona": {"enabled": True},
                "scenario": {"enabled": True},
                "memory": {"enabled": False},
                "summary": {"enabled": False},
                "raw_chunk": {"enabled": False},
                "task_context": {"enabled": False},
            }
        },
    )

    # 第一组断言覆盖“高层优先”路径：没有证据需求时，应优先 persona/scenario。
    assert high_level_summary["status"] == "high_level_first"
    assert high_level_summary["next_action"] == "answer_from_persona_scenario_memory"
    assert high_level_summary["enabled_layers"] == ["persona", "scenario"]

    drilldown_summary = recall_module.build_layer_policy_summary(
        decision_summary={
            "need_evidence": True,
            "used_fallback": False,
            "drill_down_reason": "route_requires_raw_evidence",
        },
        context_budget_summary={
            "layers": {
                "persona": {"enabled": True},
                "scenario": {"enabled": True},
                "memory": {"enabled": True},
                "summary": {"enabled": True},
                "raw_chunk": {"enabled": True},
                "task_context": {"enabled": False},
            }
        },
    )

    # 第二组断言覆盖“证据下钻”路径：需要证据时，高层仍保留，但 raw/summary 应能打开。
    assert drilldown_summary["status"] == "drilldown_ready"
    assert drilldown_summary["next_action"] == "answer_with_evidence_and_keep_raw_chunk_refs"
    assert drilldown_summary["need_evidence"] is True
    assert "raw_chunk" in drilldown_summary["enabled_layers"]


def test_build_layer_injection_summary_reports_final_injected_layers():
    """trace 应能直接说明最终真正注入了哪些层。"""
    trace = {
        "selected_persona_ids": [1],
        "selected_scenario_ids": [2],
        "selected_memory_ids": [3],
        "selected_summary_event_ids": [10, 11],
        "selected_raw_event_ids": [12],
        "selected_attachment_ids": ["att-1"],
        "selected_context": {
            "persona_context_text": "[稳定用户画像]\n用户偏好中文协作。",
            "scenario_context_text": "[相关场景]\n- memo 项目约束",
            "memory_context_text": "[相关长期记忆]\n- 用户偏好中文注释。",
            "summary_context_text": "[相关长文本摘要]\n- 长文本摘要",
            "raw_chunk_context_text": "[相关原始片段]\n- 原文证据",
            "task_context_text": "",
        },
    }
    context_budget_summary = {
        "layers": {
            "persona": {"enabled": True},
            "scenario": {"enabled": True},
            "memory": {"enabled": True},
            "summary": {"enabled": True},
            "raw_chunk": {"enabled": True},
            "task_context": {"enabled": False},
        }
    }
    summary = recall_module.build_layer_injection_summary(
        trace=trace,
        context_budget_summary=context_budget_summary,
        layer_policy_summary={"status": "drilldown_ready", "need_evidence": True},
        memory_trim_policy_summary={"status": "stable_layers_covered_l1", "covered_by_stable_count": 2},
    )

    # injection summary 的价值在于回答“最终到底注入了哪些层，以及 L1 是主层还是补充层”。
    assert summary["status"] == "stable_with_evidence_drilldown"
    assert summary["enabled_layers"] == ["persona", "scenario", "memory", "summary", "raw_chunk"]
    assert summary["stable_layers"] == ["persona", "scenario"]
    assert summary["evidence_layers"] == ["summary", "raw_chunk"]
    assert summary["selected_counts"]["memory"] == 1
    assert summary["selected_ids"]["attachment"] == ["att-1"]
    assert summary["stable_first"] is True
    assert summary["l1_as_supplement"] is True
    assert summary["l1_role"] == "supplement_after_stable_coverage"
    assert summary["high_level_covers_l1"] is True
    assert summary["raw_as_evidence_only"] is True
    assert summary["duplicate_l1_injection_risk"] is False


def test_build_layer_injection_summary_marks_l1_primary_without_stable_layers():
    """没有 L2/L3 时，trace 应承认 L1 是临时主层，而不是伪装成高层补充。"""
    trace = {
        "selected_memory_ids": [3],
        "selected_context": {
            "persona_context_text": "",
            "scenario_context_text": "",
            "memory_context_text": "[相关长期记忆]\n- 用户偏好中文注释。",
            "summary_context_text": "",
            "raw_chunk_context_text": "",
            "task_context_text": "",
        },
    }
    context_budget_summary = {
        "layers": {
            "persona": {"enabled": False},
            "scenario": {"enabled": False},
            "memory": {"enabled": True},
            "summary": {"enabled": False},
            "raw_chunk": {"enabled": False},
            "task_context": {"enabled": False},
        }
    }

    summary = recall_module.build_layer_injection_summary(
        trace=trace,
        context_budget_summary=context_budget_summary,
        layer_policy_summary={"status": "fallback_to_l1"},
        memory_trim_policy_summary={"status": "no_l1_trim", "covered_by_stable_count": 0},
    )

    # 当 L2/L3 为空时，不应伪装成“高层优先”，而要明确承认当前只能靠 L1 作主层。
    assert summary["status"] == "l1_only"
    assert summary["stable_first"] is False
    assert summary["l1_as_supplement"] is False
    assert summary["l1_role"] == "primary_until_l2_l3_ready"
    assert summary["high_level_covers_l1"] is False


def test_apply_context_budget_trims_low_level_context_first():
    """超出预算时应优先裁 raw chunk，不应先牺牲 persona/scenario。"""
    selected_context = {
        "persona_context_text": "[稳定用户画像]\n用户偏好中文协作。",
        "scenario_context_text": "[相关场景]\n- memo 项目保留 MySQL。",
        "memory_context_text": "[相关长期记忆]\n- 用户偏好中文注释。",
        "summary_context_text": "[相关长文本摘要]\n" + "摘要" * 20,
        "raw_chunk_context_text": "[相关原始对话片段]\n" + "原文证据" * 80,
        "task_context_text": "",
    }

    trimmed, actions = recall_module.apply_context_budget(
        selected_context,
        user_input="你记得我的项目约束吗？",
        max_chars=180,
    )
    model_input = recall_module.build_model_input(
        "你记得我的项目约束吗？",
        persona_context=trimmed["persona_context_text"],
        scenario_context=trimmed["scenario_context_text"],
        memory_context=trimmed["memory_context_text"],
        summary_context=trimmed["summary_context_text"],
        task_context=trimmed["task_context_text"],
        conversation_context=trimmed["raw_chunk_context_text"],
    )

    assert len(model_input) <= 180
    assert trimmed["persona_context_text"] == selected_context["persona_context_text"]
    assert trimmed["scenario_context_text"] == selected_context["scenario_context_text"]
    assert actions[0]["layer"] == "raw_chunk"
    assert "已按上下文预算裁剪" in trimmed["raw_chunk_context_text"]


def test_apply_context_budget_records_layer_budget_actions():
    """真实预算下应先记录单层预算裁剪，说明哪一层证据过长。"""
    selected_context = {
        "persona_context_text": "[稳定用户画像]\n用户偏好中文协作。",
        "scenario_context_text": "[相关场景]\n- memo 项目保留 MySQL。",
        "memory_context_text": "[相关长期记忆]\n- 用户偏好中文注释。",
        "summary_context_text": "[相关长文本摘要]\n" + "摘要" * 80,
        "raw_chunk_context_text": "[相关原始对话片段]\n" + "原文证据" * 260,
        "task_context_text": "[相关短期任务上下文]\n" + "工具日志" * 260,
    }

    trimmed, actions = recall_module.apply_context_budget(
        selected_context,
        user_input="你根据什么回答？",
        max_chars=1200,
    )
    model_input = recall_module.build_model_input(
        "你根据什么回答？",
        persona_context=trimmed["persona_context_text"],
        scenario_context=trimmed["scenario_context_text"],
        memory_context=trimmed["memory_context_text"],
        summary_context=trimmed["summary_context_text"],
        task_context=trimmed["task_context_text"],
        conversation_context=trimmed["raw_chunk_context_text"],
    )
    summary = recall_module.build_context_budget_summary(
        trimmed,
        model_input=model_input,
        max_chars=1200,
        trim_actions=actions,
    )

    layer_actions = [action for action in actions if action["reason"] == "layer_budget_limit"]
    assert {action["layer"] for action in layer_actions} >= {"raw_chunk", "task_context"}
    assert trimmed["persona_context_text"] == selected_context["persona_context_text"]
    assert summary["layers"]["raw_chunk"]["budget_chars"] == 144
    assert summary["trim_actions"] == actions


def test_write_recall_trace_markdown_contains_selected_context(monkeypatch, tmp_path):
    """recall trace.md 应同时写入候选命中、最终注入和被裁剪信息。"""
    monkeypatch.setattr("app.memo.recall_trace.get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    trace = {
        "recall_strategy": "hybrid",
        "recall_route": "scenario_query",
        "recall_quality": "strong",
        "used_fallback": False,
        "covered_topics": ["中文注释"],
        "decision_summary": {"route": "scenario_query", "lane_counts": {"vector": 1, "keyword": 1, "fused": 1}},
        "layer_policy_summary": {
            "status": "high_level_with_supporting_raw",
            "next_action": "consider_trimming_raw_chunk_if_redundant",
            "enabled_layers": ["persona", "scenario", "memory", "summary", "raw_chunk", "task_context"],
        },
        "layer_injection_summary": {
            "status": "stable_with_evidence_drilldown",
            "next_action": "answer_from_stable_layers_and_use_evidence_refs_only_when_needed",
            "enabled_layers": ["persona", "scenario", "memory", "summary", "raw_chunk", "task_context"],
            "selected_counts": {"persona": 1, "scenario": 1, "memory": 1, "summary_event": 1, "raw_event": 1},
            "l1_role": "supplement_after_stable_coverage",
            "high_level_covers_l1": True,
        },
        "memory_trim_policy_summary": {
            "status": "stable_layers_covered_l1",
            "next_action": "trust_persona_scenario_and_drill_down_only_if_needed",
            "dropped_by_reason": {"covered_by_persona_or_scenario": [12]},
            "dropped_by_coverage_layer": {"persona": [12]},
            "stable_topics": ["zh_comments"],
            "dropped_topics": ["zh_comments"],
        },
        "scene_hint_bridge_summary": {
            "status": "bridged",
            "next_action": "use_bridged_scenario_before_injecting_more_l1",
            "scene_hints": ["中文协作与简洁表达偏好"],
            "bridged_scenario_ids": [7],
        },
        "context_budget_summary": {
            "total_model_input_chars": 12,
            "budget_limit_chars": 1000,
            "largest_layer": "raw_chunk",
            "layers": {"persona": {"chars": 4, "budget_chars": 300, "over_budget_chars": 0}},
            "trim_actions": [{"layer": "raw_chunk", "reason": "layer_budget_limit", "removed_chars": 20}],
        },
        "selected_persona_ids": [3],
        "selected_scenario_ids": [7],
        "selected_memory_ids": [11],
        "selected_summary_event_ids": [41],
        "selected_raw_event_ids": [42],
        "selected_attachment_ids": ["att-summary", "att-raw"],
        "vector_hits": [{"doc_type": "scenario", "sql_id": 7, "score": 0.9, "vector_score": 0.9}],
        "keyword_hits": [{"doc_type": "memory", "sql_id": 11, "score": 0.3, "keyword_score": 0.3}],
        "fused_hits": [{"doc_type": "scenario", "sql_id": 7, "score": 0.02, "rrf_score": 0.02}],
        "selected_context": {
            "persona_context_text": "[稳定用户画像]\n用户偏好中文协作。",
            "scenario_context_text": "[相关场景]\n- 中文协作偏好",
            "memory_context_text": "[相关长期记忆]\n- 用户偏好中文注释。",
            "summary_context_text": "[相关长文本摘要]\n- 摘要命中",
            "raw_chunk_context_text": "[相关原始片段]\n- 原文证据",
            "task_context_text": "[相关短期任务上下文]\n- 工具结果引用",
        },
        "selected_task_context_refs": [{"node_id": "tool_search_1"}],
        "dropped_memory_ids": [12],
        "dropped_summary_event_ids": [43],
        "dropped_raw_chunk_keys": ["42:1"],
        "drop_reasons": {
            "memories": [{"memory_id": 12, "reason": "covered_by_persona_or_scenario"}],
            "summaries": [{"event_id": 43, "reason": "empty_summary_text_or_missing_summary_chunk"}],
            "raw_chunks": [{"chunk_key": "42:1", "reason": "raw_evidence_budget_limit"}],
        },
        "projection_paths": {
            "persona": {"relative_path": "persona/u1/persona.md", "exists": True, "persona_id": 3},
            "scenario_blocks": [
                {
                    "relative_path": "scenario_blocks/u1/7-中文协作偏好.md",
                    "exists": True,
                    "scenario_id": 7,
                    "title": "中文协作偏好",
                }
            ],
        },
        "model_input": "最终注入文本",
    }

    path = recall_module._write_recall_trace_markdown(user_id="u1", session_id="s1", query="记得我的偏好吗？", trace=trace)
    content = tmp_path.joinpath("recall_traces", "u1", "s1", path.split("/")[-1]).read_text(encoding="utf-8")

    assert path is not None
    assert "## Recall Decision" in content
    assert "## Layer Policy" in content
    assert "## Layer Injection Summary" in content
    assert "## Memory Trim Policy" in content
    assert "## Scene Hint Bridge" in content
    assert "## Human Diagnosis" in content
    assert "layer_policy_status: high_level_with_supporting_raw" in content
    assert "layer_injection_status: stable_with_evidence_drilldown" in content
    assert "layer_injection_selected_counts: {'persona': 1, 'scenario': 1, 'memory': 1, 'summary_event': 1, 'raw_event': 1}" in content
    assert "layer_injection_l1_role: supplement_after_stable_coverage" in content
    assert "layer_injection_high_level_covers_l1: True" in content
    assert "memory_trim_status: stable_layers_covered_l1" in content
    assert "memory_trim_dropped_by_reason: {'covered_by_persona_or_scenario': [12]}" in content
    assert "memory_trim_dropped_by_coverage_layer: {'persona': [12]}" in content
    assert "scene_hint_bridge_status: bridged" in content
    assert "scene_hint_bridge_scenario_ids: [7]" in content
    assert "中文协作与简洁表达偏好" in content
    assert "high_level_with_supporting_raw" in content
    assert "trimmed_layers: ['raw_chunk']" in content
    assert "drilldown_ids" in content
    assert "'attachment': ['att-summary', 'att-raw']" in content
    assert "'task_node': ['tool_search_1']" in content
    assert "'raw_chunk': ['42:1']" in content
    assert "Layer Budget Quick View" in content
    assert '"lane_counts"' in content
    assert "## Context Budget" in content
    assert "total_model_input_chars" in content
    assert "## Selected High-Level Context" in content
    assert "## Selected SQL IDs" in content
    assert "selected_scenario_ids: [7]" in content
    assert "selected_attachment_ids: ['att-summary', 'att-raw']" in content
    assert "## Drill-down Chain" in content
    assert '"tool": "memo_drill_down_scenario"' in content
    assert '"next": "memory"' in content
    assert "## Evidence Chain Summary" in content
    assert '"active_layers"' in content
    assert '"context_present": true' in content
    assert '"memo_drill_down_attachment"' in content
    assert "## Drill-down Map" in content
    assert '"recommended_order"' in content
    assert "## White-box Projection Files" in content
    assert "scenario_blocks/u1/7-中文协作偏好.md" in content
    assert "persona/u1/persona.md" in content
    assert "recall_trace" in content
    assert '"attachment_ids": [' in content
    assert '"att-summary"' in content
    assert '"task_node_ids": [' in content
    assert '"tool_search_1"' in content
    assert '"doc_type": "scenario"' in content
    assert '"vector_score": 0.9' in content
    assert '"keyword_score": 0.3' in content
    assert '"rrf_score": 0.02' in content
    assert "最终注入文本" in content
    assert "covered_by_persona_or_scenario" in content


def test_build_recall_projection_paths_links_selected_white_box_files(monkeypatch, tmp_path):
    """本轮 recall 应能把选中的 persona/scenario 转成可打开的白盒投影路径。"""
    monkeypatch.setattr("app.memo.recall_trace.get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX=str(tmp_path)))
    persona = SimpleNamespace(id=3)
    scenario = SimpleNamespace(id=7, title="中文协作 / 简洁解释")

    result = recall_module._build_recall_projection_paths(
        user_id="u1",
        session_id="s1",
        persona=persona,
        scenarios=[scenario],
    )

    assert result["recall_trace_dir"]["relative_path"] == "recall_traces/u1/s1"
    assert result["persona"]["relative_path"] == "persona/u1/persona.md"
    assert result["persona"]["persona_id"] == 3
    assert result["scenario_blocks"][0]["scenario_id"] == 7
    assert result["scenario_blocks"][0]["relative_path"] == "scenario_blocks/u1/7-中文协作-简洁解释.md"


def test_build_recall_drilldown_map_collects_return_to_source_ids():
    """drilldown map 应把本轮可回源 id 整理成稳定顺序。"""
    trace = {
        "selected_persona_ids": [3],
        "selected_scenario_ids": [7],
        "selected_memory_ids": [11],
        "selected_summary_event_ids": [41],
        "selected_raw_event_ids": [42],
        "selected_attachment_ids": ["att-1"],
        "selected_task_context_refs": [{"node_id": "tool_search_1"}, {"node_id": "tool_parse_2"}],
        "dropped_raw_chunk_keys": ["42:1"],
        "drop_reasons": {"raw_chunks": [{"chunk_key": "42:2", "reason": "raw_evidence_budget_limit"}]},
    }

    drilldown_map = recall_module._build_recall_drilldown_map(trace)

    assert drilldown_map["recommended_order"][:3] == ["persona_ids", "scenario_ids", "memory_ids"]
    assert drilldown_map["persona_ids"] == [3]
    assert drilldown_map["scenario_ids"] == [7]
    assert drilldown_map["memory_ids"] == [11]
    assert drilldown_map["summary_event_ids"] == [41]
    assert drilldown_map["raw_event_ids"] == [42]
    assert drilldown_map["attachment_ids"] == ["att-1"]
    assert drilldown_map["task_node_ids"] == ["tool_search_1", "tool_parse_2"]
    assert drilldown_map["raw_chunk_keys"] == ["42:1", "42:2"]
    assert [item["level"] for item in drilldown_map["chain"][:3]] == ["persona", "scenario", "memory"]
    assert drilldown_map["chain"][0]["tool"] == "memo_drill_down_persona"
    assert drilldown_map["chain"][1]["next"] == "memory"
    assert drilldown_map["chain"][-1]["tool"] == "memo_drill_down_task_node"
    assert any("persona/scenario" in item for item in drilldown_map["next_actions"])


def test_collect_attachment_ids_from_selected_views_dedupes_refs():
    """本轮命中的摘要/原文视图应把附件 id 汇总进 trace 下钻链。"""
    summary_views = [
        SimpleNamespace(attachment_refs=[{"attachment_id": "att-1"}, {"attachment_id": "att-2"}]),
    ]
    raw_views = [
        SimpleNamespace(attachment_refs=[{"attachment_id": "att-2"}, {"attachment_id": "att-3"}]),
        SimpleNamespace(attachment_refs=[{"attachment_id": ""}, {"file_name": "missing-id.txt"}]),
    ]

    assert recall_module._collect_attachment_ids_from_views(summary_views, raw_views) == ["att-1", "att-2", "att-3"]


def test_trim_memories_for_injection_limits_similar_topic_and_respects_stable_coverage():
    """若 persona/scenario 已覆盖主题，则相似 L1 不应继续大量注入。"""
    now = datetime.now(UTC)
    memories = [
        FakeMemory(id=1, content="用户偏好在合作中优先使用中文注释。", priority=89, created_at=now, updated_at=now),
        FakeMemory(id=2, content="用户偏好优先使用中文注释，解释保持简洁。", priority=88, created_at=now, updated_at=now),
        FakeMemory(id=3, content="memo项目应保留MySQL和Redis，不切换到SQLite。", priority=91, created_at=now, updated_at=now, memory_type="constraint"),
        FakeMemory(
            id=4,
            content="用户希望保持这套协作方式。",
            priority=87,
            created_at=now,
            updated_at=now,
            scene_hint="中文协作与简洁表达偏好",
            scene_reason="该记忆属于长期协作风格主题。",
        ),
    ]

    trimmed = recall_module._trim_memories_for_injection(
        memories,
        query="你记得我的协作偏好和当前项目约束吗？",
        persona_text="[稳定用户画像]\n用户偏好中文协作，尤其希望代码注释优先使用中文。沟通与说明风格上倾向简洁直接。",
        scenario_text="[相关场景]\n- 项目存储约束: memo 项目当前保留 MySQL 和 Redis，不切换到 SQLite。",
        max_items=3,
    )

    assert len(trimmed) <= 1
    assert all("中文注释" not in memory.content for memory in trimmed)
    assert 4 not in {memory.id for memory in trimmed}


def test_drop_reason_helpers_explain_memory_and_raw_chunk_pruning():
    """recall trace 应解释被裁掉的 L1 和 raw chunk，而不是只给 id。"""
    now = datetime.now(UTC)
    memories = [
        FakeMemory(id=1, content="用户偏好在合作中优先使用中文注释。", priority=89, created_at=now, updated_at=now),
        FakeMemory(id=2, content="用户偏好保留 MySQL。", priority=88, created_at=now, updated_at=now),
    ]

    reasons = recall_module._build_dropped_memory_reasons(
        memories,
        [memories[1]],
        persona_text="[稳定用户画像]\n用户偏好中文协作，代码注释优先使用中文。",
        scenario_text="",
    )
    raw_reasons = recall_module._build_dropped_raw_chunk_reasons(["42:1"], need_evidence=False)

    assert reasons[0]["memory_id"] == 1
    assert reasons[0]["reason"] == "covered_by_persona_or_scenario"
    assert "zh_comments" in reasons[0]["topics"]
    assert reasons[0]["coverage_layer"] == "persona"
    assert reasons[0]["stable_coverage"]["covered_by_persona"] is True
    assert reasons[0]["stable_coverage"]["covered_by_scenario"] is False
    assert "中文注释" in reasons[0]["content_preview"]
    assert raw_reasons == [
        {
            "chunk_key": "42:1",
            "reason": "raw_chunk_minimized_because_query_does_not_need_evidence",
        }
    ]


def test_memory_trim_policy_summary_explains_stable_layer_coverage():
    """L1 裁剪策略摘要应说明哪些 atom 已被 persona/scenario 覆盖。"""
    now = datetime.now(UTC)
    memories = [
        FakeMemory(id=1, content="用户偏好在合作中优先使用中文注释。", priority=89, created_at=now, updated_at=now),
        FakeMemory(id=2, content="memo项目保留MySQL和Redis。", priority=88, created_at=now, updated_at=now),
    ]
    drop_reasons = recall_module._build_dropped_memory_reasons(
        memories,
        [memories[1]],
        persona_text="[稳定用户画像]\n用户偏好中文协作，代码注释优先使用中文。",
        scenario_text="[相关场景]\n项目存储方案保留 MySQL 和 Redis。",
    )

    summary = recall_module._build_memory_trim_policy_summary(
        memories,
        [memories[1]],
        drop_reasons=drop_reasons,
        persona_text="[稳定用户画像]\n用户偏好中文协作，代码注释优先使用中文。",
        scenario_text="[相关场景]\n项目存储方案保留 MySQL 和 Redis。",
    )

    assert summary["status"] == "stable_layers_covered_l1"
    assert summary["covered_by_stable_count"] == 1
    assert summary["dropped_by_reason"]["covered_by_persona_or_scenario"] == [1]
    assert summary["dropped_by_coverage_layer"]["persona"] == [1]
    assert summary["covered_by_persona_count"] == 1
    assert summary["covered_by_scenario_count"] == 0
    assert "zh_comments" in summary["stable_topics"]
    assert "zh_comments" in summary["dropped_topics"]


def test_memory_trim_policy_summary_distinguishes_persona_scenario_and_combined_coverage():
    """L1 被裁剪时，应说明是 L3、L2 还是二者合力覆盖了该 atom。"""
    now = datetime.now(UTC)
    memories = [
        FakeMemory(id=1, content="用户偏好优先使用中文注释。", priority=90, created_at=now, updated_at=now),
        FakeMemory(id=2, content="memo项目保留MySQL和Redis。", priority=88, created_at=now, updated_at=now),
        FakeMemory(id=3, content="用户偏好中文协作且保留Redis。", priority=85, created_at=now, updated_at=now),
    ]
    persona_text = "[稳定用户画像]\n用户偏好中文协作，代码注释优先使用中文。"
    scenario_text = "[相关场景]\nmemo 项目保留 MySQL 和 Redis。"

    drop_reasons = recall_module._build_dropped_memory_reasons(
        memories,
        [],
        persona_text=persona_text,
        scenario_text=scenario_text,
    )
    summary = recall_module._build_memory_trim_policy_summary(
        memories,
        [],
        drop_reasons=drop_reasons,
        persona_text=persona_text,
        scenario_text=scenario_text,
    )

    assert {item["memory_id"]: item["coverage_layer"] for item in drop_reasons} == {
        1: "persona",
        2: "scenario",
        3: "combined_stable_layers",
    }
    assert summary["dropped_by_coverage_layer"]["persona"] == [1]
    assert summary["dropped_by_coverage_layer"]["scenario"] == [2]
    assert summary["dropped_by_coverage_layer"]["combined_stable_layers"] == [3]
    assert summary["covered_by_persona_count"] == 1
    assert summary["covered_by_scenario_count"] == 1
    assert summary["covered_by_combined_stable_layers_count"] == 1


def test_select_related_scenarios_prefers_memory_linked_scenarios():
    """scenario 应优先选择与本轮命中记忆相关的场景。"""
    now = datetime.now(UTC)
    memories = [FakeMemory(id=10, content="用户偏好中文注释。", priority=80, created_at=now, updated_at=now)]
    scenarios = [
        SimpleNamespace(id=1, title="协作偏好", summary="偏好中文协作。", source_memory_ids=[10]),
        SimpleNamespace(id=2, title="其他", summary="其他主题。", source_memory_ids=[99]),
    ]
    related = recall_module._pick_related_scenarios(memories, scenarios, max_items=3)
    assert [scenario.id for scenario in related] == [1]


def test_pick_scenarios_by_scene_hint_matches_l1_scene_hint():
    """L1 的 scene_hint 应能反向定位相关 L2 场景。"""
    now = datetime.now(UTC)
    memories = [
        FakeMemory(
            id=10,
            content="用户偏好中文注释。",
            priority=80,
            created_at=now,
            updated_at=now,
            scene_hint="中文协作与简洁表达偏好",
        )
    ]
    scenarios = [
        SimpleNamespace(id=1, title="中文协作与简洁表达偏好", summary="用户偏好中文注释和简洁解释。", scenario_type="preference"),
        SimpleNamespace(id=2, title="项目存储方案约束", summary="memo 项目保留 MySQL。", scenario_type="project_constraint"),
    ]

    matched = recall_module._pick_scenarios_by_scene_hint(memories, scenarios, max_items=2)

    assert [scenario.id for scenario in matched] == [1]


def test_build_scene_hint_bridge_summary_explains_l1_to_l2_bridge():
    """scene_hint 桥接摘要应说明 L1 hint 命中了哪些 L2 场景。"""
    now = datetime.now(UTC)
    memory = FakeMemory(
        id=10,
        content="用户偏好中文注释。",
        priority=80,
        created_at=now,
        updated_at=now,
        scene_hint="中文协作与简洁表达偏好",
        scene_reason="这是稳定协作风格。",
    )
    scenario = SimpleNamespace(
        id=1,
        title="中文协作与简洁表达偏好",
        summary="用户偏好中文注释和简洁解释。",
        scenario_type="preference",
        source_memory_ids=[10],
    )

    summary = recall_module.build_scene_hint_bridge_summary(
        memories=[memory],
        matched_scenarios=[scenario],
        scenario_pool_count=3,
    )

    assert summary["status"] == "bridged"
    assert summary["next_action"] == "use_bridged_scenario_before_injecting_more_l1"
    assert summary["scene_hints"] == ["中文协作与简洁表达偏好"]
    assert summary["bridged_scenario_ids"] == [1]
    assert summary["memory_hints"][0]["memory_id"] == 10


@pytest.mark.asyncio
async def test_recall_memory_bundle_prefers_vector_hits_and_backfills_sql(monkeypatch):
    """向量命中后，应按 sql_id 回表拿到 memory/scenario/persona/conversation 真内容。"""
    now = datetime.now(UTC)
    memory = FakeMemory(id=11, content="用户偏好中文注释。", priority=95, created_at=now, updated_at=now)
    scenario = SimpleNamespace(id=21, title="协作偏好", summary="偏好中文协作。", source_memory_ids=[11])
    persona = SimpleNamespace(id=31, content="用户偏好中文协作。", version=1)
    summary_event = SimpleNamespace(
        id=41,
        event_id="evt-41",
        event_type="user_message",
        source="user",
        actor="user",
        content_text="以后请优先用中文注释，并保持解释简洁。",
        summary_text="用户要求后续协作优先使用中文注释，解释保持简洁。",
        content_json={"attachment_refs": [{"attachment_id": "att-summary"}]},
    )
    raw_event = SimpleNamespace(
        id=42,
        event_id="evt-42",
        event_type="user_message",
        source="user",
        actor="user",
        content_text="这个 memo 项目先保留 MySQL 和 Redis，不要切 SQLite。",
        summary_text="memo 项目当前约束是保留 MySQL 和 Redis，不切换到 SQLite。",
        content_json={"attachment_refs": [{"attachment_id": "att-raw"}]},
    )
    hits = [
        SimpleNamespace(doc_type="persona", sql_id=31, user_id="u1", session_id="s1", chunk_index=0, role=None, score=0.99, content_hash="p"),
        SimpleNamespace(doc_type="scenario", sql_id=21, user_id="u1", session_id="s1", chunk_index=0, role=None, score=0.95, content_hash="s"),
        SimpleNamespace(doc_type="memory", sql_id=11, user_id="u1", session_id="s1", chunk_index=0, role=None, score=0.94, content_hash="m"),
        SimpleNamespace(doc_type="conversation_summary", sql_id=41, event_id="evt-41", user_id="u1", session_id="s1", chunk_index=0, role="user", score=0.935, content_hash="cs"),
        SimpleNamespace(doc_type="conversation_chunk", sql_id=42, event_id="evt-42", user_id="u1", session_id="s1", chunk_index=0, role="user", score=0.93, content_hash="c"),
    ]

    async def fake_search_vectors(query, *, user_id, session_id, limit_by_type=None, top_k=12):
        return hits

    async def fake_get_personas_by_ids(session, ids):
        return [persona]

    async def fake_get_scenarios_by_ids(session, ids):
        return [scenario]

    async def fake_get_memories_by_ids(session, ids):
        return [memory]

    async def fake_get_memory_events_by_ids(session, ids):
        rows = {41: summary_event, 42: raw_event}
        return [rows[item] for item in ids if item in rows]

    async def fake_list_attachments_by_event_ids(session, event_ids):
        return {
            41: [SimpleNamespace(attachment_id="att-summary", file_name="summary.txt", file_ext="txt", mime_type="text/plain", file_size=12, storage_path="/tmp/summary.txt", content_hash="sumhash", attachment_type="document")],
            42: [SimpleNamespace(attachment_id="att-raw", file_name="raw.txt", file_ext="txt", mime_type="text/plain", file_size=10, storage_path="/tmp/raw.txt", content_hash="rawhash", attachment_type="document")],
        }

    async def fake_get_event_chunks(session, *, event_ids, chunk_type=None):
        rows = []
        if chunk_type == "summary":
            rows.append(SimpleNamespace(event_id=41, chunk_index=0, content=summary_event.summary_text, content_hash="summary"))
        if chunk_type == "raw":
            rows.append(SimpleNamespace(event_id=42, chunk_index=0, content="这个 memo 项目先保留 MySQL 和 Redis，", content_hash="raw-0"))
            rows.append(SimpleNamespace(event_id=42, chunk_index=1, content="不要切 SQLite。", content_hash="raw-1"))
        return rows

    monkeypatch.setattr(recall_module, "search_vectors", fake_search_vectors)
    monkeypatch.setattr(recall_module, "get_personas_by_ids", fake_get_personas_by_ids)
    monkeypatch.setattr(recall_module, "get_scenarios_by_ids", fake_get_scenarios_by_ids)
    monkeypatch.setattr(recall_module, "get_memories_by_ids", fake_get_memories_by_ids)
    monkeypatch.setattr(recall_module, "get_memory_events_by_ids", fake_get_memory_events_by_ids)
    monkeypatch.setattr(recall_module, "list_attachments_by_event_ids", fake_list_attachments_by_event_ids)
    monkeypatch.setattr(recall_module, "get_event_chunks", fake_get_event_chunks)
    result = await recall_module.recall_memory_bundle(
        session=None,
        session_id="s1",
        user_id="u1",
        query="你记得我的偏好和当前项目约束吗？",
    )

    assert result.recall_route == "scenario_query"
    assert result.recall_quality in {"strong", "medium"}
    assert result.used_fallback is False
    assert result.recalled_scenario_ids == [21]
    assert result.recalled_persona_ids == [31]
    assert result.recalled_summary_event_ids == [41]
    assert result.recalled_conversation_ids == [42]
    assert result.recalled_summaries
    assert result.vector_hits
    assert result.summary_vector_hits
    assert result.raw_vector_hits
    assert result.recalled_memories == []
    assert "[相关长文本摘要]" in result.summary_context_text
    assert "[相关原始对话片段]" in result.raw_chunk_context_text
    assert result.recalled_conversations[0].attachment_refs[0]["attachment_id"] == "att-raw"
    assert "[稳定用户画像]" in result.model_input
    assert "[相关场景]" in result.model_input
    assert "[相关长文本摘要]" in result.model_input


@pytest.mark.asyncio
async def test_recall_memory_bundle_backfills_scenario_from_memory_scene_hint(monkeypatch):
    """只命中 L1 memory 时，应借助 scene_hint 补出对应 L2 scenario。"""
    now = datetime.now(UTC)
    memory = FakeMemory(
        id=71,
        content="用户偏好中文注释，解释保持简洁。",
        priority=92,
        created_at=now,
        updated_at=now,
        scene_hint="中文协作与简洁表达偏好",
    )
    scenario = SimpleNamespace(
        id=72,
        title="中文协作与简洁表达偏好",
        summary="用户长期偏好中文注释和简洁解释。",
        scenario_type="preference",
        source_memory_ids=[71],
    )
    hits = [
        SimpleNamespace(
            doc_type="memory",
            sql_id=71,
            user_id="u1",
            session_id="s1",
            chunk_index=0,
            role=None,
            score=0.91,
            content_hash="m",
        )
    ]

    async def fake_search_vectors(query, *, user_id, session_id, limit_by_type=None, top_k=12):
        return hits

    async def fake_get_personas_by_ids(session, ids):
        return []

    async def fake_get_scenarios_by_ids(session, ids):
        return []

    async def fake_list_scenarios_by_user(session, *, user_id, limit=20):
        return [scenario]

    async def fake_get_memories_by_ids(session, ids):
        return [memory] if ids else []

    async def fake_get_memory_events_by_ids(session, ids):
        return []

    async def fake_get_recent_extractable_events(session, *, session_id, limit=10):
        return []

    async def fake_list_attachments_by_event_ids(session, event_ids):
        return {}

    async def fake_get_event_chunks(session, *, event_ids, chunk_type=None):
        return []

    monkeypatch.setattr(recall_module, "search_vectors", fake_search_vectors)
    monkeypatch.setattr(recall_module, "get_personas_by_ids", fake_get_personas_by_ids)
    monkeypatch.setattr(recall_module, "get_scenarios_by_ids", fake_get_scenarios_by_ids)
    monkeypatch.setattr(recall_module, "list_scenarios_by_user", fake_list_scenarios_by_user)
    monkeypatch.setattr(recall_module, "get_memories_by_ids", fake_get_memories_by_ids)
    monkeypatch.setattr(recall_module, "get_memory_events_by_ids", fake_get_memory_events_by_ids)
    monkeypatch.setattr(recall_module, "get_recent_extractable_events", fake_get_recent_extractable_events)
    monkeypatch.setattr(recall_module, "list_attachments_by_event_ids", fake_list_attachments_by_event_ids)
    monkeypatch.setattr(recall_module, "get_event_chunks", fake_get_event_chunks)
    monkeypatch.setattr("app.adapters.task_context.get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX="/tmp/not-used"))

    result = await recall_module.recall_memory_bundle(
        session=None,
        session_id="s1",
        user_id="u1",
        query="你记得我的协作偏好吗？",
    )

    assert result.recalled_scenario_ids == [72]
    assert "中文协作与简洁表达偏好" in result.scenario_context_text
    assert result.recall_trace["scene_hint_scenario_ids"] == [72]
    assert result.recall_trace["scene_hint_bridge_summary"]["status"] == "bridged"
    assert result.recall_trace["scene_hint_bridge_summary"]["bridged_scenario_ids"] == [72]
    assert result.recall_trace["scene_hint_bridge_summary"]["memory_hints"][0]["memory_id"] == 71


@pytest.mark.asyncio
async def test_recall_memory_bundle_does_not_use_recent_event_fallback_for_non_evidence_query(monkeypatch, tmp_path):
    """普通高层问题不再拿最近原话兜底，避免把当前输入回声式注入模型。"""
    fallback_event = SimpleNamespace(
        id=51,
        event_id="evt-51",
        event_type="user_message",
        source="user",
        actor="user",
        content_text="请保留 MySQL 和 Redis，不要切 SQLite。",
        summary_text="项目约束：保留 MySQL 和 Redis，不切 SQLite。",
        content_json={},
    )

    async def fake_search_vectors(query, *, user_id, session_id, limit_by_type=None, top_k=12):
        return []

    async def fake_get_personas_by_ids(session, ids):
        return []

    async def fake_get_scenarios_by_ids(session, ids):
        return []

    async def fake_get_memories_by_ids(session, ids):
        return []

    async def fake_get_memory_events_by_ids(session, ids):
        return [fallback_event for _ in ids]

    async def fake_get_recent_extractable_events(session, *, session_id, limit=10):
        return [fallback_event]

    async def fake_list_attachments_by_event_ids(session, event_ids):
        return {}

    async def fake_get_event_chunks(session, *, event_ids, chunk_type=None):
        if chunk_type == "summary":
            return [SimpleNamespace(event_id=51, chunk_index=0, content=fallback_event.summary_text, content_hash="sum")]
        if chunk_type == "raw":
            return [SimpleNamespace(event_id=51, chunk_index=0, content=fallback_event.content_text, content_hash="raw")]
        return []

    monkeypatch.setattr(recall_module, "search_vectors", fake_search_vectors)
    monkeypatch.setattr(recall_module, "get_personas_by_ids", fake_get_personas_by_ids)
    monkeypatch.setattr(recall_module, "get_scenarios_by_ids", fake_get_scenarios_by_ids)
    monkeypatch.setattr(recall_module, "get_memories_by_ids", fake_get_memories_by_ids)
    monkeypatch.setattr(recall_module, "get_memory_events_by_ids", fake_get_memory_events_by_ids)
    monkeypatch.setattr(recall_module, "get_recent_extractable_events", fake_get_recent_extractable_events)
    monkeypatch.setattr(recall_module, "list_attachments_by_event_ids", fake_list_attachments_by_event_ids)
    monkeypatch.setattr(recall_module, "get_event_chunks", fake_get_event_chunks)
    result = await recall_module.recall_memory_bundle(
        session=None,
        session_id="s1",
        user_id="u1",
        query="这个项目现在的约束是什么？",
    )

    assert result.used_fallback is False
    assert result.recall_quality == "empty"
    assert result.recall_trace["decision_summary"]["fallback_count"] == 0
    assert result.recall_trace["fallback_hits"] == []
    assert result.fused_hits == []
    assert result.summary_context_text == ""
    assert "[相关原始对话片段]" not in result.model_input
    # memo 主链不再读取 adapters/task_context，短期工具上下文由宿主适配层自行注入。
    assert result.task_context_text == ""
    assert result.task_context_refs == []
    assert "tool_search_1" not in result.model_input


@pytest.mark.asyncio
async def test_recall_memory_bundle_excludes_current_turn_l0_vector_hits(monkeypatch):
    """本轮刚 capture 的用户问题不能作为本轮 L0 历史证据注入或展示。"""
    current_event = SimpleNamespace(
        id=81,
        event_id="evt-current",
        user_id="u1",
        session_id="s1",
        turn_id="turn-current",
        event_type="user_message",
        source="user",
        actor="user",
        content_text="我是谁",
        summary_text="用户询问自己是谁。",
        content_json={},
    )
    current_hit = SimpleNamespace(
        doc_type="conversation_chunk",
        sql_id=81,
        event_id="evt-current",
        user_id="u1",
        session_id="s1",
        chunk_index=0,
        role="user",
        score=0.99,
        content_hash="raw-current",
    )

    async def fake_search_vectors(query, *, user_id, session_id, limit_by_type=None, top_k=12):
        return [current_hit]

    async def fake_search_keyword_hits(*args, **kwargs):
        return []

    async def fake_get_personas_by_ids(session, ids):
        return []

    async def fake_get_scenarios_by_ids(session, ids):
        return []

    async def fake_get_memories_by_ids(session, ids):
        return []

    async def fake_get_memory_events_by_ids(session, ids):
        return [current_event for item in ids if item == 81]

    async def fake_list_attachments_by_event_ids(session, event_ids):
        return {}

    async def fake_get_event_chunks(session, *, event_ids, chunk_type=None):
        if event_ids and chunk_type == "raw":
            return [SimpleNamespace(event_id=81, chunk_index=0, content=current_event.content_text, content_hash="raw-current")]
        return []

    monkeypatch.setattr(recall_module, "search_vectors", fake_search_vectors)
    monkeypatch.setattr(recall_module, "search_keyword_hits", fake_search_keyword_hits)
    monkeypatch.setattr(recall_module, "get_personas_by_ids", fake_get_personas_by_ids)
    monkeypatch.setattr(recall_module, "get_scenarios_by_ids", fake_get_scenarios_by_ids)
    monkeypatch.setattr(recall_module, "get_memories_by_ids", fake_get_memories_by_ids)
    monkeypatch.setattr(recall_module, "get_memory_events_by_ids", fake_get_memory_events_by_ids)
    monkeypatch.setattr(recall_module, "list_attachments_by_event_ids", fake_list_attachments_by_event_ids)
    monkeypatch.setattr(recall_module, "get_event_chunks", fake_get_event_chunks)

    result = await recall_module.recall_memory_bundle(
        session=None,
        session_id="s1",
        user_id="u1",
        query="我是谁",
        exclude_turn_id="turn-current",
    )

    assert result.recalled_conversation_ids == []
    assert result.raw_vector_hits == []
    assert result.vector_hits == []
    assert result.fused_hits == []
    assert result.raw_chunk_context_text == ""
    assert "[相关原始对话片段]" not in result.model_input
    assert "- 用户: 我是谁" not in result.model_input


@pytest.mark.asyncio
async def test_evidence_query_falls_back_to_recent_raw_events_when_high_level_hits_exist(monkeypatch):
    """证据型问题即使命中 L1，也应补 raw chunk，避免只有高层总结无法下钻原文。"""
    now = datetime.now(UTC)
    memory = FakeMemory(id=61, content="memo 项目保留 MySQL 和 Redis。", priority=92, created_at=now, updated_at=now, memory_type="constraint")
    fallback_event = SimpleNamespace(
        id=71,
        event_id="evt-71",
        event_type="user_message",
        source="user",
        actor="user",
        content_text="这个 memo 项目保留 MySQL 和 Redis，不要切 SQLite。",
        summary_text="",
        content_json={},
    )
    hits = [
        SimpleNamespace(
            doc_type="memory",
            sql_id=61,
            event_id=None,
            user_id="u1",
            session_id="s1",
            chunk_index=0,
            role=None,
            score=0.91,
            content_hash="memory:61",
        )
    ]

    async def fake_search_vectors(query, *, user_id, session_id, limit_by_type=None, top_k=12):
        return hits

    async def fake_search_keyword_hits(*args, **kwargs):
        return []

    async def fake_get_personas_by_ids(session, ids):
        return []

    async def fake_get_scenarios_by_ids(session, ids):
        return []

    async def fake_get_memories_by_ids(session, ids):
        return [memory]

    async def fake_get_recent_extractable_events(session, *, session_id, limit=10):
        return [fallback_event]

    async def fake_list_attachments_by_event_ids(session, event_ids):
        return {}

    async def fake_get_event_chunks(session, *, event_ids, chunk_type=None):
        if chunk_type == "raw":
            return [SimpleNamespace(event_id=71, chunk_index=0, content=fallback_event.content_text, content_hash="raw-71")]
        return []

    monkeypatch.setattr(recall_module, "search_vectors", fake_search_vectors)
    monkeypatch.setattr(recall_module, "search_keyword_hits", fake_search_keyword_hits)
    monkeypatch.setattr(recall_module, "get_personas_by_ids", fake_get_personas_by_ids)
    monkeypatch.setattr(recall_module, "get_scenarios_by_ids", fake_get_scenarios_by_ids)
    monkeypatch.setattr(recall_module, "get_memories_by_ids", fake_get_memories_by_ids)
    monkeypatch.setattr(recall_module, "get_recent_extractable_events", fake_get_recent_extractable_events)
    monkeypatch.setattr(recall_module, "list_attachments_by_event_ids", fake_list_attachments_by_event_ids)
    monkeypatch.setattr(recall_module, "get_event_chunks", fake_get_event_chunks)

    result = await recall_module.recall_memory_bundle(
        session=None,
        session_id="s1",
        user_id="u1",
        query="把我当时的原话和证据给我看",
    )

    assert result.recall_route == "evidence_query"
    assert result.used_fallback is True
    assert result.recalled_memory_ids == [61]
    assert result.recalled_conversation_ids == [71]
    assert "不要切 SQLite" in result.raw_chunk_context_text
    assert result.recall_trace["fallback_reasons"] == ["evidence_route_missing_raw_chunk"]
    assert result.recall_trace["decision_summary"]["drill_down_reason"] == "evidence_route_filled_from_recent_events"


@pytest.mark.asyncio
async def test_recall_memory_bundle_keyword_strategy_skips_vector_lane(monkeypatch):
    """RECALL_STRATEGY=keyword 时不应调用 Milvus 向量 lane。"""
    now = datetime.now(UTC)
    memory = FakeMemory(
        id=61,
        content="用户偏好中文注释，解释保持简洁。",
        priority=90,
        created_at=now,
        updated_at=now,
    )
    keyword_hit = SimpleNamespace(
        doc_type="memory",
        sql_id=61,
        user_id="u1",
        session_id="s1",
        chunk_index=0,
        role=None,
        score=1.0,
        content_hash="keyword:memory:61",
    )
    fake_settings = SimpleNamespace(
        recall_strategy="keyword",
        RECALL_VECTOR_TOP_K=99,
        RECALL_TRACE_ENABLED=False,
        recall_config_snapshot={"strategy": "keyword", "vector_top_k": 99, "limits": {}, "trace_enabled": False},
        recall_default_limits={
            "persona": 1,
            "scenario": 1,
            "memory": 3,
            "conversation_summary": 0,
            "conversation_chunk": 0,
        },
    )

    async def fake_search_vectors(*args, **kwargs):
        raise AssertionError("keyword strategy should not call vector search")

    async def fake_search_keyword_hits(*args, **kwargs):
        return [keyword_hit]

    async def fake_get_personas_by_ids(session, ids):
        return []

    async def fake_get_scenarios_by_ids(session, ids):
        return []

    async def fake_get_memories_by_ids(session, ids):
        return [memory] if ids else []

    async def fake_get_memory_events_by_ids(session, ids):
        return []

    async def fake_get_recent_extractable_events(session, *, session_id, limit=10):
        return []

    async def fake_list_attachments_by_event_ids(session, event_ids):
        return {}

    async def fake_get_event_chunks(session, *, event_ids, chunk_type=None):
        return []

    monkeypatch.setattr(recall_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(recall_module, "search_vectors", fake_search_vectors)
    monkeypatch.setattr(recall_module, "search_keyword_hits", fake_search_keyword_hits)
    monkeypatch.setattr(recall_module, "get_personas_by_ids", fake_get_personas_by_ids)
    monkeypatch.setattr(recall_module, "get_scenarios_by_ids", fake_get_scenarios_by_ids)
    monkeypatch.setattr(recall_module, "get_memories_by_ids", fake_get_memories_by_ids)
    monkeypatch.setattr(recall_module, "get_memory_events_by_ids", fake_get_memory_events_by_ids)
    monkeypatch.setattr(recall_module, "get_recent_extractable_events", fake_get_recent_extractable_events)
    monkeypatch.setattr(recall_module, "list_attachments_by_event_ids", fake_list_attachments_by_event_ids)
    monkeypatch.setattr(recall_module, "get_event_chunks", fake_get_event_chunks)
    monkeypatch.setattr("app.adapters.task_context.get_settings", lambda: SimpleNamespace(TARGET_FILE_SANDBOX="/tmp/not-used"))

    result = await recall_module.recall_memory_bundle(
        session=None,
        session_id="s1",
        user_id="u1",
        query="你记得我的协作偏好吗？",
    )

    assert result.vector_hits == []
    assert result.keyword_hits == [keyword_hit]
    assert result.fused_hits == [keyword_hit]
    assert result.recall_trace["recall_strategy"] == "keyword"
    assert result.recall_trace_path is None
    assert result.recalled_memory_ids == [61]
