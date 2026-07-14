"""Recall 检索运维报告：只服务 CLI / 诊断面板。

这里不参与真正的 recall 排序、融合、裁剪和注入；它只是把当前检索后端
配置翻译成人能看懂的状态报告。这样 `app.memo.recall` 可以专注主链：
向量/关键词召回 -> MySQL 回表 -> 分层注入。
"""

from __future__ import annotations

from typing import Any

from app.core.config import get_settings
from app.integrations.keyword_index import get_keyword_index

# 与 recall 主链当前 RRF 融合常量保持一致。这里放本地副本，是为了让
# `memo retrieval-status` 这种运维命令不必加载完整 recall 主流程。
RRF_K = 60


def build_retrieval_backend_report() -> dict[str, Any]:
    """生成检索后端能力报告，专门服务 CLI / 诊断面板。

    这份报告回答的是“当前 recall 后端处于什么状态”，不是“本轮召回该选谁”。
    因此它被放在 ops 层，避免运维说明混进 recall 主流程。
    """

    settings = get_settings()
    # 先把总策略拆成向量 lane / 关键词 lane 的开关，后面所有诊断说明都基于这两个事实展开。
    strategy = settings.recall_strategy
    keyword_backend = settings.recall_keyword_backend
    vector_enabled = strategy in {"embedding", "hybrid"}
    keyword_enabled = strategy in {"keyword", "hybrid"} and keyword_backend != "disabled"
    keyword_backend_labels = {
        "like_bm25": "SQL LIKE candidate fetch + local BM25 rerank",
        "mysql_fulltext": "MySQL FULLTEXT / MATCH AGAINST",
        "external_bm25": "External BM25 service/index",
        "disabled": "disabled",
    }
    readiness = (
        "production_fts_ready"
        if keyword_backend in {"mysql_fulltext", "external_bm25"}
        else "fallback_keyword_lane"
        if keyword_backend == "like_bm25"
        else "keyword_disabled"
    )
    next_actions: list[str] = []
    # 这里返回的 next_actions 不是程序自动执行的动作，而是给运维/开发的人工排查建议。
    if strategy == "embedding":
        next_actions.append("当前只走向量；如需 Tencent 风格 hybrid，请设置 RECALL_STRATEGY=hybrid。")
    if keyword_backend == "like_bm25":
        next_actions.append("关键词 lane 仍是 LIKE 候选 + 本地 BM25；下一步可接 MySQL FULLTEXT 或独立 BM25。")
        next_actions.append("接正式 FTS 后仍保留 RRF trace 字段：vector_score / keyword_score / fused_score。")
    if keyword_backend == "mysql_fulltext":
        next_actions.append("当前 keyword lane 已走 MySQL FULLTEXT；请确认 20260706_0014 迁移已在目标库执行。")
        next_actions.append("中文召回质量依赖 MySQL 分词/ngram 配置；效果弱时可切回 like_bm25 或接独立 BM25。")
    if keyword_backend == "external_bm25":
        next_actions.append("当前 keyword lane 已走独立 BM25；如召回为空，请先执行 memo reindex 重建关键词索引。")
    if keyword_backend == "disabled":
        next_actions.append("关键词 lane 已关闭；向量不可用时只能走最近事件 fallback。")
    if vector_enabled:
        next_actions.append("确认 Milvus collection 与 MySQL 真源一致；必要时运行 memo reindex --dry-run。")
    # 报告结构尽量稳定，便于 CLI、前端调试面板和诊断导出复用同一份字段。
    bm25_status = get_keyword_index().status() if keyword_backend == "external_bm25" else None
    return {
        "strategy": strategy,
        "keyword_backend": keyword_backend,
        "keyword_backend_label": keyword_backend_labels.get(keyword_backend, keyword_backend),
        "readiness": readiness,
        "vector_lane": {
            "enabled": vector_enabled,
            "backend": "milvus",
            "top_k": settings.RECALL_VECTOR_TOP_K,
            "collection": settings.MILVUS_COLLECTION_NAME,
        },
        "keyword_lane": {
            "enabled": keyword_enabled,
            "backend": keyword_backend,
            "description": keyword_backend_labels.get(keyword_backend, keyword_backend),
            "current_candidate_fetch": "LIKE"
            if keyword_backend == "like_bm25"
            else "MATCH_AGAINST"
            if keyword_backend == "mysql_fulltext"
            else keyword_backend,
            "current_reranker": "local_bm25"
            if keyword_backend == "like_bm25"
            else "mysql_fulltext_score+local_bm25"
            if keyword_backend == "mysql_fulltext"
            else keyword_backend,
            "index_path": (bm25_status or {}).get("path"),
            "document_count": (bm25_status or {}).get("document_count"),
        },
        "fusion": {
            "enabled": strategy == "hybrid" and vector_enabled and keyword_enabled,
            "method": "RRF" if strategy == "hybrid" else "single_lane",
            "rrf_k": RRF_K,
        },
        "trace_fields": [
            "route_scores",
            "route_matches",
            "vector_hits",
            "keyword_hits",
            "fused_hits",
            "drop_reasons",
            "context_budget_summary",
        ],
        "limits": settings.recall_default_limits,
        "next_actions": next_actions,
    }
