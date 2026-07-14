"""Recall trace 投影：把召回结果解释成可下钻的白盒记录。

这个文件是 `app.memo.recall` 的内部辅助，不是第二条业务主线：
- recall.py 负责检索、融合、裁剪和生成 model_input
- 本文件负责把已生成的 recall_trace 写成 Markdown，并整理下钻地图

拆出来的原因是让 recall 主流程更短、更像步骤清单；trace 仍然服务
Tencent 风格“高层先注入、证据可下钻”的主干能力。
"""

from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

from app.core.config import get_settings
from app.db.models.persona import Persona
from app.db.models.scenario import Scenario


def _trace_json_block(value: Any) -> str:
    """把 trace 数据稳定写成 JSON，避免 Markdown 里出现 Python repr。"""
    return json.dumps(value or [], ensure_ascii=False, indent=2, default=str)


def _safe_projection_filename(value: str) -> str:
    """把场景标题转换成和 scenario_blocks 一致的安全文件名。"""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff.-]+", "-", value.strip())
    return cleaned.strip("-")[:80] or "scenario"


def _projection_sandbox_root() -> Path:
    """读取白盒投影根目录，测试只 mock 部分 Settings 时使用安全兜底。"""
    return Path(getattr(get_settings(), "TARGET_FILE_SANDBOX", "/tmp/memo"))


def _projection_file_ref(path: Path, *, extra: dict[str, Any] | None = None, exists_override: bool | None = None) -> dict[str, Any]:
    """生成 trace.md 里展示的白盒投影文件引用。"""
    sandbox = _projection_sandbox_root()
    try:
        # 在 sandbox 内优先展示相对路径，trace 更短也更适合前端/Markdown 阅读。
        relative_path = str(path.relative_to(sandbox))
    except ValueError:
        # 非 sandbox 文件退回绝对路径，避免 relative_to 报错后把引用直接丢失。
        relative_path = str(path)
    payload: dict[str, Any] = {
        "path": str(path),
        "relative_path": relative_path,
        "exists": bool(path.exists()) if exists_override is None else exists_override,
    }
    if extra:
        payload.update(extra)
    return payload


def _build_recall_projection_paths(
    *,
    user_id: str,
    session_id: str,
    persona: Persona | None,
    scenarios: list[Scenario],
) -> dict[str, Any]:
    """整理本轮 recall 相关的白盒投影入口。"""
    sandbox = _projection_sandbox_root()
    # 先构造固定骨架，即使某些层没命中，也让 trace 结构保持稳定可消费。
    result: dict[str, Any] = {
        "recall_trace_dir": _projection_file_ref(sandbox / "recall_traces" / user_id / session_id),
        "persona": None,
        "scenario_blocks": [],
    }
    if persona is not None:
        result["persona"] = _projection_file_ref(
            sandbox / "persona" / user_id / "persona.md",
            extra={"persona_id": getattr(persona, "id", None), "user_id": user_id},
        )
    for scenario in scenarios:
        scenario_id = getattr(scenario, "id", None)
        title = str(getattr(scenario, "title", "") or "scenario")
        if scenario_id is None:
            continue
        result["scenario_blocks"].append(
            _projection_file_ref(
                sandbox / "scenario_blocks" / user_id / f"{scenario_id}-{_safe_projection_filename(title)}.md",
                extra={"scenario_id": scenario_id, "title": title, "user_id": user_id},
            )
        )
    # 返回的是“可访问入口地图”，不是文件内容本身；真正下钻时再按路径打开。
    return result


def _build_recall_drilldown_map(trace: dict[str, Any]) -> dict[str, Any]:
    """把本轮可回源对象整理成固定下钻地图。

    Tencent 风格的 recall 不是把底层证据一次性全塞上下文，而是高层先注入，
    需要证据时再按 id 下钻。这个 map 给人和 agent 一个稳定入口。
    """
    task_refs = trace.get("selected_task_context_refs") if isinstance(trace.get("selected_task_context_refs"), list) else []
    task_node_ids = [item.get("node_id") for item in task_refs if isinstance(item, dict) and item.get("node_id")]
    raw_chunk_keys = list(trace.get("dropped_raw_chunk_keys", []) or [])
    drop_reasons = trace.get("drop_reasons") if isinstance(trace.get("drop_reasons"), dict) else {}
    for item in drop_reasons.get("raw_chunks", []) if isinstance(drop_reasons.get("raw_chunks"), list) else []:
        if isinstance(item, dict) and item.get("chunk_key") and item["chunk_key"] not in raw_chunk_keys:
            # 即使 raw chunk 因预算或高层覆盖被裁掉，也保留它的 key 供后续证据下钻。
            raw_chunk_keys.append(item["chunk_key"])

    persona_ids = trace.get("selected_persona_ids", []) or []
    scenario_ids = trace.get("selected_scenario_ids", []) or []
    memory_ids = trace.get("selected_memory_ids", []) or []
    summary_event_ids = trace.get("selected_summary_event_ids", []) or []
    raw_event_ids = trace.get("selected_raw_event_ids", []) or []
    attachment_ids = trace.get("selected_attachment_ids", []) or []

    chain = [
        {
            "level": "persona",
            "ids": persona_ids,
            "tool": "memo_drill_down_persona",
            "next": "scenario",
            "purpose": "先确认稳定用户画像是否足够解释回答方向。",
        },
        {
            "level": "scenario",
            "ids": scenario_ids,
            "tool": "memo_drill_down_scenario",
            "next": "memory",
            "purpose": "查看 L2 场景块、操作时间线和 source_memory_ids。",
        },
        {
            "level": "memory",
            "ids": memory_ids,
            "tool": "memo_drill_down_memory",
            "next": "event_or_attachment",
            "purpose": "沿 L1 source_refs 回到原始 event、附件或派生 chunk。",
        },
        {
            "level": "event_summary",
            "ids": summary_event_ids,
            "tool": "memo_drill_down_event",
            "next": "raw_event_or_attachment",
            "purpose": "查看长文本摘要命中的原始事件和附件引用。",
        },
        {
            "level": "raw_event",
            "ids": raw_event_ids,
            "tool": "memo_drill_down_event",
            "next": "attachment",
            "purpose": "查看少量原文证据片段背后的事件真源。",
        },
        {
            "level": "attachment",
            "ids": attachment_ids,
            "tool": "memo_drill_down_attachment",
            "next": "source_event",
            "purpose": "回到附件文件真源、哈希、路径和来源事件。",
        },
        {
            "level": "task_context",
            "ids": task_node_ids,
            "tool": "memo_drill_down_task_node",
            "next": "ref_file",
            "purpose": "下钻短期工具日志、网页、代码输出等 offload refs。",
        },
    ]

    return {
        "recommended_order": [
            "persona_ids",
            "scenario_ids",
            "memory_ids",
            "summary_event_ids",
            "raw_event_ids",
            "attachment_ids",
            "task_node_ids",
            "raw_chunk_keys",
        ],
        "chain": chain,
        "persona_ids": persona_ids,
        "scenario_ids": scenario_ids,
        "memory_ids": memory_ids,
        "summary_event_ids": summary_event_ids,
        "raw_event_ids": raw_event_ids,
        "attachment_ids": attachment_ids,
        "task_node_ids": task_node_ids,
        "raw_chunk_keys": raw_chunk_keys,
        "next_actions": [
            "先看 persona/scenario 判断高层记忆是否足够。",
            "若回答需要证据，再用 memory_ids / summary_event_ids / raw_event_ids / attachment_ids 回表。",
            "若涉及短期工具链，优先用 task_node_ids 下钻 task_context refs。",
        ],
    }


def _build_recall_evidence_chain_summary(trace: dict[str, Any]) -> dict[str, Any]:
    """把本轮 recall 的分层证据链压成一眼可读的摘要。"""
    selected_context = trace.get("selected_context") if isinstance(trace.get("selected_context"), dict) else {}
    drilldown_map = trace.get("drilldown_map") if isinstance(trace.get("drilldown_map"), dict) else _build_recall_drilldown_map(trace)
    projection_paths = trace.get("projection_paths") if isinstance(trace.get("projection_paths"), dict) else {}
    context_key_by_level = {
        "persona": "persona_context_text",
        "scenario": "scenario_context_text",
        "memory": "memory_context_text",
        "event_summary": "summary_context_text",
        "raw_event": "raw_chunk_context_text",
        "attachment": "raw_chunk_context_text",
        "task_context": "task_context_text",
    }
    projection_key_by_level = {
        "persona": "persona",
        "scenario": "scenario_blocks",
        "event_summary": "recall_trace",
        "raw_event": "recall_trace",
        "attachment": "recall_trace",
        "task_context": "recall_trace",
    }
    layers: list[dict[str, Any]] = []
    for item in drilldown_map.get("chain", []) if isinstance(drilldown_map.get("chain"), list) else []:
        if not isinstance(item, dict):
            continue
        level = str(item.get("level") or "")
        context_text = str(selected_context.get(context_key_by_level.get(level, ""), "") or "")
        projection_key = projection_key_by_level.get(level)
        # 每层同时保留“注入了多少文本”和“有没有可打开投影文件”，方便白盒解释。
        layers.append(
            {
                "level": level,
                "ids": item.get("ids") or [],
                "tool": item.get("tool"),
                "next": item.get("next"),
                "context_present": bool(context_text.strip()),
                "context_chars": len(context_text),
                "projection_ref": projection_paths.get(projection_key) if projection_key else None,
            }
        )
    active_layers = [item["level"] for item in layers if item.get("ids") or item.get("context_present")]
    return {
        "order": [item.get("level") for item in layers],
        "active_layers": active_layers,
        "layers": layers,
        "next_actions": [
            "先看 persona/scenario 是否已经解释回答方向。",
            "如果需要事实证据，再沿 memory -> event_summary/raw_event -> attachment 下钻。",
            "如果 task_context 有命中，用 task_node id 回到短期工具日志或引用文件。",
        ],
    }


def _collect_attachment_ids_from_views(*view_groups: list[SimpleNamespace]) -> list[str]:
    """从本轮已选摘要/原文证据里收集附件业务 id。"""
    seen: set[str] = set()
    ids: list[str] = []
    for views in view_groups:
        for view in views:
            for ref in getattr(view, "attachment_refs", []) or []:
                if not isinstance(ref, dict):
                    continue
                attachment_id = str(ref.get("attachment_id") or "").strip()
                # 这里去重按业务 attachment_id 做，而不是按 SQL id，
                # 因为 trace 主要面向跨层回源和外部展示。
                if attachment_id and attachment_id not in seen:
                    seen.add(attachment_id)
                    ids.append(attachment_id)
    return ids


def _build_recall_trace_human_diagnosis(trace: dict[str, Any]) -> str:
    """生成给人先看的 recall 排障摘要。"""
    budget = trace.get("context_budget_summary") if isinstance(trace.get("context_budget_summary"), dict) else {}
    layer_policy = trace.get("layer_policy_summary") if isinstance(trace.get("layer_policy_summary"), dict) else {}
    layer_injection = trace.get("layer_injection_summary") if isinstance(trace.get("layer_injection_summary"), dict) else {}
    scene_hint_bridge = trace.get("scene_hint_bridge_summary") if isinstance(trace.get("scene_hint_bridge_summary"), dict) else {}
    layers = budget.get("layers") if isinstance(budget.get("layers"), dict) else {}
    trim_actions = budget.get("trim_actions") if isinstance(budget.get("trim_actions"), list) else []
    drop_reasons = trace.get("drop_reasons") if isinstance(trace.get("drop_reasons"), dict) else {}
    memory_trim_policy = trace.get("memory_trim_policy_summary") if isinstance(trace.get("memory_trim_policy_summary"), dict) else {}
    route_scores = trace.get("route_scores") if isinstance(trace.get("route_scores"), dict) else {}
    route_matches = trace.get("route_matches") if isinstance(trace.get("route_matches"), dict) else {}
    drilldown_map = trace.get("drilldown_map") if isinstance(trace.get("drilldown_map"), dict) else _build_recall_drilldown_map(trace)

    selected_ids = {
        "persona": trace.get("selected_persona_ids", []),
        "scenario": trace.get("selected_scenario_ids", []),
        "memory": trace.get("selected_memory_ids", []),
        "summary_event": trace.get("selected_summary_event_ids", []),
        "raw_event": trace.get("selected_raw_event_ids", []),
        "attachment": trace.get("selected_attachment_ids", []),
        "task_node": drilldown_map.get("task_node_ids", []),
        "raw_chunk": drilldown_map.get("raw_chunk_keys", []),
    }
    trimmed_layers = sorted({str(item.get("layer")) for item in trim_actions if isinstance(item, dict) and item.get("layer")})
    dropped_counts = {
        "memories": len(drop_reasons.get("memories", []) if isinstance(drop_reasons.get("memories"), list) else []),
        "summaries": len(drop_reasons.get("summaries", []) if isinstance(drop_reasons.get("summaries"), list) else []),
        "raw_chunks": len(drop_reasons.get("raw_chunks", []) if isinstance(drop_reasons.get("raw_chunks"), list) else []),
        "context_budget": len(drop_reasons.get("context_budget", []) if isinstance(drop_reasons.get("context_budget"), list) else []),
    }

    layer_rows = []
    for name, info in sorted(layers.items()):
        if isinstance(info, dict):
            layer_rows.append(
                f"- {name}: chars={info.get('chars', 0)}, budget={info.get('budget_chars', '')}, over={info.get('over_budget_chars', 0)}"
            )
    if not layer_rows:
        layer_rows.append("- 无预算明细")

    # 这里生成的是给人先扫一眼的排障摘要；完整字段仍在 trace JSON 和 Markdown 其他章节里。
    return (
        "## Human Diagnosis\n\n"
        f"- route: {trace.get('recall_route')}\n"
        f"- quality: {trace.get('recall_quality')}\n"
        f"- strategy: {trace.get('recall_strategy')}\n"
        f"- used_fallback: {trace.get('used_fallback')}\n"
        f"- layer_policy_status: {layer_policy.get('status')}\n"
        f"- layer_policy_next_action: {layer_policy.get('next_action')}\n"
        f"- layer_injection_status: {layer_injection.get('status')}\n"
        f"- layer_injection_next_action: {layer_injection.get('next_action')}\n"
        f"- layer_injection_enabled_layers: {layer_injection.get('enabled_layers', [])}\n"
        f"- layer_injection_selected_counts: {layer_injection.get('selected_counts', {})}\n"
        f"- layer_injection_l1_role: {layer_injection.get('l1_role')}\n"
        f"- layer_injection_high_level_covers_l1: {layer_injection.get('high_level_covers_l1')}\n"
        f"- memory_trim_status: {memory_trim_policy.get('status')}\n"
        f"- memory_trim_next_action: {memory_trim_policy.get('next_action')}\n"
        f"- memory_trim_dropped_by_reason: {memory_trim_policy.get('dropped_by_reason', {})}\n"
        f"- memory_trim_dropped_by_coverage_layer: {memory_trim_policy.get('dropped_by_coverage_layer', {})}\n"
        f"- scene_hint_bridge_status: {scene_hint_bridge.get('status')}\n"
        f"- scene_hint_bridge_next_action: {scene_hint_bridge.get('next_action')}\n"
        f"- scene_hint_bridge_scenario_ids: {scene_hint_bridge.get('bridged_scenario_ids', [])}\n"
        f"- route_scores: {route_scores}\n"
        f"- route_matches: {route_matches}\n"
        f"- total_model_input_chars: {budget.get('total_model_input_chars')}\n"
        f"- budget_limit_chars: {budget.get('budget_limit_chars')}\n"
        f"- largest_layer: {budget.get('largest_layer') or 'unknown'}\n"
        f"- trimmed_layers: {trimmed_layers}\n"
        f"- dropped_counts: {dropped_counts}\n"
        f"- drilldown_ids: {selected_ids}\n\n"
        f"- drilldown_order: {drilldown_map.get('recommended_order', [])}\n\n"
        "### Layer Budget Quick View\n\n"
        + "\n".join(layer_rows)
        + "\n\n"
        "### First Check\n\n"
        "- 如果 `trimmed_layers` 非空，优先看是否因为上下文预算裁掉了 raw/task/summary。\n"
        "- 如果 `dropped_counts.memories` 很高，优先看 persona/scenario 是否已经覆盖同主题 L1。\n"
        "- 如果 `used_fallback=true`，优先检查向量/关键词召回是否为空或不可用。\n\n"
    )


def _write_recall_trace_markdown(
    *,
    user_id: str,
    session_id: str,
    query: str,
    trace: dict[str, Any],
) -> str | None:
    """把本轮 recall 诊断写成 Markdown 镜像。"""
    try:
        root = Path(get_settings().TARGET_FILE_SANDBOX) / "recall_traces" / user_id / session_id
        root.mkdir(parents=True, exist_ok=True)
        # 文件名带 UTC 时间戳，便于同一 session 多轮 recall 形成稳定时间线。
        path = root / f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S-%f')}.md"
        selected_context = trace.get("selected_context", {}) or {}
        drilldown_map = trace.get("drilldown_map") if isinstance(trace.get("drilldown_map"), dict) else _build_recall_drilldown_map(trace)
        trace["drilldown_map"] = drilldown_map
        if not isinstance(trace.get("evidence_chain_summary"), dict):
            trace["evidence_chain_summary"] = _build_recall_evidence_chain_summary(trace)
        projection_paths = dict(trace.get("projection_paths") if isinstance(trace.get("projection_paths"), dict) else {})
        projection_paths["recall_trace"] = _projection_file_ref(path, exists_override=True)
        trace["projection_paths"] = projection_paths
        content = (
            "# Recall Trace\n\n"
            f"- user_id: {user_id}\n"
            f"- session_id: {session_id}\n"
            f"- strategy: {trace.get('recall_strategy')}\n"
            f"- route: {trace.get('recall_route')}\n"
            f"- quality: {trace.get('recall_quality')}\n"
            f"- used_fallback: {trace.get('used_fallback')}\n"
            f"- covered_topics: {trace.get('covered_topics', [])}\n"
            f"- query: {query}\n\n"
            f"{_build_recall_trace_human_diagnosis(trace)}"
            "## Recall Decision\n\n"
            f"```json\n{_trace_json_block(trace.get('decision_summary', {}))}\n```\n\n"
            "## Layer Policy\n\n"
            f"```json\n{_trace_json_block(trace.get('layer_policy_summary', {}))}\n```\n\n"
            "## Layer Injection Summary\n\n"
            f"```json\n{_trace_json_block(trace.get('layer_injection_summary', {}))}\n```\n\n"
            "## Memory Trim Policy\n\n"
            f"```json\n{_trace_json_block(trace.get('memory_trim_policy_summary', {}))}\n```\n\n"
            "## Scene Hint Bridge\n\n"
            f"```json\n{_trace_json_block(trace.get('scene_hint_bridge_summary', {}))}\n```\n\n"
            "## Context Budget\n\n"
            f"```json\n{_trace_json_block(trace.get('context_budget_summary', {}))}\n```\n\n"
            "## Selected High-Level Context\n\n"
            "### Persona\n\n"
            f"```text\n{selected_context.get('persona_context_text', '')}\n```\n\n"
            "### Scenarios\n\n"
            f"```text\n{selected_context.get('scenario_context_text', '')}\n```\n\n"
            "### Memories\n\n"
            f"```text\n{selected_context.get('memory_context_text', '')}\n```\n\n"
            "### Long Text Summaries\n\n"
            f"```text\n{selected_context.get('summary_context_text', '')}\n```\n\n"
            "### Raw Evidence Chunks\n\n"
            f"```text\n{selected_context.get('raw_chunk_context_text', '')}\n```\n\n"
            "### Task Context\n\n"
            f"```text\n{selected_context.get('task_context_text', '')}\n```\n\n"
            "## Selected SQL IDs\n\n"
            f"- selected_persona_ids: {trace.get('selected_persona_ids', [])}\n"
            f"- selected_scenario_ids: {trace.get('selected_scenario_ids', [])}\n"
            f"- selected_memory_ids: {trace.get('selected_memory_ids', [])}\n"
            f"- selected_summary_event_ids: {trace.get('selected_summary_event_ids', [])}\n"
            f"- selected_raw_event_ids: {trace.get('selected_raw_event_ids', [])}\n"
            f"- selected_attachment_ids: {trace.get('selected_attachment_ids', [])}\n\n"
            "## Drill-down Chain\n\n"
            f"```json\n{_trace_json_block(drilldown_map.get('chain', []))}\n```\n\n"
            "## Evidence Chain Summary\n\n"
            f"```json\n{_trace_json_block(trace.get('evidence_chain_summary', {}))}\n```\n\n"
            "## Drill-down Map\n\n"
            f"```json\n{_trace_json_block(drilldown_map)}\n```\n\n"
            "## White-box Projection Files\n\n"
            f"```json\n{_trace_json_block(projection_paths)}\n```\n\n"
            "## Vector Hits\n\n"
            f"```json\n{_trace_json_block(trace.get('vector_hits', []))}\n```\n\n"
            "## Keyword Hits\n\n"
            f"```json\n{_trace_json_block(trace.get('keyword_hits', []))}\n```\n\n"
            "## Fused Hits\n\n"
            f"```json\n{_trace_json_block(trace.get('fused_hits', []))}\n```\n\n"
            "## Fallback Hits\n\n"
            f"```json\n{_trace_json_block(trace.get('fallback_hits', []))}\n```\n\n"
            "## Dropped\n\n"
            f"- dropped_memory_ids: {trace.get('dropped_memory_ids', [])}\n"
            f"- dropped_summary_event_ids: {trace.get('dropped_summary_event_ids', [])}\n"
            f"- dropped_raw_chunk_keys: {trace.get('dropped_raw_chunk_keys', [])}\n\n"
            "### Drop Reasons\n\n"
            f"```json\n{_trace_json_block(trace.get('drop_reasons', {}))}\n```\n\n"
            "## Task Context Refs\n\n"
            f"```json\n{_trace_json_block(trace.get('selected_task_context_refs', []))}\n```\n\n"
            "## Final Model Input\n\n"
            f"```text\n{trace.get('model_input', '')}\n```\n"
        )
        path.write_text(content, encoding="utf-8")
        return str(path)
    except Exception:
        return None
