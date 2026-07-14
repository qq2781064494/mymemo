"""L3 Persona 层：从稳定 L2 场景提炼长期用户画像。

本文件负责：
- 优先读取 L2 scenarios 作为 persona 来源
- L2 不足时才临时回退到高价值 L1
- 调模型生成新的 persona 候选
- 做空结果、相似度、漂移和 review 检查
- 写入 persona 版本和 Markdown projection

不负责：
- L1 atom 提取
- L2 场景治理
- recall 注入裁剪
- demo 页面展示
"""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.integrations.llm import get_text_model_client
from app.integrations.llm import get_text_model_config
from app.integrations.llm_output import normalize_chat_completion
from app.memo.prompting import build_persona_refresh_messages
from app.memo.scenario import read_scene_workspace_snapshot
from app.memo.storage import deactivate_active_personas
from app.memo.storage import get_active_persona
from app.memo.storage import insert_persona
from app.memo.storage import list_memories_by_user
from app.memo.storage import list_scenarios_by_user
from app.memo.types import PersonaRefreshResult
from app.memo.vector_index import search_similar_documents


def _clean_persona_text(persona_content: str, scenarios: list, memories: list) -> str:
    """对 persona 做轻量后处理，减少与 scenario/L1 的原文重复。"""
    cleaned = persona_content.strip()
    for scenario in scenarios:
        if scenario.title and scenario.title in cleaned:
            # persona 应强调稳定画像，不应机械复述场景标题本身。
            cleaned = cleaned.replace(scenario.title, "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _split_persona_fragments(text: str) -> list[str]:
    """把 persona 拆成可读片段，用于解释本次画像具体改了什么。

    这里不追求复杂 NLP，只做轻量中文/列表文本切分：L3 漂移检测的目标是
    给 demo 和诊断包一个“人工可检查”的变更摘要，而不是替代真实回滚逻辑。
    """
    raw_parts = re.split(r"[\n。；;.!！?？]+", text.strip())
    fragments: list[str] = []
    seen: set[str] = set()
    for part in raw_parts:
        fragment = re.sub(r"^\s*[-*•\d.、）)]+\s*", "", part).strip()
        fragment = re.sub(r"\s+", " ", fragment)
        if len(fragment) < 4:
            continue
        normalized = fragment.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        fragments.append(fragment)
    return fragments


def _is_near_same_fragment(left: str, right: str, *, threshold: float = 0.82) -> bool:
    """判断两个 persona 片段是否可视为同一稳定信息。"""
    if left == right:
        return True
    if left in right or right in left:
        return True
    return SequenceMatcher(None, left, right).ratio() >= threshold


def _build_persona_fragment_diff(old_text: str, new_text: str, *, limit: int = 5) -> dict[str, Any]:
    """生成 L3 变更摘要：哪些片段新增、哪些片段消失、哪些保持稳定。"""
    old_fragments = _split_persona_fragments(old_text)
    new_fragments = _split_persona_fragments(new_text)

    stable: list[str] = []
    added: list[str] = []
    removed: list[str] = []

    for new_fragment in new_fragments:
        if any(_is_near_same_fragment(new_fragment, old_fragment) for old_fragment in old_fragments):
            stable.append(new_fragment)
        else:
            added.append(new_fragment)

    for old_fragment in old_fragments:
        if not any(_is_near_same_fragment(old_fragment, new_fragment) for new_fragment in new_fragments):
            removed.append(old_fragment)

    return {
        "old_fragment_count": len(old_fragments),
        "new_fragment_count": len(new_fragments),
        "stable_fragment_count": len(stable),
        "added_fragments": added[:limit],
        "removed_fragments": removed[:limit],
        "added_count": len(added),
        "removed_count": len(removed),
    }


def build_persona_drift_metrics(old_content: str | None, new_content: str) -> dict[str, Any]:
    """计算 persona 新旧版本的轻量漂移指标。

    Tencent 风格的 L3 画像应该“渐进稳定”，而不是每轮大幅改写。这里先用
    字符级相似度、长度变化和片段级增删做质量信号：它不替代人工判断，
    但能在 demo/诊断包里快速提示“这次 persona 是否漂移过大、改了哪里”。
    """
    old_text = (old_content or "").strip()
    new_text = new_content.strip()
    if not old_text:
        return {
            "has_previous_persona": False,
            "similarity": None,
            "length_delta": len(new_text),
            "length_delta_ratio": None,
            "drift_level": "initial",
            "needs_attention": False,
            "reason": "first_persona_version",
            "change_summary": "initial_persona_created",
            "fragment_diff": _build_persona_fragment_diff("", new_text),
        }

    similarity = SequenceMatcher(None, old_text, new_text).ratio()
    length_delta = len(new_text) - len(old_text)
    length_delta_ratio = abs(length_delta) / max(1, len(old_text))
    fragment_diff = _build_persona_fragment_diff(old_text, new_text)
    changed_fragment_count = fragment_diff["added_count"] + fragment_diff["removed_count"]
    base_fragment_count = max(1, fragment_diff["old_fragment_count"])
    changed_fragment_ratio = changed_fragment_count / base_fragment_count
    # 纯追加新稳定事实不应被当作高漂移；真正危险的是“旧画像大幅消失或整体重写”。
    has_removed_fragments = fragment_diff["removed_count"] > 0
    if similarity < 0.45 or (length_delta_ratio > 0.8 and has_removed_fragments) or changed_fragment_ratio > 1.2:
        drift_level = "high"
    elif similarity < 0.7 or length_delta_ratio > 0.35 or changed_fragment_ratio > 0.5:
        drift_level = "medium"
    else:
        drift_level = "low"
    if old_text == new_text:
        change_summary = "unchanged"
    elif drift_level == "high":
        change_summary = "large_rewrite"
    elif fragment_diff["added_count"] and fragment_diff["removed_count"]:
        change_summary = "mixed_update"
    elif fragment_diff["added_count"]:
        change_summary = "append_only_update"
    elif fragment_diff["removed_count"]:
        change_summary = "content_removed"
    else:
        change_summary = "minor_rephrase"
    return {
        "has_previous_persona": True,
        "similarity": round(similarity, 4),
        "length_delta": length_delta,
        "length_delta_ratio": round(length_delta_ratio, 4),
        "drift_level": drift_level,
        "needs_attention": drift_level == "high",
        "reason": "persona_changed" if old_text != new_text else "unchanged",
        "change_summary": change_summary,
        "changed_fragment_ratio": round(changed_fragment_ratio, 4),
        "fragment_diff": fragment_diff,
    }


def _persona_markdown_path(user_id: str) -> Path:
    """返回当前用户 persona.md 的可读投影路径。"""
    root = Path(get_settings().TARGET_FILE_SANDBOX) / "persona" / user_id
    root.mkdir(parents=True, exist_ok=True)
    return root / "persona.md"


def _safe_filename(value: str) -> str:
    """把场景标题转换成和 scenario_blocks 一致的安全文件名。"""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff.-]+", "-", value.strip())
    return cleaned.strip("-")[:80] or "scenario"


def _scenario_markdown_relpath(scenario) -> str:
    """返回 persona.md 里可点击/可读的 L2 场景块相对路径。"""
    return f"scenario_blocks/{scenario.user_id}/{scenario.id}-{_safe_filename(scenario.title)}.md"


def _select_persona_source_scenarios(scenarios: list) -> list:
    """选择适合刷新 persona 的稳定 L2 场景。

    Tencent 的 L3 更像从稳定 scene_blocks 归纳画像，而不是直接拼大量 L1。
    这里优先选择 active、证据量更高、热度更高的场景；如果暂时没有
    evidence_count>=2 的场景，则退回 active 场景，避免早期 demo 没有画像。
    """
    active_scenarios = [scenario for scenario in scenarios if getattr(scenario, "status", "active") == "active"]
    evidence_scenarios = [scenario for scenario in active_scenarios if (getattr(scenario, "evidence_count", 0) or 0) >= 2]
    selected = evidence_scenarios or active_scenarios
    return sorted(
        selected,
        key=lambda scenario: (
            getattr(scenario, "evidence_count", 0) or 0,
            getattr(scenario, "heat", 0) or 0,
            getattr(scenario, "id", 0) or 0,
        ),
        reverse=True,
    )[:10]


def _build_persona_source_metrics(*, raw_scenarios: list, selected_scenarios: list, memories: list) -> dict[str, Any]:
    """汇总 L3 本次刷新到底用了哪一层来源。

    TencentDB-Agent-Memory 的核心思路是 L3 从 L2 场景提炼，而不是直接堆 L1。
    这里把来源模式显式写进质量指标，方便 demo、worker 和测试发现“退回 L1 拼接”的风险。
    """
    active_scenario_count = len(
        [scenario for scenario in raw_scenarios if getattr(scenario, "status", "active") == "active"]
    )
    high_evidence_scenario_count = len(
        [
            scenario
            for scenario in raw_scenarios
            if getattr(scenario, "status", "active") == "active" and (getattr(scenario, "evidence_count", 0) or 0) >= 2
        ]
    )
    if selected_scenarios:
        source_mode = "scenario_primary"
        source_decision = "selected_active_l2_scenarios"
    elif memories:
        source_mode = "memory_fallback"
        source_decision = "no_l2_scenario_use_l1_fallback"
    else:
        source_mode = "no_source"
        source_decision = "no_l2_or_l1_source"

    selected_scenario_summaries = [
        {
            "id": getattr(scenario, "id", None),
            "title": getattr(scenario, "title", None),
            "scenario_type": getattr(scenario, "scenario_type", None),
            "evidence_count": getattr(scenario, "evidence_count", None),
            "heat": getattr(scenario, "heat", None),
            "source_memory_ids": getattr(scenario, "source_memory_ids", None) or [],
        }
        for scenario in selected_scenarios[:10]
    ]

    return {
        "source_mode": source_mode,
        "l3_uses_l2_primary": bool(selected_scenarios),
        "l1_fallback_allowed": not selected_scenarios,
        "source_decision": source_decision,
        "raw_scenario_count": len(raw_scenarios),
        "selected_scenario_count": len(selected_scenarios),
        "selected_scenario_ids": [item["id"] for item in selected_scenario_summaries if item["id"] is not None],
        "selected_scenario_titles": [str(item["title"]) for item in selected_scenario_summaries if item["title"]],
        # 这里保留 L2 -> L1 的证据摘要，让 Demo 不用再回查整张 scenarios 表，
        # 就能说明 persona 到底由哪些 scene block 提炼而来。
        "selected_scenario_summaries": selected_scenario_summaries,
        # Demo 和 worker 摘要会把 selected_* 展示成“本次真实参与 L3 的来源”。
        # memories 只在没有 L2 场景时才会被选中，因此这里和 source_memory_count 保持一致。
        "selected_memory_count": len(memories),
        "source_memory_count": len(memories),
        "memory_fallback_used": not selected_scenarios and bool(memories),
        "active_scenario_count": active_scenario_count,
        "high_evidence_scenario_count": high_evidence_scenario_count,
    }


def _build_persona_scene_workspace_metrics(scene_workspace: dict[str, Any]) -> dict[str, Any]:
    """汇总 L3 刷新时看到的 L2 scene_blocks 工作区状态。

    L3 应从稳定 L2 场景块提炼。这个指标不改变业务结果，只让 demo/worker
    能看清楚：本次 persona 是否真的看到了 scene_index 和 Markdown 场景块。
    """
    blocks = scene_workspace.get("scenario_blocks") or []
    scene_index = scene_workspace.get("scene_index") if isinstance(scene_workspace, dict) else None
    # 这里的指标只回答“L3 刷新时看到了什么工作区投影”，不参与真正的 persona 生成决策。
    return {
        "scene_index_exists": bool(scene_workspace.get("scene_index_exists") or scene_index),
        "scene_block_count": len(blocks) if isinstance(blocks, list) else 0,
        "scene_block_ids": [
            item.get("scenario_id")
            for item in blocks[:10]
            if isinstance(item, dict) and item.get("scenario_id") is not None
        ],
        "scene_workspace_error_count": len(scene_workspace.get("errors") or []),
        "scene_workspace_errors": scene_workspace.get("errors") or [],
    }


def build_persona_source_policy_summary(
    source_metrics: dict[str, Any],
    scene_workspace_metrics: dict[str, Any],
    *,
    result_status: str | None = None,
    persona_drift: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把 L3 来源策略压成一个可直接展示的结论。

    Tencent 主干里，L3 Persona 应主要从 L2 场景块提炼；L1 只能作为早期兜底。
    原始 metrics 字段比较细，这里生成一个更像“质检结论”的摘要，供
    worker、Streamlit、persona.md 共同回答：这次 L3 是否真的走了 L2-primary。
    """

    source_mode = str(source_metrics.get("source_mode") or "unknown")
    selected_scenario_ids = list(source_metrics.get("selected_scenario_ids") or [])
    selected_scenario_titles = list(source_metrics.get("selected_scenario_titles") or [])
    uses_l2_primary = bool(source_metrics.get("l3_uses_l2_primary"))
    memory_fallback_used = bool(source_metrics.get("memory_fallback_used"))
    scene_workspace_ready = bool(
        scene_workspace_metrics.get("scene_index_exists")
        and (scene_workspace_metrics.get("scene_block_count") or 0) > 0
        and not scene_workspace_metrics.get("scene_workspace_error_count")
    )
    drift_needs_review = bool((persona_drift or {}).get("needs_attention"))

    if drift_needs_review or result_status == "needs_review":
        status = "needs_review"
        next_action = "L3 候选画像漂移较大；先检查 snapshot、来源 L2 和 fragment_diff，再人工接受或拒绝。"
    elif uses_l2_primary:
        status = "l2_primary"
        next_action = "L3 已以 L2 场景为主来源；继续观察 persona 是否复述 scenario，必要时收紧 prompt。"
    elif memory_fallback_used:
        status = "l1_fallback"
        next_action = "当前缺少可用 L2 场景，L3 临时从 L1 兜底；应优先运行 build_l2 并减少直接依赖 L1。"
    elif source_mode == "no_source" or result_status == "no_source_data":
        status = "no_source"
        next_action = "没有可用于 L3 的 L2/L1 来源；先沉淀 L1，再构建 L2 场景。"
    else:
        status = "unknown"
        next_action = "L3 来源状态不明确；检查 quality_metrics.source_mode 和 scene_workspace。"

    return {
        "status": status,
        "result_status": result_status,
        "source_mode": source_mode,
        "l3_source_contract": "persona_should_derive_from_l2_scenarios; l1_is_temporary_fallback_only",
        "uses_l2_primary": uses_l2_primary,
        "l1_fallback_is_temporary": memory_fallback_used or status in {"l1_fallback", "no_source"},
        "selected_scenario_ids": selected_scenario_ids,
        "selected_scenario_titles": selected_scenario_titles,
        "selected_scenario_count": source_metrics.get("selected_scenario_count", 0),
        "selected_memory_count": source_metrics.get("selected_memory_count", 0),
        "scene_workspace_ready": scene_workspace_ready,
        "scene_index_exists": bool(scene_workspace_metrics.get("scene_index_exists")),
        "scene_block_count": scene_workspace_metrics.get("scene_block_count", 0),
        "scene_workspace_error_count": scene_workspace_metrics.get("scene_workspace_error_count", 0),
        "drift_needs_review": drift_needs_review,
        "next_action": next_action,
    }


def _persona_quality_metrics_with_policy(
    quality_metrics: dict[str, Any],
    *,
    result_status: str | None = None,
    persona_drift: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """给 L3 质量指标补上稳定来源策略摘要，避免各调用点重复拼字段。"""

    merged = {**quality_metrics, **(extra or {})}
    scene_workspace_metrics = merged.get("scene_workspace")
    if not isinstance(scene_workspace_metrics, dict):
        scene_workspace_metrics = {}
    # source_policy_summary 是给 worker/demo/诊断包直接展示的高层结论，
    # 避免每个调用点都重新解释 source_mode、workspace、drift 三组细字段。
    merged["source_policy_summary"] = build_persona_source_policy_summary(
        merged,
        scene_workspace_metrics,
        result_status=result_status,
        persona_drift=persona_drift,
    )
    return merged


def write_persona_markdown_projection(
    persona,
    scenarios: list,
    *,
    source_policy_summary: dict[str, Any] | None = None,
) -> Path:
    """把 L3 persona 写成 Markdown 镜像，方便沿 Persona -> Scenario -> Memory 下钻检查。"""
    scenario_lines = [
        "- [{id}] {title} ({type}, heat={heat}, evidence={evidence}) -> `{path}`".format(
            id=scenario.id,
            title=scenario.title,
            type=getattr(scenario, "scenario_type", "general") or "general",
            heat=getattr(scenario, "heat", 1) or 1,
            evidence=getattr(scenario, "evidence_count", 0) or 0,
            path=_scenario_markdown_relpath(scenario),
        )
        for scenario in scenarios
    ]
    policy = source_policy_summary or {
        "status": "l2_primary" if scenarios else "unknown",
        "uses_l2_primary": bool(scenarios),
        "l1_fallback_is_temporary": not bool(scenarios),
        "selected_scenario_ids": [getattr(scenario, "id", None) for scenario in scenarios],
        "next_action": "该投影未携带本次刷新 quality_metrics；请查看 worker payload 获取完整来源策略。",
    }
    policy_lines = [
        f"- status: {policy.get('status')}",
        f"- uses_l2_primary: {policy.get('uses_l2_primary')}",
        f"- l1_fallback_is_temporary: {policy.get('l1_fallback_is_temporary')}",
        f"- selected_scenario_ids: {policy.get('selected_scenario_ids') or []}",
        f"- scene_workspace_ready: {policy.get('scene_workspace_ready')}",
        f"- next_action: {policy.get('next_action')}",
    ]
    path = _persona_markdown_path(persona.user_id)
    content = (
        "# Persona\n\n"
        f"- user_id: {persona.user_id}\n"
        f"- persona_id: {persona.id}\n"
        f"- version: {persona.version}\n"
        f"- status: {persona.status}\n"
        f"- source_scenario_ids: {persona.source_scenario_ids or []}\n\n"
        "## Stable Profile\n\n"
        f"{persona.content.strip()}\n\n"
        "## Source Policy\n\n"
        f"{chr(10).join(policy_lines)}\n\n"
        "## Scene Navigation\n\n"
        f"{chr(10).join(scenario_lines) if scenario_lines else '(无)'}\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


def _persona_snapshot_root(user_id: str) -> Path:
    """返回 persona 快照目录。"""
    root = Path(get_settings().TARGET_FILE_SANDBOX) / "snapshots" / "personas" / user_id
    root.mkdir(parents=True, exist_ok=True)
    return root


def _serialize_persona_for_snapshot(persona) -> dict[str, Any]:
    """把旧 persona 转成 JSON 快照。"""
    return {
        "id": persona.id,
        "user_id": persona.user_id,
        "version": persona.version,
        "content": persona.content,
        "source_scenario_ids": persona.source_scenario_ids or [],
        "status": persona.status,
        "embedding_status": persona.embedding_status,
        "created_at": persona.created_at.isoformat() if getattr(persona, "created_at", None) else None,
        "updated_at": persona.updated_at.isoformat() if getattr(persona, "updated_at", None) else None,
    }


def write_persona_snapshot(persona, *, reason: str, payload: dict[str, Any] | None = None) -> Path:
    """写入 persona 覆盖前快照，避免新版本异常时无法回看旧画像。"""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = _persona_snapshot_root(persona.user_id) / f"{stamp}-persona-{persona.id}-{reason}.json"
    # snapshot 只记录“旧版本 + 触发原因 + 本次上下文”，真正的 accept/reject/rollback 由 ops 层决定。
    snapshot = {
        "reason": reason,
        "created_at": datetime.now().isoformat(),
        "before": _serialize_persona_for_snapshot(persona),
        "payload": payload or {},
    }
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


async def _load_persona_refresh_sources(session: AsyncSession, *, user_id: str) -> SimpleNamespace:
    """读取 L3 刷新所需来源，并固定“L2 优先、L1 兜底”的策略。

    执行步骤：
    1. 读取用户已有 active scenarios。
    2. 从 L2 中挑选足够稳定、可作为 persona 来源的场景。
    3. 读取 scene workspace 投影，帮助模型理解 L2 工作区状态。
    4. 只有 L2 不足时才回退到高价值 L1，避免 persona 直接复述零散 memory。
    5. 生成来源质量指标，供后续 done/skipped/review 结果复用。
    """
    raw_scenarios = await list_scenarios_by_user(session, user_id=user_id, limit=20)
    scenarios = _select_persona_source_scenarios(raw_scenarios)
    scene_workspace = read_scene_workspace_snapshot(user_id)
    source_scenario_ids = [scenario.id for scenario in scenarios if getattr(scenario, "id", None) is not None]
    memories = [] if scenarios else await list_memories_by_user(session, user_id=user_id, limit=10)
    quality_metrics = _build_persona_source_metrics(
        raw_scenarios=raw_scenarios,
        selected_scenarios=scenarios,
        memories=memories,
    )
    quality_metrics["scene_workspace"] = _build_persona_scene_workspace_metrics(scene_workspace)
    return SimpleNamespace(
        raw_scenarios=raw_scenarios,
        scenarios=scenarios,
        scene_workspace=scene_workspace,
        source_scenario_ids=source_scenario_ids,
        memories=memories,
        quality_metrics=quality_metrics,
    )


async def _generate_persona_candidate(
    *,
    user_id: str,
    scenarios: list,
    memories: list,
    scene_workspace: dict[str, Any],
) -> str:
    """调用 L3 persona 模型，生成候选画像文本。

    模型只负责提出候选内容；是否跳过相似版本、是否进入 review、是否写入
    active persona，仍由 `refresh_persona_for_user()` 后续规则决定。
    """
    client = get_text_model_client("persona")
    model_config = get_text_model_config("persona")
    response = await client.chat.completions.create(
        model=model_config.model,
        temperature=0,
        messages=build_persona_refresh_messages(
            user_id=user_id,
            scenarios=scenarios,
            memories=memories,
            scene_workspace=scene_workspace,
        ),
    )
    # persona 只使用归一化后的可见正文；reasoning_content 不会进入用户画像。
    return _clean_persona_text(normalize_chat_completion(response).content.strip(), scenarios, memories)


async def _maybe_skip_similar_persona(
    *,
    user_id: str,
    current: Any | None,
    persona_content: str,
    scenarios: list,
    memories: list,
    source_scenario_ids: list[int],
    quality_metrics: dict[str, Any],
    drift_metrics: dict[str, Any],
) -> PersonaRefreshResult | None:
    """如果候选画像与当前 active persona 过于相似，则跳过新版本写入。

    L3 persona 应该稳定演进，不应该每次后台任务都生成一个几乎一样的新版本。
    这里用 persona 向量相似度作为版本去重信号：命中阈值时，只刷新 projection
    解释来源策略，不写新 persona 行。
    """
    if current is None:
        return None
    try:
        hits = await search_similar_documents(
            persona_content,
            doc_type="persona",
            user_id=user_id,
            top_k=1,
        )
    except Exception:
        return None
    if not hits or hits[0].score < get_settings().VECTOR_DEDUPE_PERSONA_THRESHOLD:
        return None

    # 高相似命中说明这次候选对长期画像没有实质增量，直接保留现有 active 版本即可。
    skipped_quality_metrics = _persona_quality_metrics_with_policy(
        quality_metrics,
        result_status="skipped_similar",
        persona_drift=drift_metrics,
        extra={
            "persona_drift": drift_metrics,
            "skipped_reason": "vector_similar_to_active_persona",
        },
    )
    write_persona_markdown_projection(
        current,
        scenarios,
        source_policy_summary=skipped_quality_metrics.get("source_policy_summary"),
    )
    return PersonaRefreshResult(
        user_id=user_id,
        source_scenario_count=len(scenarios),
        source_memory_count=len(memories),
        version=current.version,
        status="skipped_similar",
        persona_id=current.id,
        source_scenario_ids=source_scenario_ids,
        quality_metrics=skipped_quality_metrics,
    )


def _maybe_require_persona_review(
    *,
    current: Any | None,
    next_version: int,
    persona_content: str,
    scenarios: list,
    memories: list,
    source_scenario_ids: list[int],
    quality_metrics: dict[str, Any],
    drift_metrics: dict[str, Any],
    user_id: str,
) -> PersonaRefreshResult | None:
    """当候选 persona 漂移过大时，写 review 快照并拒绝自动覆盖。

    L3 是稳定画像层，不能因为一次模型输出就大幅重写用户长期画像。
    如果 drift 指标要求关注，本函数只保存候选内容到 snapshot，返回
    `needs_review`，让后续人工或运维入口决定是否接受。
    """
    if current is None or not drift_metrics.get("needs_attention"):
        return None

    # 风险高时只写 review snapshot，不自动改 active persona，给人工留决策空间。
    review_snapshot_path = write_persona_snapshot(
        current,
        reason="needs_review",
        payload={
            "proposed_version": next_version,
            "proposed_content": persona_content,
            "source_scenario_ids": source_scenario_ids,
            "source_memory_count": len(memories),
            "persona_drift": drift_metrics,
            "review_required": True,
        },
    )
    review_quality_metrics = _persona_quality_metrics_with_policy(
        quality_metrics,
        result_status="needs_review",
        persona_drift=drift_metrics,
        extra={
            "persona_drift": drift_metrics,
            "review_snapshot_path": str(review_snapshot_path),
            "skipped_reason": "persona_drift_needs_review",
        },
    )
    write_persona_markdown_projection(
        current,
        scenarios,
        source_policy_summary=review_quality_metrics.get("source_policy_summary"),
    )
    return PersonaRefreshResult(
        user_id=user_id,
        source_scenario_count=len(scenarios),
        source_memory_count=len(memories),
        version=current.version,
        status="needs_review",
        persona_id=current.id,
        source_scenario_ids=source_scenario_ids,
        quality_metrics=review_quality_metrics,
    )


async def _write_new_active_persona_version(
    session: AsyncSession,
    *,
    user_id: str,
    current: Any | None,
    next_version: int,
    persona_content: str,
    scenarios: list,
    memories: list,
    source_scenario_ids: list[int],
    quality_metrics: dict[str, Any],
    drift_metrics: dict[str, Any],
) -> PersonaRefreshResult:
    """写入新的 active persona 版本，并保留旧版本快照。

    执行步骤：
    1. 如果已有 active persona，先写 before_new_version snapshot。
    2. 将旧 active persona 置为 inactive。
    3. 插入新版本 persona。
    4. commit 后写 Markdown projection。
    5. 返回 done 结果和质量指标。
    """
    if current is not None:
        # 正式覆盖前先留 before_new_version 快照，便于后续 diff、review 和 rollback。
        write_persona_snapshot(
            current,
            reason="before_new_version",
            payload={
                "next_version": next_version,
                "source_scenario_ids": source_scenario_ids,
                "source_memory_count": len(memories),
                "persona_drift": drift_metrics,
            },
        )
    await deactivate_active_personas(session, user_id=user_id)
    # persona 采用“旧版本失活 + 新版本插入”的方式，而不是原地 update，方便审计历史。
    persona = await insert_persona(
        session,
        user_id=user_id,
        version=next_version,
        content=persona_content,
        source_scenario_ids=source_scenario_ids,
    )
    await session.commit()
    done_quality_metrics = _persona_quality_metrics_with_policy(
        quality_metrics,
        result_status="done",
        persona_drift=drift_metrics,
        extra={
            "created_version": next_version,
            "source_scenario_ids": source_scenario_ids,
            "persona_drift": drift_metrics,
        },
    )
    write_persona_markdown_projection(
        persona,
        scenarios,
        source_policy_summary=done_quality_metrics.get("source_policy_summary"),
    )
    return PersonaRefreshResult(
        user_id=user_id,
        source_scenario_count=len(scenarios),
        source_memory_count=len(memories),
        version=next_version,
        status="done",
        persona_id=persona.id,
        source_scenario_ids=source_scenario_ids,
        quality_metrics=done_quality_metrics,
    )


def _no_persona_source_result(*, user_id: str, source_scenario_ids: list[int], quality_metrics: dict[str, Any]) -> PersonaRefreshResult:
    """没有 L2/L1 来源时返回 no_source_data，避免主流程被结果字段冲散。"""
    return PersonaRefreshResult(
        user_id=user_id,
        source_scenario_count=0,
        source_memory_count=0,
        version=0,
        status="no_source_data",
        source_scenario_ids=source_scenario_ids,
        quality_metrics=_persona_quality_metrics_with_policy(
            quality_metrics,
            result_status="no_source_data",
        ),
    )


def _empty_persona_result(
    *,
    user_id: str,
    scenarios: list,
    memories: list,
    source_scenario_ids: list[int],
    quality_metrics: dict[str, Any],
) -> PersonaRefreshResult:
    """模型没有产出有效 persona 时返回 empty_persona，不写入任何 L3 版本。"""
    return PersonaRefreshResult(
        user_id=user_id,
        source_scenario_count=len(scenarios),
        source_memory_count=len(memories),
        version=0,
        status="empty_persona",
        persona_id=None,
        source_scenario_ids=source_scenario_ids,
        quality_metrics=_persona_quality_metrics_with_policy(
            quality_metrics,
            result_status="empty_persona",
        ),
    )


async def _accept_or_defer_persona_candidate(
    session: AsyncSession,
    *,
    user_id: str,
    persona_content: str,
    scenarios: list,
    memories: list,
    source_scenario_ids: list[int],
    quality_metrics: dict[str, Any],
) -> PersonaRefreshResult:
    """对 persona 候选做相似度和漂移治理，合格后才写 active 版本。

    这里固定 L3 的质量门：
    1. 与当前 active persona 高相似时跳过新版本。
    2. 漂移过高时进入 review，不直接覆盖 active persona。
    3. 通过治理后才写入新 active 版本和 projection。
    """
    current = await get_active_persona(session, user_id=user_id)
    drift_metrics = build_persona_drift_metrics(current.content if current is not None else None, persona_content)
    # 第一关先做“相似跳过”：如果和当前画像几乎一样，就不要制造一个新版本噪音。
    skipped_result = await _maybe_skip_similar_persona(
        user_id=user_id,
        current=current,
        persona_content=persona_content,
        scenarios=scenarios,
        memories=memories,
        source_scenario_ids=source_scenario_ids,
        quality_metrics=quality_metrics,
        drift_metrics=drift_metrics,
    )
    if skipped_result is not None:
        return skipped_result

    next_version = 1 if current is None else current.version + 1
    # 第二关检查是否漂移过大；L3 是长期稳定层，风险高时宁可进入 review，
    # 也不要让一次模型输出直接覆盖 active persona。
    review_result = _maybe_require_persona_review(
        current=current,
        next_version=next_version,
        persona_content=persona_content,
        scenarios=scenarios,
        memories=memories,
        source_scenario_ids=source_scenario_ids,
        quality_metrics=quality_metrics,
        drift_metrics=drift_metrics,
        user_id=user_id,
    )
    if review_result is not None:
        return review_result

    # 只有通过相似度和漂移两道治理后，才真正写入新的 active persona 版本。
    return await _write_new_active_persona_version(
        session,
        user_id=user_id,
        current=current,
        next_version=next_version,
        persona_content=persona_content,
        scenarios=scenarios,
        memories=memories,
        source_scenario_ids=source_scenario_ids,
        quality_metrics=quality_metrics,
        drift_metrics=drift_metrics,
    )


async def refresh_persona_for_user(
    session: AsyncSession,
    *,
    user_id: str,
) -> PersonaRefreshResult:
    """为某个 user 刷新 L3 persona。

    执行步骤：
    1. 优先选择稳定 L2 场景作为画像来源。
    2. 没有 L2 时，才回退到高价值 L1。
    3. 调 persona 模型生成候选画像。
    4. 清理与 L1/L2 原文高度重复的表达。
    5. 做空结果、相似度和漂移检查。
    6. 只有质量合格时才写入 active persona。
    """
    sources = await _load_persona_refresh_sources(session, user_id=user_id)
    scenarios = sources.scenarios
    memories = sources.memories
    scene_workspace = sources.scene_workspace
    source_scenario_ids = sources.source_scenario_ids
    quality_metrics = sources.quality_metrics
    if not scenarios and not memories:
        # 没有任何 L2/L1 来源时，不把这次视为错误，而是显式返回 no_source_data，
        # 让上层知道 persona 这次只是“暂时无材料可提炼”。
        return _no_persona_source_result(
            user_id=user_id,
            source_scenario_ids=source_scenario_ids,
            quality_metrics=quality_metrics,
        )

    # 先让模型生成候选画像，真正能不能写入还要过后面的治理关口。
    persona_content = await _generate_persona_candidate(
        user_id=user_id,
        scenarios=scenarios,
        memories=memories,
        scene_workspace=scene_workspace,
    )
    if not persona_content:
        # 模型没有产出有效内容时，不写空 persona，也不覆盖旧版本。
        return _empty_persona_result(
            user_id=user_id,
            scenarios=scenarios,
            memories=memories,
            source_scenario_ids=source_scenario_ids,
            quality_metrics=quality_metrics,
        )

    # 质量治理统一收口在这里，避免“主流程到处散落相似度/漂移/写版本”的判断。
    return await _accept_or_defer_persona_candidate(
        session,
        user_id=user_id,
        persona_content=persona_content,
        scenarios=scenarios,
        memories=memories,
        source_scenario_ids=source_scenario_ids,
        quality_metrics=quality_metrics,
    )
