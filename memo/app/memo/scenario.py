"""L2 场景层：把 L1 原子记忆归并成可演化的长期主题块。

本文件负责：
- 读取 L1 memories 和已有 scenarios
- 判断本次应该 create / update / merge
- 用 scene_hint、标题归一化、source overlap、向量相似度减少重复场景
- 记录 scenario_operations，保留演化历史和 rollback 证据
- 写出 scenario projection，方便白盒检查

不负责：
- L0 capture
- L1 提取
- L3 persona 画像
- demo 展示逻辑
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.integrations.llm import get_text_model_client
from app.integrations.llm import get_text_model_config
from app.integrations.llm_output import normalize_chat_completion
from app.memo.dedupe import extract_memory_topics
from app.memo.prompting import build_l2_scenario_messages
from app.memo.storage import find_duplicate_scenario
from app.memo.storage import get_scenario_by_id
from app.memo.storage import insert_scenario
from app.memo.storage import insert_scenario_operations
from app.memo.storage import list_memories
from app.memo.storage import list_memories_by_user
from app.memo.storage import list_scenario_operations
from app.memo.storage import list_scenarios_by_user
from app.memo.storage import mark_scenarios_merged
from app.memo.storage import update_scenario
from app.memo.types import ScenarioBuildResult
from app.memo.types import ScenarioPayload
from app.memo.vector_index import search_similar_documents

MAX_ACTIVE_SCENARIOS = 15
VALID_SCENARIO_ACTIONS = {"create", "update", "merge"}


# ---------------------------------------------------------------------------
# L2 模型输出解析：把 create/update/merge JSON 归一成 ScenarioPayload
# ---------------------------------------------------------------------------


def _strip_json_fence(raw_text: str) -> str:
    """剥掉模型偶发返回的 fenced markdown 包装。"""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _parse_scenarios(raw_text: str) -> list[ScenarioPayload]:
    """把模型输出解析成结构化场景对象列表。"""
    payload = json.loads(_strip_json_fence(raw_text))
    if not isinstance(payload, list):
        raise ValueError("场景聚合结果必须是 JSON 数组。")

    scenarios: list[ScenarioPayload] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        title = item.get("title")
        summary = item.get("summary")
        action = item.get("action") or "create"
        scenario_type = item.get("scenario_type") or "general"
        scenario_id = item.get("scenario_id")
        merge_scenario_ids = item.get("merge_scenario_ids") or []
        primary_scenario_id = item.get("primary_scenario_id")
        absorb_scenario_ids = item.get("absorb_scenario_ids") or []
        source_memory_ids = item.get("source_memory_ids") or []
        if action not in VALID_SCENARIO_ACTIONS:
            action = "create"
        if not isinstance(title, str) or not title.strip():
            continue
        if not isinstance(summary, str) or not summary.strip():
            continue
        if not isinstance(source_memory_ids, list):
            continue
        normalized_memory_ids = [memory_id for memory_id in source_memory_ids if isinstance(memory_id, int)]
        if len(normalized_memory_ids) < 2:
            continue
        # scene_index.governance 会给出 recommended_merge_groups：
        # {primary_scenario_id, absorb_scenario_ids}。LLM 可能直接照这个结构输出，
        # 也可能按旧协议输出 merge_scenario_ids。这里统一归一成
        # merge_scenario_ids=[primary, ...absorbed]，保证 L2 合并建议不会在 parser
        # 这一层被丢掉。
        if not isinstance(merge_scenario_ids, list):
            merge_scenario_ids = []
        if not merge_scenario_ids and (
            isinstance(primary_scenario_id, int) or isinstance(absorb_scenario_ids, list)
        ):
            merge_scenario_ids = []
            if isinstance(primary_scenario_id, int):
                merge_scenario_ids.append(primary_scenario_id)
            if isinstance(absorb_scenario_ids, list):
                merge_scenario_ids.extend(item for item in absorb_scenario_ids if isinstance(item, int))
        normalized_merge_ids = [scenario_id for scenario_id in merge_scenario_ids if isinstance(scenario_id, int)]
        if scenario_id is None and action == "merge" and isinstance(primary_scenario_id, int):
            scenario_id = primary_scenario_id
        scenarios.append(
            ScenarioPayload(
                action=action,  # type: ignore[arg-type]
                title=title.strip(),
                summary=summary.strip(),
                source_memory_ids=normalized_memory_ids,
                scenario_type=scenario_type.strip() if isinstance(scenario_type, str) and scenario_type.strip() else "general",
                scenario_id=scenario_id if isinstance(scenario_id, int) else None,
                merge_scenario_ids=normalized_merge_ids or None,
            )
        )
    return scenarios


async def _generate_l2_scenario_candidates(
    *,
    user_id: str,
    session_id: str | None,
    memories: list[Any],
    existing_scenarios: list[Any],
    scene_workspace: dict[str, Any],
) -> list[ScenarioPayload]:
    """调用 L2 场景模型，生成 create/update/merge 候选。

    执行步骤：
    1. 选择 scenario 任务对应的文本模型。
    2. 拼装 L2 prompt，让模型给出场景演化建议。
    3. 解析成 `ScenarioPayload`，后续治理仍由系统规则决定是否采纳。

    这里明确区分“模型建议”和“系统最终决策”：模型只提建议，
    去重、合并、限额、证据检查仍然由本文件的规则层处理。
    """
    client = get_text_model_client("scenario")
    model_config = get_text_model_config("scenario")
    response = await client.chat.completions.create(
        model=model_config.model,
        temperature=0,
        messages=build_l2_scenario_messages(
            user_id=user_id,
            session_id=session_id,
            memories=memories,
            existing_scenarios=existing_scenarios,
            max_scene_blocks=MAX_ACTIVE_SCENARIOS,
            scene_workspace=scene_workspace,
        ),
    )
    # L2 只信任 normalizer 解析出的可见正文；空输出按空列表处理，不写脏 scenario。
    content = normalize_chat_completion(response).content or "[]"
    return _parse_scenarios(content)


# ---------------------------------------------------------------------------
# L2 Projection 工作区：scene_blocks / scene_index / snapshot 只做可读镜像
# ---------------------------------------------------------------------------


def _safe_filename(value: str) -> str:
    """把场景标题变成可安全落盘的文件名。"""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff.-]+", "-", value.strip())
    return cleaned.strip("-")[:80] or "scenario"


def _scenario_markdown_path(user_id: str, scenario_id: int, title: str) -> Path:
    """返回某个场景块的人眼可读 Markdown 投影路径。"""
    root = Path(get_settings().TARGET_FILE_SANDBOX) / "scenario_blocks" / user_id
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{scenario_id}-{_safe_filename(title)}.md"


def _scenario_index_path(user_id: str) -> Path:
    """返回 Tencent 风格场景索引文件路径。"""
    root = Path(get_settings().TARGET_FILE_SANDBOX) / "scenario_blocks" / user_id
    root.mkdir(parents=True, exist_ok=True)
    return root / "scene_index.json"


def read_scene_workspace_snapshot(user_id: str, *, limit: int = 8, preview_chars: int = 1600) -> dict[str, Any]:
    """读取 L2 Markdown 工作区快照，供下一次场景构建前参考。

    MySQL 仍然是真源，但 TencentDB-Agent-Memory 的 L2 强调 scene_blocks 是
    可检查、可演化的工作区。这里把 `scene_index.json` 和最近若干 Markdown
    投影读成轻量快照，作为 LLM 判断 update/merge/create 的额外上下文。
    读取失败时只返回错误说明，不阻断 L2 主链。
    """

    root = _scenario_index_path(user_id).parent
    index_path = root / "scene_index.json"
    snapshot: dict[str, Any] = {
        "root": str(root),
        "scene_index_path": str(index_path),
        "scene_index_exists": index_path.exists(),
        "scene_index": None,
        "scenario_blocks": [],
        "errors": [],
    }

    if index_path.exists():
        try:
            snapshot["scene_index"] = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover - 坏投影不应阻断 L2 构建
            snapshot["errors"].append(f"scene_index_read_failed: {type(exc).__name__}: {exc}")

    block_paths = sorted(
        (path for path in root.glob("*.md") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for path in block_paths[:limit]:
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as exc:  # pragma: no cover - 单个坏文件只记录错误
            snapshot["errors"].append(f"scene_block_read_failed:{path.name}: {type(exc).__name__}: {exc}")
            continue
        scenario_id: int | None = None
        match = re.match(r"(?P<id>\d+)-", path.name)
        if match:
            scenario_id = int(match.group("id"))
        snapshot["scenario_blocks"].append(
            {
                "name": path.name,
                "relative_path": str(path.relative_to(Path(get_settings().TARGET_FILE_SANDBOX))),
                "scenario_id": scenario_id,
                "preview": text[:preview_chars],
            }
        )
    return snapshot


def _summarize_scene_workspace_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    """把工作区快照压成质量指标，避免把完整 Markdown 塞进任务记录。"""

    blocks = snapshot.get("scenario_blocks") or []
    return {
        "scene_index_exists": bool(snapshot.get("scene_index_exists")),
        "scenario_block_count": len(blocks) if isinstance(blocks, list) else 0,
        "scenario_block_names": [str(item.get("name")) for item in blocks[:5] if isinstance(item, dict)],
        "error_count": len(snapshot.get("errors") or []),
        "errors": snapshot.get("errors") or [],
    }


def _format_scenario_evidence_lines(scenario, source_memories: list | None = None) -> list[str]:
    """把 L2 的来源 L1 整理成可读证据行。

    Tencent 的 scene_blocks 不只是一个摘要文件，还能让人顺着场景看到证据。
    这里不把 Markdown 当真源，只把 `source_memory_ids` 指向的 L1 内容写成镜像，
    方便排查“这个场景为什么会存在、是不是合并错了”。
    """
    if not source_memories:
        return []
    source_ids = set(scenario.source_memory_ids or [])
    evidence_lines: list[str] = []
    for memory in source_memories:
        if getattr(memory, "id", None) not in source_ids:
            continue
        scene_hint = getattr(memory, "scene_hint", None) or ""
        scene_part = f" scene_hint={scene_hint}" if scene_hint else ""
        evidence_lines.append(
            "- [memory_id={id}] [{memory_type}] priority={priority}{scene_part}: {content}".format(
                id=getattr(memory, "id", ""),
                memory_type=getattr(memory, "memory_type", "unknown"),
                priority=getattr(memory, "priority", ""),
                scene_part=scene_part,
                content=str(getattr(memory, "content", "")).strip(),
            )
        )
    return evidence_lines


def _format_scenario_operation_lines(operation_records: list[Any] | None = None) -> list[str]:
    """把 L2 操作记录整理成 Markdown 时间线。

    `scenario_operations` 是正式审计表；Markdown 只写一个人眼可读镜像。
    这里同时兼容本次 build 内存里的 dict 记录和数据库 ORM 记录，避免投影层
    反过来依赖数据库查询。
    """
    if not operation_records:
        return []

    lines: list[str] = []
    for record in operation_records:
        if isinstance(record, dict):
            payload = record
            model_action = record.get("model_action") or record.get("action")
            effective_action = record.get("effective_action")
            reason = record.get("reason")
            target_scenario_id = record.get("target_scenario_id")
            source_memory_ids = record.get("source_memory_ids") or []
            absorbed_scenario_ids = record.get("absorbed_scenario_ids") or []
            created_at = record.get("created_at")
        else:
            payload = getattr(record, "operation_payload", None) or {}
            model_action = getattr(record, "model_action", None)
            effective_action = getattr(record, "effective_action", None)
            reason = getattr(record, "reason", None)
            target_scenario_id = getattr(record, "target_scenario_id", None)
            source_memory_ids = getattr(record, "source_memory_ids", None) or []
            absorbed_scenario_ids = getattr(record, "absorbed_scenario_ids", None) or []
            created_at_value = getattr(record, "created_at", None)
            created_at = created_at_value.isoformat() if created_at_value else None
        parts = [
            f"model={model_action or 'unknown'}",
            f"effective={effective_action or 'unknown'}",
            f"reason={reason or 'unknown'}",
        ]
        if target_scenario_id is not None:
            parts.append(f"target_scenario_id={target_scenario_id}")
        if source_memory_ids:
            parts.append(f"source_memory_ids={source_memory_ids}")
        if absorbed_scenario_ids:
            parts.append(f"absorbed_scenario_ids={absorbed_scenario_ids}")
        if created_at:
            parts.append(f"created_at={created_at}")
        snapshot_path = payload.get("snapshot_path") if isinstance(payload, dict) else None
        if snapshot_path:
            # snapshot_path 是 L2 可回滚链路的关键线索：场景当前状态在 MySQL，
            # snapshot 只保存“这次写入前的旧状态”，方便人工检查和回滚。
            parts.append(f"snapshot_path={snapshot_path}")
        absorbed_snapshot_paths = payload.get("absorbed_snapshot_paths") if isinstance(payload, dict) else None
        if absorbed_snapshot_paths:
            parts.append(f"absorbed_snapshot_paths={absorbed_snapshot_paths}")
        lines.append("- " + " | ".join(parts))

        # merge/update 的关键不是只有动作名，而是能看到旧场景如何演化成新场景。
        # 这些字段只作为 Markdown 投影展示，MySQL 里的 operation_payload 才是正式审计真源。
        target_before = payload.get("target_before") if isinstance(payload, dict) else None
        target_after = payload.get("target_after") if isinstance(payload, dict) else None
        absorbed_scenarios = payload.get("absorbed_scenarios") if isinstance(payload, dict) else None
        target_source_ids_before = payload.get("target_source_memory_ids_before") if isinstance(payload, dict) else None
        absorbed_source_ids = payload.get("absorbed_source_memory_ids") if isinstance(payload, dict) else None
        combined_source_ids = payload.get("combined_source_memory_ids_after_merge") if isinstance(payload, dict) else None
        if target_source_ids_before or absorbed_source_ids or combined_source_ids:
            lines.append(
                "  - merge_evidence: target_source_memory_ids_before={target_ids} | absorbed_source_memory_ids={absorbed_ids} | combined_source_memory_ids_after_merge={combined_ids}".format(
                    target_ids=target_source_ids_before or [],
                    absorbed_ids=absorbed_source_ids or [],
                    combined_ids=combined_source_ids or [],
                )
            )
        if isinstance(target_before, dict):
            lines.append(
                "  - target_before: title={title} | source_memory_ids={source_ids} | summary={summary}".format(
                    title=target_before.get("title") or "",
                    source_ids=target_before.get("source_memory_ids") or [],
                    summary=str(target_before.get("summary") or "").strip(),
                )
            )
        if isinstance(target_after, dict):
            lines.append(
                "  - target_after: title={title} | source_memory_ids={source_ids} | summary={summary}".format(
                    title=target_after.get("title") or "",
                    source_ids=target_after.get("source_memory_ids") or [],
                    summary=str(target_after.get("summary") or "").strip(),
                )
            )
        if isinstance(absorbed_scenarios, list):
            for absorbed in absorbed_scenarios:
                if not isinstance(absorbed, dict):
                    continue
                lines.append(
                    "  - absorbed_before: scenario_id={scenario_id} | title={title} | source_memory_ids={source_ids} | summary={summary}".format(
                        scenario_id=absorbed.get("scenario_id") or absorbed.get("id") or "",
                        title=absorbed.get("title") or "",
                        source_ids=absorbed.get("source_memory_ids") or [],
                        summary=str(absorbed.get("summary") or "").strip(),
                    )
                )
    return lines


def _read_operation_field(operation: Any, field: str, default: Any = None) -> Any:
    """兼容 dict 和 ORM operation 记录，统一读取字段。"""
    if isinstance(operation, dict):
        return operation.get(field, default)
    return getattr(operation, field, default)


def _scenario_operation_summary(operation_records: list[Any] | None = None) -> dict[str, Any]:
    """把某个场景的操作记录压成 scene_index 可读摘要。

    scene_index 是导航入口，不适合塞完整时间线；这里只放最近动作和计数，
    详细历史仍然留在单个 scene Markdown 和 `scenario_operations` 表里。
    """
    records = operation_records or []
    if not records:
        return {"operation_count": 0, "last_operation": None}

    latest = records[-1]
    created_at = _read_operation_field(latest, "created_at")
    if hasattr(created_at, "isoformat"):
        created_at = created_at.isoformat()
    operation_payload = _read_operation_field(latest, "operation_payload")
    if operation_payload is None and isinstance(latest, dict):
        operation_payload = latest
    operation_payload = operation_payload if isinstance(operation_payload, dict) else {}
    return {
        "operation_count": len(records),
        "last_operation": {
            "operation_id": _read_operation_field(latest, "id"),
            "model_action": _read_operation_field(latest, "model_action"),
            "effective_action": _read_operation_field(latest, "effective_action"),
            "reason": _read_operation_field(latest, "reason"),
            "created_at": created_at,
            # scene_index 是 L2 工作区入口。这里保留最近一次 update/merge 的
            # snapshot 线索，让用户无需先打开具体场景块也能发现回滚入口。
            "snapshot_path": operation_payload.get("snapshot_path"),
            "absorbed_snapshot_paths": operation_payload.get("absorbed_snapshot_paths") or [],
        },
    }


def write_scenario_markdown_projection(
    scenario,
    source_memories: list | None = None,
    operation_records: list[Any] | None = None,
) -> Path:
    """把 L2 场景写成 Markdown 镜像，方便像 Tencent scene_blocks 一样直接打开检查。"""
    path = _scenario_markdown_path(scenario.user_id, scenario.id, scenario.title)
    source_ids = scenario.source_memory_ids or []
    evidence_lines = _format_scenario_evidence_lines(scenario, source_memories)
    operation_lines = _format_scenario_operation_lines(operation_records)
    content = (
        f"# {scenario.title}\n\n"
        f"- scenario_id: {scenario.id}\n"
        f"- user_id: {scenario.user_id}\n"
        f"- session_id: {scenario.session_id or ''}\n"
        f"- scenario_type: {getattr(scenario, 'scenario_type', 'general') or 'general'}\n"
        f"- heat: {getattr(scenario, 'heat', 1) or 1}\n"
        f"- evidence_count: {getattr(scenario, 'evidence_count', 0) or 0}\n"
        f"- status: {scenario.status}\n"
        f"- source_memory_ids: {source_ids}\n\n"
        "## Summary\n\n"
        f"{scenario.summary.strip()}\n"
    )
    if evidence_lines:
        content += "\n## Evidence Memories\n\n" + "\n".join(evidence_lines) + "\n"
    if operation_lines:
        content += "\n## Operation Timeline\n\n" + "\n".join(operation_lines) + "\n"
    path.write_text(content, encoding="utf-8")
    return path


async def write_scenario_markdown_projection_with_history(
    session: AsyncSession,
    scenario,
    source_memories: list | None = None,
    *,
    operation_limit: int = 20,
) -> Path:
    """把场景当前状态和最近操作历史一起写入 Markdown 投影。

    Tencent 的 scene block 更像长期工作区：不仅能看“当前摘要”，还要看
    它怎么演化到现在。这里读取正式 `scenario_operations` 表，再把最近
    操作按时间正序写进 Markdown；投影仍然只是镜像，不替代 MySQL 真源。
    """
    operations = await list_scenario_operations(
        session,
        user_id=scenario.user_id,
        scenario_id=scenario.id,
        limit=operation_limit,
    )
    return write_scenario_markdown_projection(
        scenario,
        source_memories,
        operation_records=list(reversed(operations)),
    )


def write_scenario_index_projection(
    user_id: str,
    scenarios: list,
    operation_records_by_scenario: dict[int, list[Any]] | None = None,
) -> Path:
    """写入 L2 场景索引，方便从一个文件导航所有 scene_blocks。

    单个 Markdown 场景块适合读细节，scene_index.json 适合快速看当前用户
    有哪些长期主题、热度如何、证据量多少，以及对应 Markdown 文件在哪里。
    它只是 MySQL `scenarios` 的可读镜像，不是真源。
    """
    active_scenarios = [scenario for scenario in scenarios if getattr(scenario, "status", "active") == "active"]
    active_scenarios.sort(
        key=lambda item: (
            getattr(item, "heat", 0) or 0,
            getattr(item, "evidence_count", 0) or 0,
            getattr(item, "id", 0) or 0,
        ),
        reverse=True,
    )
    items: list[dict[str, Any]] = []
    operation_records_by_scenario = operation_records_by_scenario or {}
    for scenario in active_scenarios:
        markdown_path = _scenario_markdown_path(scenario.user_id, scenario.id, scenario.title)
        operation_summary = _scenario_operation_summary(operation_records_by_scenario.get(scenario.id))
        items.append(
            {
                "scenario_id": scenario.id,
                "title": scenario.title,
                "scenario_type": getattr(scenario, "scenario_type", "general") or "general",
                "heat": getattr(scenario, "heat", 1) or 1,
                "evidence_count": getattr(scenario, "evidence_count", 0) or 0,
                "session_id": scenario.session_id,
                "source_memory_ids": scenario.source_memory_ids or [],
                "status": scenario.status,
                "markdown_path": str(markdown_path),
                "last_touched_at": scenario.last_touched_at.isoformat() if getattr(scenario, "last_touched_at", None) else None,
                "updated_at": scenario.updated_at.isoformat() if getattr(scenario, "updated_at", None) else None,
                "operation_count": operation_summary["operation_count"],
                "last_operation": operation_summary["last_operation"],
            }
        )
    by_type: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        scenario_type = str(item.get("scenario_type") or "general")
        by_type.setdefault(scenario_type, []).append(
            {
                "scenario_id": item["scenario_id"],
                "title": item["title"],
                "heat": item["heat"],
                "evidence_count": item["evidence_count"],
                "markdown_path": item["markdown_path"],
                "operation_count": item["operation_count"],
                "last_operation": item["last_operation"],
            }
        )
    top_scenarios = [
        {
            "scenario_id": item["scenario_id"],
            "title": item["title"],
            "scenario_type": item["scenario_type"],
            "heat": item["heat"],
            "evidence_count": item["evidence_count"],
            "markdown_path": item["markdown_path"],
            "operation_count": item["operation_count"],
            "last_operation": item["last_operation"],
        }
        for item in items[:8]
    ]
    context_block = "\n".join(
        "- [{id}] {title} ({type}, heat={heat}, evidence={evidence}, last={last})".format(
            id=item["scenario_id"],
            title=item["title"],
            type=item["scenario_type"],
            heat=item["heat"],
            evidence=item["evidence_count"],
            last=(item["last_operation"] or {}).get("effective_action") or "none",
        )
        for item in top_scenarios[:5]
    )
    governance = build_scenario_inflation_diagnostics(scenarios)
    payload = {
        "user_id": user_id,
        "generated_at": datetime.now().isoformat(),
        "active_count": len(items),
        "governance": governance,
        "navigation": {
            # navigation 是给人和 agent 快速选场景的稳定入口，不是真源。
            "top_scenarios": top_scenarios,
            "by_type": by_type,
            "drilldown_order": [item["scenario_id"] for item in top_scenarios],
            "context_block": context_block,
            "next_actions": [
                "先看 top_scenarios 判断当前用户最热长期主题。",
                "需要证据时用 scenario_id 调 drill_down_scenario，再沿 source_memory_ids 下钻。",
                "场景过多或低证据场景过多时，优先检查 L2 merge/update 质量。",
                *governance.get("next_actions", []),
            ],
        },
        "scenarios": items,
    }
    path = _scenario_index_path(user_id)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


async def write_scenario_index_projection_with_history(
    session: AsyncSession,
    *,
    user_id: str,
    scenarios: list,
    operation_limit: int = 100,
) -> Path:
    """写入带最近操作摘要的 scene_index.json。

    这让人先打开索引就能知道哪些场景最近发生过 update/merge/rollback，
    再决定是否下钻到具体 scene Markdown 看完整时间线。
    """
    operations = await list_scenario_operations(
        session,
        user_id=user_id,
        scenario_id=None,
        limit=operation_limit,
    )
    grouped: dict[int, list[Any]] = {}
    # storage 返回倒序，投影里按旧到新聚合，方便 last_operation 取最后一条。
    for operation in reversed(operations):
        scenario_id = _read_operation_field(operation, "target_scenario_id")
        if isinstance(scenario_id, int):
            grouped.setdefault(scenario_id, []).append(operation)
    return write_scenario_index_projection(user_id, scenarios, grouped)


def _snapshot_root(user_id: str) -> Path:
    """返回 L2 场景快照目录，用于更新/合并前保留旧状态。"""
    root = Path(get_settings().TARGET_FILE_SANDBOX) / "snapshots" / "scenarios" / user_id
    root.mkdir(parents=True, exist_ok=True)
    return root


def _serialize_scenario_for_snapshot(scenario) -> dict[str, Any]:
    """把旧 scenario 转成 JSON 快照，便于出错后人工回滚。"""
    return {
        "id": scenario.id,
        "user_id": scenario.user_id,
        "session_id": scenario.session_id,
        "title": scenario.title,
        "summary": scenario.summary,
        "source_memory_ids": scenario.source_memory_ids or [],
        "scenario_type": getattr(scenario, "scenario_type", "general") or "general",
        "heat": getattr(scenario, "heat", 1) or 1,
        "evidence_count": getattr(scenario, "evidence_count", 0) or 0,
        "status": scenario.status,
        "embedding_status": scenario.embedding_status,
        "created_at": scenario.created_at.isoformat() if getattr(scenario, "created_at", None) else None,
        "updated_at": scenario.updated_at.isoformat() if getattr(scenario, "updated_at", None) else None,
        "last_touched_at": scenario.last_touched_at.isoformat() if getattr(scenario, "last_touched_at", None) else None,
    }


def write_scenario_snapshot(scenario, *, reason: str, payload: dict[str, Any] | None = None) -> Path:
    """写入场景更新前快照。

    Tencent 的 scene_blocks 会在 LLM 写入前备份目录。这里先用更轻的
    JSON snapshot 保留 MySQL 旧状态，后续如果 LLM 输出坏了或 merge 错了，
    至少能从诊断包里找回旧 title/summary/source ids。
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = _snapshot_root(scenario.user_id) / f"{stamp}-scenario-{scenario.id}-{reason}.json"
    snapshot = {
        "reason": reason,
        "created_at": datetime.now().isoformat(),
        "before": _serialize_scenario_for_snapshot(scenario),
        "payload": payload or {},
    }
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# L1 -> L2 输入治理：按 scene_hint 分组，判断 L2 是否具备稳定主题来源
# ---------------------------------------------------------------------------


def _memory_scene_hint(memory) -> str:
    """读取 L1 预先标注的场景提示，兼容旧数据没有该字段的情况。"""
    return (getattr(memory, "scene_hint", None) or "").strip()


def build_scene_hint_group_snapshot(memories: list) -> list[dict[str, Any]]:
    """把本次 L2 输入按 scene_hint 分组，形成可诊断的轻量快照。

    L2 场景不是凭空“猜主题”，而是优先读取 L1 在提取阶段给出的
    `scene_hint`。这个快照会进入 quality_metrics，方便在 demo/诊断包里
    看清楚：哪些 L1 被视为同一候选场景簇、哪些旧数据还没有 scene_hint。
    """
    groups: dict[str, list] = {}
    for memory in memories:
        scene_hint = _memory_scene_hint(memory) or "未分组"
        groups.setdefault(scene_hint, []).append(memory)

    snapshots: list[dict[str, Any]] = []
    for scene_hint, group_memories in groups.items():
        priorities = [getattr(memory, "priority", 0) or 0 for memory in group_memories]
        snapshots.append(
            {
                "scene_hint": scene_hint,
                "memory_ids": [getattr(memory, "id", None) for memory in group_memories],
                "memory_count": len(group_memories),
                "max_priority": max(priorities) if priorities else 0,
                "memory_types": sorted({str(getattr(memory, "memory_type", "unknown") or "unknown") for memory in group_memories}),
            }
        )

    snapshots.sort(key=lambda item: (item["memory_count"], item["max_priority"], item["scene_hint"]), reverse=True)
    return snapshots


def build_scene_hint_quality_summary(groups: list[dict[str, Any]], *, source_memory_count: int) -> dict[str, Any]:
    """把 L1 scene_hint 分组压成 L2 可读质量摘要。

    Tencent 风格的 L2 不是从平铺 L1 里盲猜主题，而是沿着 L1 提前给出的
    scene_hint 维护场景块。这里把 scene_hint 覆盖率和分组形态变成正式指标，
    方便 worker、Demo 和回放判断：L2 是拿到了清楚的候选场景，还是仍在处理
    大量未分组旧数据。
    """
    valid_groups = [group for group in groups if isinstance(group, dict)]
    ungrouped = [group for group in valid_groups if str(group.get("scene_hint") or "") == "未分组"]
    grouped_memory_count = sum(
        int(group.get("memory_count") or 0)
        for group in valid_groups
        if str(group.get("scene_hint") or "") != "未分组"
    )
    ungrouped_memory_count = sum(int(group.get("memory_count") or 0) for group in ungrouped)
    coverage_rate = round(grouped_memory_count / source_memory_count, 4) if source_memory_count else 0.0
    max_group_memory_count = max([int(group.get("memory_count") or 0) for group in valid_groups] or [0])
    multi_memory_group_count = sum(1 for group in valid_groups if int(group.get("memory_count") or 0) >= 2)
    if source_memory_count == 0:
        status = "empty"
        next_action = "wait_for_l1_memories"
    elif coverage_rate >= 0.8 and multi_memory_group_count > 0:
        status = "ready"
        next_action = "build_l2_from_scene_hint_groups"
    elif coverage_rate > 0:
        status = "partial"
        next_action = "improve_l1_scene_hint_coverage"
    else:
        status = "missing"
        next_action = "review_l1_extraction_scene_hint"
    return {
        "status": status,
        "next_action": next_action,
        "source_memory_count": source_memory_count,
        "scene_hint_group_count": len(valid_groups),
        "grouped_memory_count": grouped_memory_count,
        "ungrouped_memory_count": ungrouped_memory_count,
        "ungrouped_scene_hint_count": len(ungrouped),
        "multi_memory_group_count": multi_memory_group_count,
        "max_scene_hint_group_memory_count": max_group_memory_count,
        "scene_hint_coverage_rate": coverage_rate,
        "l2_ready": status == "ready",
    }


def _read_scenario_field(scenario: Any, field: str, default: Any = None) -> Any:
    """兼容 ORM 对象和诊断导出的 dict，统一读取场景字段。"""
    if isinstance(scenario, dict):
        return scenario.get(field, default)
    return getattr(scenario, field, default)


def _normalize_scenario_title(title: str) -> str:
    """把场景标题归一化，用于发现近似重复的 L2 场景。

    这里故意只做轻量规则，不替代向量去重；它用于诊断“可能膨胀”的标题簇，
    让用户在 Demo/诊断包里快速看见哪些场景需要 merge。
    """
    text = re.sub(r"[\s\-_/·:：,，.。]+", "", title.strip().lower())
    for suffix in ("偏好", "约束", "场景", "主题", "长期记忆"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text or title.strip().lower()


def _scenario_topics(scenario: Any) -> set[str]:
    """抽取 L2 场景可用于治理的主题标签。

    标题相似只是重复场景的一种情况；实际使用里，模型常把同一长期主题
    换成不同标题。这里把 title / summary / scenario_type 合并成 topic，
    让 scene_index 能提示“同主题应 merge”，而不是继续 create。
    """
    text = " ".join(
        str(_read_scenario_field(scenario, field, "") or "")
        for field in ("title", "summary", "scenario_type")
    )
    return extract_memory_topics(text)


# ---------------------------------------------------------------------------
# L2 膨胀治理：标题、主题、证据量和 merge 建议
# ---------------------------------------------------------------------------


def _scenario_rank_key(scenario: Any) -> tuple[int, int, int]:
    """场景治理选择主场景时的排序：证据多、热度高、id 新的优先保留。"""
    return (
        int(_read_scenario_field(scenario, "evidence_count", 0) or 0),
        int(_read_scenario_field(scenario, "heat", 0) or 0),
        int(_read_scenario_field(scenario, "id", 0) or 0),
    )


def _merge_group_from_scenarios(group: list[Any], *, reason: str, topics: list[str] | None = None) -> dict[str, Any]:
    """把一组疑似重复场景整理成可执行 merge 建议。"""
    sorted_group = sorted(group, key=_scenario_rank_key, reverse=True)
    primary = sorted_group[0]
    absorbed = sorted_group[1:]
    return {
        "reason": reason,
        "topics": topics or [],
        "titles": [str(_read_scenario_field(item, "title", "")) for item in group],
        "scenario_ids": [_read_scenario_field(item, "id") for item in group],
        "evidence_counts": [int(_read_scenario_field(item, "evidence_count", 0) or 0) for item in group],
        "recommended_primary_scenario_id": _read_scenario_field(primary, "id"),
        "recommended_absorb_scenario_ids": [_read_scenario_field(item, "id") for item in absorbed],
    }


def _dedupe_recommended_merge_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 primary + absorbed 去重，避免标题重复和 topic 重复给出同一条建议。"""
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, tuple[Any, ...]]] = set()
    for group in groups:
        absorbed = tuple(sorted(group.get("recommended_absorb_scenario_ids") or []))
        key = (group.get("recommended_primary_scenario_id"), absorbed)
        if key in seen or not absorbed:
            continue
        seen.add(key)
        deduped.append(group)
    return deduped


def build_scenario_inflation_diagnostics(
    scenarios: list[Any],
    *,
    max_active_scenarios: int = MAX_ACTIVE_SCENARIOS,
    low_evidence_threshold: int = 2,
) -> dict[str, Any]:
    """诊断 L2 场景是否正在碎片化或膨胀。

    TencentDB-Agent-Memory 的 L2 是可演化 scene_blocks，不希望同一主题越建越碎。
    这个诊断不修改数据，只回答三类问题：
    - active 场景是否接近上限
    - 是否存在同标题/近似标题的重复 active 场景
    - 是否有大量 evidence_count 很低的弱场景
    """
    active = [item for item in scenarios if (_read_scenario_field(item, "status", "active") or "active") == "active"]
    merged = [item for item in scenarios if _read_scenario_field(item, "status") == "merged"]
    low_evidence = [
        item
        for item in active
        if int(_read_scenario_field(item, "evidence_count", 0) or 0) < low_evidence_threshold
    ]
    missing_touch = [item for item in active if not _read_scenario_field(item, "last_touched_at")]

    title_groups: dict[str, list[Any]] = {}
    for scenario in active:
        title = str(_read_scenario_field(scenario, "title", "") or "")
        if not title.strip():
            continue
        title_groups.setdefault(_normalize_scenario_title(title), []).append(scenario)

    duplicate_title_groups = []
    for group in title_groups.values():
        if len(group) < 2:
            continue
        # scene_index 不只提示“有重复”，还要给出可执行的 merge 方向：
        # 证据更多、热度更高的场景优先作为主场景，其余场景作为吸收对象。
        duplicate_title_groups.append(_merge_group_from_scenarios(group, reason="normalized_title_duplicate"))

    topic_groups: dict[str, list[Any]] = {}
    for scenario in active:
        for topic in _scenario_topics(scenario):
            topic_groups.setdefault(topic, []).append(scenario)

    duplicate_topic_groups = []
    for topic, group in sorted(topic_groups.items()):
        if len(group) < 2:
            continue
        duplicate_topic_groups.append(
            _merge_group_from_scenarios(group, reason="topic_overlap_duplicate", topics=[topic])
        )
    recommended_merge_groups = _dedupe_recommended_merge_groups(
        [*duplicate_title_groups, *duplicate_topic_groups]
    )

    type_counts: dict[str, int] = {}
    for scenario in active:
        scenario_type = str(_read_scenario_field(scenario, "scenario_type", "general") or "general")
        type_counts[scenario_type] = type_counts.get(scenario_type, 0) + 1

    active_ratio = len(active) / max(1, max_active_scenarios)
    low_evidence_ratio = len(low_evidence) / max(1, len(active))
    next_actions: list[str] = []
    if active_ratio >= 0.8:
        next_actions.append("active L2 场景接近上限；后续 build_l2 应优先 update/merge，避免继续 create。")
    if duplicate_title_groups:
        merge_count = sum(len(group.get("recommended_absorb_scenario_ids") or []) for group in duplicate_title_groups)
        next_actions.append(f"发现近似重复标题场景；建议按 recommended_merge_groups 合并 {merge_count} 个重复 scene_blocks。")
    if duplicate_topic_groups:
        merge_count = sum(len(group.get("recommended_absorb_scenario_ids") or []) for group in duplicate_topic_groups)
        next_actions.append(f"发现同主题不同标题场景；建议按 topic_overlap_duplicate 合并 {merge_count} 个重复 scene_blocks。")
    if low_evidence_ratio >= 0.5 and active:
        next_actions.append("低证据场景占比较高；建议提高 L2 接受门槛，或等待更多 L1 再生成场景。")
    if missing_touch:
        next_actions.append("部分 active 场景缺少 last_touched_at；建议重建或更新这些场景的演化元信息。")
    if not next_actions:
        next_actions.append("L2 场景数量和证据分布暂时健康。")

    return {
        "active_count": len(active),
        "merged_count": len(merged),
        "max_active_scenarios": max_active_scenarios,
        "active_ratio": round(active_ratio, 3),
        "low_evidence_threshold": low_evidence_threshold,
        "low_evidence_count": len(low_evidence),
        "low_evidence_ratio": round(low_evidence_ratio, 3),
        "missing_last_touched_count": len(missing_touch),
        "duplicate_title_group_count": len(duplicate_title_groups),
        "duplicate_title_groups": duplicate_title_groups[:10],
        "duplicate_topic_group_count": len(duplicate_topic_groups),
        "duplicate_topic_groups": duplicate_topic_groups[:10],
        "recommended_merge_groups": [
            {
                "primary_scenario_id": group["recommended_primary_scenario_id"],
                "absorb_scenario_ids": group["recommended_absorb_scenario_ids"],
                "reason": group["reason"],
                "titles": group["titles"],
                **({"topics": group["topics"]} if group.get("topics") else {}),
            }
            for group in recommended_merge_groups[:10]
            if group["recommended_absorb_scenario_ids"]
        ],
        "scenario_type_counts": dict(sorted(type_counts.items())),
        "needs_attention": bool(
            active_ratio >= 0.8
            or duplicate_title_groups
            or duplicate_topic_groups
            or (low_evidence_ratio >= 0.5 and active)
            or missing_touch
        ),
        "next_actions": next_actions,
    }


def _find_normalized_title_duplicate(existing_scenarios: list[Any], item: ScenarioPayload):
    """在已有 active 场景里按归一化标题找近似重复场景。

    LLM 有时会把“中文协作偏好”说成“中文协作”或“中文协作场景”。
    如果只靠精确标题，会继续 create 出碎片场景；这里在向量检索前先做
    便宜、可解释的标题归一化匹配，命中后把 create 转成 update。
    """
    target = _normalize_scenario_title(item.title)
    if not target:
        return None
    for scenario in existing_scenarios:
        if (_read_scenario_field(scenario, "status", "active") or "active") != "active":
            continue
        existing_title = str(_read_scenario_field(scenario, "title", "") or "")
        existing = _normalize_scenario_title(existing_title)
        if existing and (existing == target or existing in target or target in existing):
            return scenario
    return None


def _item_scene_hints(item: ScenarioPayload, memory_by_id: dict[int, Any]) -> set[str]:
    """根据 L2 候选引用的 L1，反查这批记忆所属的 scene_hint。

    LLM 有时会换一个新标题再次 create，但它引用的 L1 其实已经属于某个
    既有 scene_hint。这里把 scene_hint 作为系统级防膨胀信号，避免场景
    只因为标题不同就继续膨胀。
    """
    hints: set[str] = set()
    for memory_id in item.source_memory_ids:
        memory = memory_by_id.get(memory_id)
        if memory is None:
            continue
        hint = _memory_scene_hint(memory)
        if hint and hint != "未分组":
            hints.add(hint)
    return hints


def _find_scene_hint_duplicate(
    existing_scenarios: list[Any],
    item: ScenarioPayload,
    memory_by_id: dict[int, Any],
):
    """用 L1 的 scene_hint 匹配已有场景，拦截同主题重复 create。

    这是比标题匹配更接近 Tencent scene_blocks 的约束：L2 不是“生成新标题”
    的地方，而是维护长期场景块的地方。只要新候选的 scene_hint 已经被某个
    active 场景承载，就优先 update 这个场景。
    """
    hints = _item_scene_hints(item, memory_by_id)
    if not hints:
        return None

    normalized_hints = {_normalize_scenario_title(hint) for hint in hints if _normalize_scenario_title(hint)}
    hint_topics: set[str] = set()
    for hint in hints:
        hint_topics.update(extract_memory_topics(hint))
    for scenario in existing_scenarios:
        if (_read_scenario_field(scenario, "status", "active") or "active") != "active":
            continue
        searchable_text = " ".join(
            str(_read_scenario_field(scenario, field, "") or "")
            for field in ("title", "summary", "scenario_type")
        )
        normalized_scenario = _normalize_scenario_title(searchable_text)
        if any(hint and (hint in normalized_scenario or normalized_scenario in hint) for hint in normalized_hints):
            return scenario
        # scene_hint 经常会被模型换一种中文说法，比如“中文注释与简洁回答”
        # 和“中文协作与简洁表达”。字符串不一定互相包含，但 topic 规则能识别
        # 它们都属于同一长期场景簇，从而避免 L2 继续碎片化 create。
        scenario_topics = extract_memory_topics(searchable_text)
        if hint_topics and scenario_topics and hint_topics & scenario_topics:
            return scenario
    return None


# ---------------------------------------------------------------------------
# L2 操作账本：记录模型建议、系统改写、update/merge 前后状态
# ---------------------------------------------------------------------------


def _scenario_operation_state(scenario) -> dict[str, Any]:
    """把 L2 场景当前状态压成 operation_payload 可保存的审计快照。

    `write_scenario_snapshot()` 会写完整 JSON 文件；这里保存的是轻量摘要，
    目的是让 scenario_operations 和 scene Markdown 时间线不用再额外回表，
    也能解释一次 update/merge 的前后变化。
    """

    return {
        "scenario_id": getattr(scenario, "id", None),
        "title": getattr(scenario, "title", None),
        "summary": getattr(scenario, "summary", None),
        "source_memory_ids": list(getattr(scenario, "source_memory_ids", None) or []),
        "scenario_type": getattr(scenario, "scenario_type", None),
        "status": getattr(scenario, "status", None),
        "heat": getattr(scenario, "heat", None),
        "evidence_count": getattr(scenario, "evidence_count", None),
    }


def _scenario_state_source_ids(state: dict[str, Any] | None) -> list[int]:
    """从场景状态快照里取出可下钻的 L1 memory id。

    L2 merge 的关键审计信息不是“吸收了哪个 scenario id”，而是“吸收了哪些
    L1 证据”。这里统一做一次轻量清洗，保证 operation_payload 里的证据链
    是稳定的 int 列表，后续 projection / Demo / tool 都能直接使用。
    """

    if not isinstance(state, dict):
        return []
    source_ids = state.get("source_memory_ids")
    return [memory_id for memory_id in source_ids if isinstance(memory_id, int)] if isinstance(source_ids, list) else []


def _merge_absorbed_source_ids(absorbed_scenarios: list[dict[str, Any]] | None) -> list[int]:
    """汇总 merge 被吸收场景原本拥有的 L1 证据 id。"""

    absorbed_scenarios = absorbed_scenarios or []
    return sorted(
        {
            memory_id
            for scenario_state in absorbed_scenarios
            for memory_id in _scenario_state_source_ids(scenario_state)
        }
    )


def _scenario_action_record(
    item: ScenarioPayload,
    *,
    effective_action: str,
    reason: str,
    target_scenario_id: int | None = None,
    absorbed_scenario_ids: list[int] | None = None,
    target_before: dict[str, Any] | None = None,
    target_after: dict[str, Any] | None = None,
    absorbed_scenarios: list[dict[str, Any]] | None = None,
    snapshot_path: str | None = None,
    absorbed_snapshot_paths: list[str] | None = None,
) -> dict[str, Any]:
    """生成 L2 场景操作审计记录。

    Tencent 的 scene block 演化不是黑盒：需要知道模型原始想 create/update/merge，
    系统最后实际执行了什么，以及为什么发生覆盖。这里先把 ledger 放进
    quality_metrics，避免新增表；后续如果需要独立表，可以直接迁移这份结构。
    """
    target_before_source_ids = _scenario_state_source_ids(target_before)
    target_after_source_ids = _scenario_state_source_ids(target_after)
    absorbed_source_ids = _merge_absorbed_source_ids(absorbed_scenarios)
    combined_source_ids = sorted(set(target_after_source_ids or item.source_memory_ids or []) | set(absorbed_source_ids))

    return {
        "model_action": item.action,
        "effective_action": effective_action,
        "reason": reason,
        "title": item.title,
        "scenario_type": item.scenario_type,
        "model_scenario_id": item.scenario_id,
        "target_scenario_id": target_scenario_id,
        "merge_scenario_ids": item.merge_scenario_ids or [],
        "absorbed_scenario_ids": absorbed_scenario_ids or [],
        "absorbed_scenarios": absorbed_scenarios or [],
        "target_before": target_before,
        "target_after": target_after,
        # 下面三个字段专门服务 Tencent 式 L2 可演化审计：merge 之后必须能
        # 清楚解释目标场景原有证据、被吸收场景证据、最终合并证据分别是什么。
        "target_source_memory_ids_before": target_before_source_ids,
        "absorbed_source_memory_ids": absorbed_source_ids,
        "combined_source_memory_ids_after_merge": combined_source_ids,
        # update/merge 前写入的 snapshot 路径要进入 operation ledger，
        # 这样 scene block 投影里能直接看到本次演化的回滚点。
        "snapshot_path": snapshot_path,
        "absorbed_snapshot_paths": absorbed_snapshot_paths or [],
        "source_memory_ids": item.source_memory_ids,
        "system_overrode_model_action": item.action != effective_action,
    }


def _summarize_scenario_action_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """把 L2 操作记录压成诊断摘要，方便 demo/诊断包快速看系统行为。"""
    duplicate_prevention_reasons = {
        "exact_title_duplicate",
        "normalized_title_duplicate",
        "scene_hint_duplicate",
        "vector_similarity_duplicate",
        "pre_build_normalized_title_duplicate",
        "pre_build_topic_overlap_duplicate",
    }
    by_model_action: dict[str, int] = {}
    by_effective_action: dict[str, int] = {}
    by_reason: dict[str, int] = {}
    override_count = 0
    prevented_duplicate_create_count = 0
    create_pressure_count = 0
    create_pressure_records: list[dict[str, Any]] = []
    duplicate_prevention_records: list[dict[str, Any]] = []
    for record in records:
        model_action = str(record.get("model_action") or "unknown")
        action = str(record.get("effective_action") or "unknown")
        reason = str(record.get("reason") or "unknown")
        by_model_action[model_action] = by_model_action.get(model_action, 0) + 1
        by_effective_action[action] = by_effective_action.get(action, 0) + 1
        by_reason[reason] = by_reason.get(reason, 0) + 1
        if model_action == "create":
            create_pressure_count += 1
            create_pressure_records.append(
                {
                    "title": record.get("title"),
                    "effective_action": action,
                    "reason": reason,
                    "target_scenario_id": record.get("target_scenario_id"),
                    "absorbed_scenario_ids": record.get("absorbed_scenario_ids") or [],
                    "source_memory_ids": record.get("source_memory_ids") or [],
                }
            )
        if record.get("system_overrode_model_action"):
            override_count += 1
        # Tencent 的 L2 重点不是“建了多少场景”，而是避免重复 create。
        # 这里把系统拦截重复场景的次数显式暴露给 demo/回放，方便观察 L2 是否膨胀。
        if model_action == "create" and action != "create" and reason in duplicate_prevention_reasons:
            prevented_duplicate_create_count += 1
            duplicate_prevention_records.append(
                {
                    "title": record.get("title"),
                    "effective_action": action,
                    "reason": reason,
                    "target_scenario_id": record.get("target_scenario_id"),
                    "absorbed_scenario_ids": record.get("absorbed_scenario_ids") or [],
                    "source_memory_ids": record.get("source_memory_ids") or [],
                }
            )
    return {
        "total": len(records),
        "by_model_action": dict(sorted(by_model_action.items())),
        "by_effective_action": dict(sorted(by_effective_action.items())),
        "by_reason": dict(sorted(by_reason.items())),
        "system_override_count": override_count,
        "create_pressure_count": create_pressure_count,
        "prevented_duplicate_create_count": prevented_duplicate_create_count,
        "duplicate_prevention_reasons": sorted(duplicate_prevention_reasons),
        # 这两个轻量列表不是业务真源，只服务白盒观察：Demo 可以直接告诉用户
        # 哪些模型 create 被保留、哪些被系统改成 update/merge。
        "create_pressure_records": create_pressure_records[:10],
        "duplicate_prevention_records": duplicate_prevention_records[:10],
        "create_to_update_or_merge_rate": (
            round(prevented_duplicate_create_count / create_pressure_count, 4) if create_pressure_count else 0.0
        ),
    }


# ---------------------------------------------------------------------------
# L2 质量摘要：把本轮是否有效演化、是否重复 create 压成可读状态
# ---------------------------------------------------------------------------


def _build_l2_quality_summary(
    *,
    build_status: str,
    parsed_count: int,
    accepted_count: int,
    built_count: int,
    updated_count: int,
    merged_count: int,
    rejected_single_source_count: int,
    rejected_no_evidence_count: int,
    skipped_create_limit_count: int,
    skipped_non_create_count: int,
    action_summary: dict[str, Any],
) -> dict[str, Any]:
    """生成 L2 场景构建的一眼可读质量摘要。

    `scenario_action_summary` 适合看详细统计；这个摘要更像 Tencent 的 pipeline
    状态灯：这一轮 L2 到底是有效演化、模型没产出、证据不足、被护栏跳过，
    还是主要在拦截重复 create。Demo / 回放可以直接读它决定下一步。
    """

    effective_change_count = built_count + updated_count + merged_count
    rejected_count = rejected_single_source_count + rejected_no_evidence_count
    skipped_count = skipped_create_limit_count + skipped_non_create_count
    system_override_count = int(action_summary.get("system_override_count") or 0)
    prevented_duplicate_create_count = int(action_summary.get("prevented_duplicate_create_count") or 0)
    create_pressure_count = int(action_summary.get("create_pressure_count") or 0)

    if build_status == "done" and effective_change_count > 0:
        status = "evolved"
        next_action = "continue_persona_refresh"
    elif build_status == "no_scenarios_parsed":
        status = "empty"
        next_action = "wait_for_more_l1_or_review_l2_prompt"
    elif build_status == "no_accepted_scenarios":
        status = "rejected"
        next_action = "review_l1_scene_hint_and_l2_evidence"
    elif build_status == "no_effective_changes" and prevented_duplicate_create_count > 0:
        status = "deduped"
        next_action = "no_new_scene_needed"
    elif build_status == "no_effective_changes":
        status = "skipped"
        next_action = "review_l2_guardrails"
    else:
        status = build_status or "unknown"
        next_action = "review_l2_quality_metrics"

    return {
        "status": status,
        "next_action": next_action,
        "build_status": build_status,
        "parsed_scenario_count": parsed_count,
        "accepted_scenario_count": accepted_count,
        "effective_change_count": effective_change_count,
        "built_count": built_count,
        "updated_count": updated_count,
        "merged_count": merged_count,
        "rejected_count": rejected_count,
        "rejected_single_source_count": rejected_single_source_count,
        "rejected_no_evidence_count": rejected_no_evidence_count,
        "skipped_count": skipped_count,
        "skipped_create_limit_count": skipped_create_limit_count,
        "skipped_non_create_count": skipped_non_create_count,
        "system_override_count": system_override_count,
        "create_pressure_count": create_pressure_count,
        "prevented_duplicate_create_count": prevented_duplicate_create_count,
        "create_to_update_or_merge_rate": action_summary.get("create_to_update_or_merge_rate"),
    }


def build_l2_evolution_summary(
    *,
    l2_quality_summary: dict[str, Any],
    action_records: list[dict[str, Any]],
    scene_hint_quality_summary: dict[str, Any],
    scene_workspace_summary: dict[str, Any],
    projection_written: bool,
) -> dict[str, Any]:
    """把 L2 是否具备 Tencent 式“可演化场景块”压成一眼可读状态。

    这不是新的业务真源，也不改变 create/update/merge 行为；它只是把散落在
    quality_metrics 里的关键信号收口：有没有 scene_hint 分组、有没有
    update/merge、有没有 snapshot 回滚点、有没有 Markdown/scene_index 投影、
    有没有拦截重复 create。Demo 和 worker 可以直接读这个摘要判断下一步。
    """

    updated_count = int(l2_quality_summary.get("updated_count") or 0)
    merged_count = int(l2_quality_summary.get("merged_count") or 0)
    built_count = int(l2_quality_summary.get("built_count") or 0)
    prevented_duplicate_create_count = int(l2_quality_summary.get("prevented_duplicate_create_count") or 0)
    create_to_update_or_merge_rate = l2_quality_summary.get("create_to_update_or_merge_rate")
    scene_hint_status = scene_hint_quality_summary.get("status")
    scene_hint_ready = bool(scene_hint_quality_summary.get("l2_ready"))
    workspace_has_index = bool(scene_workspace_summary.get("scene_index_exists"))
    workspace_block_count = int(scene_workspace_summary.get("scenario_block_count") or 0)

    snapshot_records = [
        record
        for record in action_records
        if record.get("snapshot_path") or record.get("absorbed_snapshot_paths")
    ]
    update_or_merge_records = [
        record
        for record in action_records
        if str(record.get("effective_action") or "") in {"update", "merge"}
    ]
    duplicate_prevention_records = [
        record
        for record in action_records
        if record.get("system_overrode_model_action") and str(record.get("effective_action") or "") in {"update", "merge"}
    ]
    has_update_or_merge = bool(updated_count or merged_count or update_or_merge_records)
    snapshot_ready = not update_or_merge_records or len(snapshot_records) >= len(update_or_merge_records)
    tencent_l2_ready = bool(
        projection_written
        and snapshot_ready
        and (has_update_or_merge or prevented_duplicate_create_count > 0 or built_count > 0)
    )

    if not projection_written:
        status = "projection_missing"
        next_action = "rewrite_scene_blocks_and_scene_index"
    elif not snapshot_ready:
        status = "missing_snapshot"
        next_action = "ensure_update_merge_writes_snapshot_before_mutating_scenario"
    elif has_update_or_merge:
        status = "evolved"
        next_action = "refresh_persona_from_l2_scene_blocks"
    elif prevented_duplicate_create_count > 0:
        status = "deduped"
        next_action = "keep_existing_scene_block_and_skip_new_create"
    elif built_count > 0:
        status = "created"
        next_action = "watch_for_future_update_merge_before_scene_inflates"
    elif scene_hint_status in {"missing", "partial"}:
        status = "scene_hint_not_ready"
        next_action = "improve_l1_scene_hint_before_building_more_l2"
    else:
        status = str(l2_quality_summary.get("status") or "idle")
        next_action = str(l2_quality_summary.get("next_action") or "wait_for_more_l1")

    return {
        "status": status,
        "next_action": next_action,
        "tencent_l2_ready": tencent_l2_ready,
        "scene_hint_ready": scene_hint_ready,
        "scene_hint_status": scene_hint_status,
        "projection_written": projection_written,
        "workspace_has_index": workspace_has_index,
        "workspace_block_count": workspace_block_count,
        "has_update_or_merge": has_update_or_merge,
        "snapshot_ready": snapshot_ready,
        "snapshot_record_count": len(snapshot_records),
        "update_or_merge_record_count": len(update_or_merge_records),
        "duplicate_prevention_count": prevented_duplicate_create_count,
        "duplicate_prevention_record_count": len(duplicate_prevention_records),
        "create_to_update_or_merge_rate": create_to_update_or_merge_rate,
        "built_count": built_count,
        "updated_count": updated_count,
        "merged_count": merged_count,
        "checklist": {
            "l1_scene_hint_groups_ready": scene_hint_ready,
            "l2_can_update_or_merge": has_update_or_merge or prevented_duplicate_create_count > 0,
            "snapshot_before_mutation": snapshot_ready,
            "white_box_projection_written": projection_written,
            "duplicate_create_guard_active": prevented_duplicate_create_count > 0,
        },
    }


def build_l2_governance_summary(
    *,
    pre_build_governance: dict[str, Any],
    action_summary: dict[str, Any],
    l2_evolution_summary: dict[str, Any],
) -> dict[str, Any]:
    """汇总 L2 场景治理状态，专门回答“是否还在重复 create”。

    Tencent 的 L2 主干能力不是多生成几个 summary，而是持续维护 scene block：
    已有相似场景时应该 merge/update，新建压力过高时要能被看见。这个摘要只做
    质量信号收口，不改变 MySQL 真源和实际 create/update/merge 行为。
    """

    recommended_merge_groups = pre_build_governance.get("recommended_merge_groups") or []
    create_pressure_count = int(action_summary.get("create_pressure_count") or 0)
    prevented_duplicate_create_count = int(action_summary.get("prevented_duplicate_create_count") or 0)
    system_override_count = int(action_summary.get("system_override_count") or 0)
    recommended_merge_group_count = len(recommended_merge_groups) if isinstance(recommended_merge_groups, list) else 0
    if recommended_merge_group_count:
        status = "merge_recommended"
        next_action = "merge_recommended_scene_blocks_before_more_create"
    elif prevented_duplicate_create_count:
        status = "duplicate_create_prevented"
        next_action = "keep_existing_scene_block_and_monitor_create_pressure"
    elif create_pressure_count and not bool(l2_evolution_summary.get("has_update_or_merge")):
        status = "create_pressure"
        next_action = "review_scene_hint_and_existing_scenarios_before_accepting_more_create"
    else:
        status = "healthy"
        next_action = "continue_incremental_l2_evolution"

    return {
        "status": status,
        "next_action": next_action,
        "recommended_merge_group_count": recommended_merge_group_count,
        "recommended_merge_groups": recommended_merge_groups[:5] if isinstance(recommended_merge_groups, list) else [],
        "create_pressure_count": create_pressure_count,
        "prevented_duplicate_create_count": prevented_duplicate_create_count,
        "create_pressure_records": action_summary.get("create_pressure_records") or [],
        "duplicate_prevention_records": action_summary.get("duplicate_prevention_records") or [],
        "system_override_count": system_override_count,
        "create_to_update_or_merge_rate": action_summary.get("create_to_update_or_merge_rate"),
        "needs_merge": recommended_merge_group_count > 0,
        "needs_attention": bool(
            recommended_merge_group_count
            or (create_pressure_count > 0 and prevented_duplicate_create_count == 0 and not bool(l2_evolution_summary.get("has_update_or_merge")))
        ),
    }


def _find_pre_build_merge_recommendation(
    pre_build_governance: dict[str, Any],
    item: ScenarioPayload,
) -> dict[str, Any] | None:
    """用构建前治理结果拦截同主题 create。

    `build_scenario_inflation_diagnostics()` 会先扫描已有 L2，给出
    recommended_merge_groups。Tencent 式 L2 主干要求：已有同主题 scene block
    时优先 update/merge，最后才 create。这里不粗暴禁止所有 create，只在候选
    标题/摘要命中推荐组标题或 topic 时，把它转向推荐 merge。
    """

    if item.action != "create":
        return None
    groups = pre_build_governance.get("recommended_merge_groups")
    if not isinstance(groups, list):
        return None

    item_text = f"{item.title}\n{item.summary}\n{item.scenario_type}"
    item_normalized = _normalize_scenario_title(item_text)
    item_topics = extract_memory_topics(item_text)

    for group in groups:
        if not isinstance(group, dict):
            continue
        primary_id = group.get("primary_scenario_id")
        absorb_ids = group.get("absorb_scenario_ids")
        if not isinstance(primary_id, int) or not isinstance(absorb_ids, list) or not absorb_ids:
            continue
        group_titles = [str(title) for title in group.get("titles", []) if isinstance(title, str)]
        group_topics = {str(topic) for topic in group.get("topics", []) if isinstance(topic, str)}
        normalized_titles = [_normalize_scenario_title(title) for title in group_titles]
        title_hit = any(
            normalized
            and item_normalized
            and (normalized in item_normalized or item_normalized in normalized)
            for normalized in normalized_titles
        )
        topic_hit = bool(group_topics and item_topics and group_topics & item_topics)
        if title_hit or topic_hit:
            return group
    return None


# ---------------------------------------------------------------------------
# L2 候选落库前匹配：优先 update/merge，最后才 create
# ---------------------------------------------------------------------------


def _resolve_scenario_build_status(
    *,
    parsed_count: int,
    accepted_count: int,
    built_count: int,
    updated_count: int,
    merged_count: int,
    action_records: list[dict[str, Any]],
) -> str:
    """把 L2 构建结果压成可诊断状态，而不是所有路径都返回 done。

    Tencent 风格的 scene pipeline 要能解释“为什么这轮没有产物”：
    - 模型没产出 JSON 场景
    - 候选都被长期性/证据规则拒绝
    - 候选被 active 数量上限或 non-create 护栏跳过
    这些都不是异常，但也不应伪装成普通完成。
    """
    if parsed_count <= 0:
        return "no_scenarios_parsed"
    if accepted_count <= 0:
        return "no_accepted_scenarios"
    if built_count + updated_count + merged_count <= 0 and action_records:
        return "no_effective_changes"
    return "done"


def _has_scene_evidence(item: ScenarioPayload, memories: list) -> bool:
    """判断一个 L2 候选是否真的有长期主题证据，而不是单条记忆复述。"""
    topic_union = set()
    scene_hints = set()
    for memory in memories:
        if memory.id not in item.source_memory_ids:
            continue
        topic_union.update(extract_memory_topics(memory.content))
        if hint := _memory_scene_hint(memory):
            scene_hints.add(hint)
    return bool(topic_union or scene_hints)


async def _find_existing_scenario(
    session: AsyncSession,
    *,
    user_id: str,
    item: ScenarioPayload,
    existing_scenarios: list[Any] | None = None,
    memory_by_id: dict[int, Any] | None = None,
):
    """按 LLM 指定 id、标题、scene_hint、向量相似度寻找可更新场景。

    返回值除了 existing scenario，还带 match_reason。这样 L2 质量指标可以
    解释“模型想 create，但系统为什么改成 update”，而不是只看到最终计数。
    """
    if item.scenario_id:
        existing = await get_scenario_by_id(session, item.scenario_id)
        if existing is not None and existing.user_id == user_id and existing.status == "active":
            return existing, "model_scenario_id"

    existing = await find_duplicate_scenario(session, user_id=user_id, title=item.title)
    if existing is not None:
        return existing, "exact_title_duplicate"

    normalized_duplicate = _find_normalized_title_duplicate(existing_scenarios or [], item)
    if normalized_duplicate is not None:
        return normalized_duplicate, "normalized_title_duplicate"

    scene_hint_duplicate = _find_scene_hint_duplicate(existing_scenarios or [], item, memory_by_id or {})
    if scene_hint_duplicate is not None:
        return scene_hint_duplicate, "scene_hint_duplicate"

    try:
        hits = await search_similar_documents(
            f"{item.title}\n{item.summary}",
            doc_type="scenario",
            user_id=user_id,
            top_k=3,
        )
        matched_hit = next(
            (
                hit
                for hit in hits
                if hit.doc_type == "scenario"
                and hit.score >= get_settings().VECTOR_DEDUPE_SCENARIO_THRESHOLD
            ),
            None,
        )
        if matched_hit is not None:
            existing = await get_scenario_by_id(session, matched_hit.sql_id)
            if existing is not None and existing.user_id == user_id and existing.status == "active":
                return existing, "vector_similarity_duplicate"
    except Exception:
        return None, "vector_search_failed"
    return None, "no_existing_match"


async def _resolve_existing_scenario_target(
    session: AsyncSession,
    *,
    user_id: str,
    item: ScenarioPayload,
    existing_scenarios: list[Any],
    memory_by_id: dict[int, Any],
    pre_build_governance: dict[str, Any],
) -> tuple[Any | None, str]:
    """为一个 L2 候选寻找应该 update/merge 的已有场景。

    执行步骤：
    1. 先用显式 id、标题、scene_hint、向量相似度找已有场景。
    2. 如果没找到，再参考构建前治理给出的 merge 建议。
    3. 如果模型明确给了 merge 主场景 id，最后按该 id 回表。

    这一步只负责“找目标”，不写库、不改计数器，避免 L2 主循环同时承担
    匹配、合并、落库三件事。
    """
    existing, match_reason = await _find_existing_scenario(
        session,
        user_id=user_id,
        item=item,
        existing_scenarios=existing_scenarios,
        memory_by_id=memory_by_id,
    )
    if existing is None:
        merge_recommendation = _find_pre_build_merge_recommendation(pre_build_governance, item)
        if merge_recommendation is not None:
            primary_id = merge_recommendation["primary_scenario_id"]
            absorb_ids = [
                scenario_id
                for scenario_id in merge_recommendation.get("absorb_scenario_ids", [])
                if isinstance(scenario_id, int)
            ]
            recommended_primary = await get_scenario_by_id(session, primary_id)
            if (
                recommended_primary is not None
                and recommended_primary.user_id == user_id
                and recommended_primary.status == "active"
            ):
                existing = recommended_primary
                item.merge_scenario_ids = [primary_id, *absorb_ids]
                match_reason = f"pre_build_{merge_recommendation.get('reason') or 'merge_recommended'}"

    if existing is None and item.action == "merge" and item.merge_scenario_ids:
        existing = await get_scenario_by_id(session, item.merge_scenario_ids[0])
        match_reason = "merge_primary_scenario_id" if existing is not None else "merge_primary_missing"

    return existing, match_reason


async def _create_scenario_from_item(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    item: ScenarioPayload,
    memories: list[Any],
) -> tuple[Any, dict[str, Any]]:
    """根据一个已通过治理的候选创建新的 L2 场景。

    这里不判断“该不该 create”，只执行已经确认的新建动作：
    1. 写入 scenarios 表。
    2. 生成 create action record。
    3. 写出该场景的人类可读 projection。

    计数器和 active 场景上限仍留在主循环里，避免 helper 隐式改变流程状态。
    """
    created = await insert_scenario(
        session,
        user_id=user_id,
        session_id=session_id,
        title=item.title,
        summary=item.summary,
        source_memory_ids=item.source_memory_ids,
        scenario_type=item.scenario_type,
    )
    action_record = _scenario_action_record(
        item,
        effective_action="create",
        reason="new_scene_created",
        target_scenario_id=created.id,
    )
    write_scenario_markdown_projection(created, memories, operation_records=[action_record])
    return created, action_record


async def _update_existing_scenario_from_item(
    session: AsyncSession,
    *,
    existing: Any,
    item: ScenarioPayload,
    match_reason: str,
    session_id: str | None,
    memories: list[Any],
) -> SimpleNamespace:
    """把 L2 候选应用到已有场景，必要时执行 merge。

    执行步骤：
    1. 记录目标场景 update 前状态。
    2. 如果候选携带 merge_scenario_ids，读取被吸收场景状态。
    3. 写 update 前 snapshot，保证可回滚。
    4. 更新主场景，并把被吸收场景的 L1 证据合并进来。
    5. 若是 merge，给被吸收场景写 before_merge snapshot 并标记 merged。
    6. 生成 action record，写出场景 projection。

    这里返回结果，不直接改主循环计数器，让主流程仍然显式表达
    built/updated/merged 的推进情况。
    """
    merged_ids = [scenario_id for scenario_id in (item.merge_scenario_ids or []) if scenario_id != existing.id]
    effective_action = "merge" if merged_ids else "update"
    target_before = _scenario_operation_state(existing)
    absorbed_scenario_states: list[dict[str, Any]] = []
    for scenario_id in merged_ids:
        merged_scenario = await get_scenario_by_id(session, scenario_id)
        if merged_scenario is not None:
            absorbed_scenario_states.append(_scenario_operation_state(merged_scenario))

    snapshot_path = write_scenario_snapshot(
        existing,
        reason="before_update",
        payload={
            "action": item.action,
            "new_title": item.title,
            "new_source_memory_ids": item.source_memory_ids,
            "merge_scenario_ids": item.merge_scenario_ids or [],
        },
    )
    action_record = _scenario_action_record(
        item,
        effective_action=effective_action,
        reason=match_reason,
        target_scenario_id=existing.id,
        absorbed_scenario_ids=merged_ids,
        target_before=target_before,
        absorbed_scenarios=absorbed_scenario_states,
        snapshot_path=str(snapshot_path),
    )

    absorbed_source_memory_ids = _merge_absorbed_source_ids(absorbed_scenario_states)
    updated = await update_scenario(
        session,
        existing,
        title=item.title,
        summary=item.summary,
        source_memory_ids=sorted(set(item.source_memory_ids + absorbed_source_memory_ids)),
        session_id=session_id,
        scenario_type=item.scenario_type,
    )

    if merged_ids:
        absorbed_snapshot_paths: list[str] = []
        for absorbed_state in absorbed_scenario_states:
            scenario_id = absorbed_state.get("scenario_id")
            if not isinstance(scenario_id, int):
                continue
            merged_scenario = await get_scenario_by_id(session, scenario_id)
            if merged_scenario is not None:
                absorbed_snapshot_path = write_scenario_snapshot(
                    merged_scenario,
                    reason="before_merge",
                    payload={
                        "merged_into_scenario_id": updated.id,
                        "merged_into_title": updated.title,
                        "source_memory_ids_before_merge": absorbed_state.get("source_memory_ids") or [],
                        "summary_before_merge": absorbed_state.get("summary") or "",
                    },
                )
                absorbed_snapshot_paths.append(str(absorbed_snapshot_path))
        if absorbed_snapshot_paths:
            action_record["absorbed_snapshot_paths"] = absorbed_snapshot_paths
        await mark_scenarios_merged(session, scenario_ids=merged_ids)

    target_after = _scenario_operation_state(updated)
    action_record["target_after"] = target_after
    action_record["combined_source_memory_ids_after_merge"] = sorted(
        set(_scenario_state_source_ids(target_after)) | set(action_record.get("absorbed_source_memory_ids") or [])
    )
    write_scenario_markdown_projection(updated, memories, operation_records=[action_record])
    return SimpleNamespace(updated=updated, action_record=action_record, merged_ids=merged_ids)


def _not_enough_memories_result(
    *,
    user_id: str,
    session_id: str | None,
    memories: list[Any],
    source_memory_ids: list[int],
    existing_scenarios: list[Any],
    scene_workspace: dict[str, Any],
    scene_hint_groups: list[dict[str, Any]],
    scene_hint_quality_summary: dict[str, Any],
    pre_build_governance: dict[str, Any],
) -> ScenarioBuildResult:
    """构造 L1 不足时的 L2 空推进结果。

    这段逻辑不参与 create/update/merge 决策，只负责把“为什么没推进”
    解释清楚。抽出来后，L2 主流程可以专注真正的场景演化步骤。
    """

    action_summary = _summarize_scenario_action_records([])
    l2_quality_summary = _build_l2_quality_summary(
        build_status="not_enough_memories",
        parsed_count=0,
        accepted_count=0,
        built_count=0,
        updated_count=0,
        merged_count=0,
        rejected_single_source_count=0,
        rejected_no_evidence_count=0,
        skipped_create_limit_count=0,
        skipped_non_create_count=0,
        action_summary=action_summary,
    )
    l2_evolution_summary = build_l2_evolution_summary(
        l2_quality_summary=l2_quality_summary,
        action_records=[],
        scene_hint_quality_summary=scene_hint_quality_summary,
        scene_workspace_summary=_summarize_scene_workspace_snapshot(scene_workspace),
        projection_written=bool(scene_workspace.get("scene_index_exists")),
    )
    l2_governance_summary = build_l2_governance_summary(
        pre_build_governance=pre_build_governance,
        action_summary=action_summary,
        l2_evolution_summary=l2_evolution_summary,
    )
    return ScenarioBuildResult(
        user_id=user_id,
        session_id=session_id,
        source_memory_count=len(memories),
        built_count=0,
        updated_count=0,
        status="not_enough_memories",
        source_memory_ids=source_memory_ids,
        quality_metrics={
            "source_memory_count": len(memories),
            "existing_scenario_count": len(existing_scenarios),
            "scene_workspace": _summarize_scene_workspace_snapshot(scene_workspace),
            "scene_hint_groups": scene_hint_groups,
            "scene_hint_quality_summary": scene_hint_quality_summary,
            "parsed_scenario_count": 0,
            "accepted_scenario_count": 0,
            "rejected_single_source_count": 0,
            "rejected_no_evidence_count": 0,
            "skipped_create_limit_count": 0,
            "skipped_non_create_count": 0,
            "scenario_action_records": [],
            "scenario_action_summary": action_summary,
            "l2_quality_summary": l2_quality_summary,
            "l2_evolution_summary": l2_evolution_summary,
            "l2_governance_summary": l2_governance_summary,
        },
    )


async def _finalize_l2_scenario_build_result(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    memories: list[Any],
    existing_scenarios: list[Any],
    source_memory_ids: list[int],
    parsed: list[ScenarioPayload],
    scene_workspace: dict[str, Any],
    scene_hint_groups: list[dict[str, Any]],
    scene_hint_quality_summary: dict[str, Any],
    pre_build_governance: dict[str, Any],
    built_count: int,
    updated_count: int,
    built_scenario_ids: list[int],
    updated_scenario_ids: list[int],
    merged_count: int,
    merged_scenario_ids: list[int],
    accepted_scenario_count: int,
    rejected_single_source_count: int,
    rejected_no_evidence_count: int,
    skipped_create_limit_count: int,
    skipped_non_create_count: int,
    action_records: list[dict[str, Any]],
    touched_scenarios: dict[int, Any],
) -> ScenarioBuildResult:
    """收尾 L2 构建结果：写投影、写 operation，并组装质量摘要。

    L2 主流程只决定每个候选应该 create/update/merge/reject；这些审计和投影
    工作集中在这里，避免主流程被“报告字段”冲散。
    """
    refreshed_scenarios = await list_scenarios_by_user(session, user_id=user_id, limit=MAX_ACTIVE_SCENARIOS)
    write_scenario_index_projection(user_id, refreshed_scenarios)
    await insert_scenario_operations(session, user_id=user_id, session_id=session_id, records=action_records)
    for scenario in touched_scenarios.values():
        await write_scenario_markdown_projection_with_history(session, scenario, memories)
    await write_scenario_index_projection_with_history(session, user_id=user_id, scenarios=refreshed_scenarios)
    await session.commit()

    build_status = _resolve_scenario_build_status(
        parsed_count=len(parsed),
        accepted_count=accepted_scenario_count,
        built_count=built_count,
        updated_count=updated_count,
        merged_count=merged_count,
        action_records=action_records,
    )
    action_summary = _summarize_scenario_action_records(action_records)
    l2_quality_summary = _build_l2_quality_summary(
        build_status=build_status,
        parsed_count=len(parsed),
        accepted_count=accepted_scenario_count,
        built_count=built_count,
        updated_count=updated_count,
        merged_count=merged_count,
        rejected_single_source_count=rejected_single_source_count,
        rejected_no_evidence_count=rejected_no_evidence_count,
        skipped_create_limit_count=skipped_create_limit_count,
        skipped_non_create_count=skipped_non_create_count,
        action_summary=action_summary,
    )
    scene_workspace_summary = _summarize_scene_workspace_snapshot(scene_workspace)
    l2_evolution_summary = build_l2_evolution_summary(
        l2_quality_summary=l2_quality_summary,
        action_records=action_records,
        scene_hint_quality_summary=scene_hint_quality_summary,
        scene_workspace_summary=scene_workspace_summary,
        projection_written=True,
    )
    l2_governance_summary = build_l2_governance_summary(
        pre_build_governance=pre_build_governance,
        action_summary=action_summary,
        l2_evolution_summary=l2_evolution_summary,
    )
    return ScenarioBuildResult(
        user_id=user_id,
        session_id=session_id,
        source_memory_count=len(memories),
        built_count=built_count,
        updated_count=updated_count,
        status=build_status,
        built_scenario_ids=built_scenario_ids,
        updated_scenario_ids=updated_scenario_ids,
        source_memory_ids=source_memory_ids,
        merged_count=merged_count,
        merged_scenario_ids=merged_scenario_ids,
        quality_metrics={
            "source_memory_count": len(memories),
            "existing_scenario_count": len(existing_scenarios),
            "scene_workspace": scene_workspace_summary,
            "scene_hint_groups": scene_hint_groups,
            "scene_hint_quality_summary": scene_hint_quality_summary,
            "parsed_scenario_count": len(parsed),
            "accepted_scenario_count": accepted_scenario_count,
            "built_count": built_count,
            "updated_count": updated_count,
            "merged_count": merged_count,
            "scenario_action_records": action_records,
            "scenario_action_summary": action_summary,
            "l2_quality_summary": l2_quality_summary,
            "l2_evolution_summary": l2_evolution_summary,
            "l2_governance_summary": l2_governance_summary,
            "build_status": build_status,
            "rejected_single_source_count": rejected_single_source_count,
            "rejected_no_evidence_count": rejected_no_evidence_count,
            "skipped_create_limit_count": skipped_create_limit_count,
            "skipped_non_create_count": skipped_non_create_count,
        },
    )


def _reject_l2_candidate_reason(item: ScenarioPayload, memories: list[Any]) -> str | None:
    """判断 L2 候选是否缺少长期场景证据；返回原因给 operation history 使用。"""
    if len(item.source_memory_ids) < 2:
        return "single_source_memory"
    if not _has_scene_evidence(item, memories):
        return "no_scene_evidence"
    return None


def _new_l2_candidate_apply_state() -> SimpleNamespace:
    """初始化 L2 候选应用过程的计数器，避免主流程散落一组平行变量。"""
    return SimpleNamespace(
        built_count=0,
        updated_count=0,
        built_scenario_ids=[],
        updated_scenario_ids=[],
        merged_count=0,
        merged_scenario_ids=[],
        rejected_single_source_count=0,
        rejected_no_evidence_count=0,
        skipped_create_limit_count=0,
        skipped_non_create_count=0,
        accepted_scenario_count=0,
        action_records=[],
        touched_scenarios={},
    )


def _record_l2_update_result(state: SimpleNamespace, update_result: SimpleNamespace) -> None:
    """记录 update/merge 的计数和 operation，说明本轮没有新建重复场景。"""
    if update_result.merged_ids:
        state.merged_count += len(update_result.merged_ids)
        state.merged_scenario_ids.extend(update_result.merged_ids)
    state.action_records.append(update_result.action_record)
    state.updated_count += 1
    state.updated_scenario_ids.append(update_result.updated.id)
    state.touched_scenarios[update_result.updated.id] = update_result.updated


def _record_l2_create_result(state: SimpleNamespace, created: Any, action_record: dict[str, Any]) -> None:
    """记录真正 create 的场景；只有无法 update/merge 时才会走到这里。"""
    state.built_count += 1
    state.built_scenario_ids.append(created.id)
    state.touched_scenarios[created.id] = created
    state.action_records.append(action_record)


async def _apply_l2_scenario_candidates(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    parsed: list[ScenarioPayload],
    memories: list[Any],
    existing_scenarios: list[Any],
    memory_by_id: dict[int, Any],
    pre_build_governance: dict[str, Any],
) -> SimpleNamespace:
    """应用 L2 候选，集中处理 create/update/merge 的系统治理。

    执行步骤：
    1. 拒绝没有足够 L1 证据的候选，避免 L2 退化成单条 L1 复述。
    2. 为候选寻找可承载的已有场景，优先 update / merge。
    3. 只有候选明确要求 create 且未超过 active 上限时才新建场景。
    4. 汇总 action records 和计数，交给 finalize 写 projection 和质量摘要。
    """
    state = _new_l2_candidate_apply_state()

    for item in parsed:
        rejected_reason = _reject_l2_candidate_reason(item, memories)
        if rejected_reason:
            # 没有足够 L1 证据的候选直接拒绝，避免 L2 退化成“单条记忆换个标题再说一遍”。
            if rejected_reason == "single_source_memory":
                state.rejected_single_source_count += 1
            else:
                state.rejected_no_evidence_count += 1
            state.action_records.append(_scenario_action_record(item, effective_action="rejected", reason=rejected_reason))
            continue
        state.accepted_scenario_count += 1

        existing, match_reason = await _resolve_existing_scenario_target(
            session,
            user_id=user_id,
            item=item,
            existing_scenarios=existing_scenarios,
            memory_by_id=memory_by_id,
            pre_build_governance=pre_build_governance,
        )
        if existing:
            # 一旦找到了可承载的已有场景，优先 update/merge，
            # 这比盲目 create 更符合 L2“长期主题块演化”的目标。
            update_result = await _update_existing_scenario_from_item(
                session,
                existing=existing,
                item=item,
                match_reason=match_reason,
                session_id=session_id,
                memories=memories,
            )
            _record_l2_update_result(state, update_result)
            continue

        if item.action != "create":
            # 模型说 update/merge，但系统侧没找到对应场景时，不自动新建，
            # 避免把一个“本应合并”的主题误落成新的重复场景。
            state.skipped_non_create_count += 1
            state.action_records.append(_scenario_action_record(item, effective_action="skipped", reason="non_create_without_existing_match"))
            continue
        if len(existing_scenarios) + state.built_count >= MAX_ACTIVE_SCENARIOS:
            # active 场景数量到上限后优先保守跳过，避免 L2 场景膨胀失控。
            state.skipped_create_limit_count += 1
            state.action_records.append(_scenario_action_record(item, effective_action="skipped", reason="active_scenario_limit"))
            continue

        created, action_record = await _create_scenario_from_item(
            session,
            user_id=user_id,
            session_id=session_id,
            item=item,
            memories=memories,
        )
        _record_l2_create_result(state, created, action_record)

    return state


# ---------------------------------------------------------------------------
# L2 主流程：读取 L1 -> 模型建议 -> 系统治理 -> 写场景/操作/投影
# ---------------------------------------------------------------------------


async def build_l2_scenarios_for_user(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None = None,
) -> ScenarioBuildResult:
    """从 L1 记忆渐进构建或更新 L2 场景。

    执行步骤：
    1. 读取本次可用 L1 和已有 active scenarios。
    2. 先做构建前治理，识别已经膨胀的相似场景。
    3. 调模型给出 create/update/merge 建议。
    4. 系统层再次拦截重复 create，优先转成 update/merge。
    5. 写入场景、operation history、snapshot 和 projection。
    6. 返回真实 create/update/merge 数量，供 pipeline 判断 checkpoint。
    """
    memories = await (list_memories(session, session_id=session_id, limit=20) if session_id else list_memories_by_user(session, user_id=user_id, limit=20))
    source_memory_ids = [memory.id for memory in memories if getattr(memory, "id", None) is not None]
    memory_by_id = {memory.id: memory for memory in memories if getattr(memory, "id", None) is not None}
    existing_scenarios = await list_scenarios_by_user(session, user_id=user_id, limit=MAX_ACTIVE_SCENARIOS)
    pre_build_governance = build_scenario_inflation_diagnostics(existing_scenarios)
    scene_hint_groups = build_scene_hint_group_snapshot(memories)
    scene_hint_quality_summary = build_scene_hint_quality_summary(scene_hint_groups, source_memory_count=len(memories))
    scene_workspace = read_scene_workspace_snapshot(user_id)
    if len(memories) < 2:
        # 少于两条 L1 时，不足以支撑“主题归并”，这里直接返回 no-op 结果，
        # 让上层知道 L2 这次没有业务推进，而不是误判成模型失败。
        return _not_enough_memories_result(
            user_id=user_id,
            session_id=session_id,
            memories=memories,
            source_memory_ids=source_memory_ids,
            existing_scenarios=existing_scenarios,
            scene_workspace=scene_workspace,
            scene_hint_groups=scene_hint_groups,
            scene_hint_quality_summary=scene_hint_quality_summary,
            pre_build_governance=pre_build_governance,
        )

    # 这里让模型先提出 create/update/merge 建议，但候选只是候选；
    # 真正是否创建、更新或合并，还要再经过系统治理。
    parsed = await _generate_l2_scenario_candidates(
        user_id=user_id,
        session_id=session_id,
        memories=memories,
        existing_scenarios=existing_scenarios,
        scene_workspace=scene_workspace,
    )

    # 系统治理层负责压制重复 create、处理 merge/update 目标解析和 active 数量上限。
    applied = await _apply_l2_scenario_candidates(
        session,
        user_id=user_id,
        session_id=session_id,
        parsed=parsed,
        memories=memories,
        existing_scenarios=existing_scenarios,
        memory_by_id=memory_by_id,
        pre_build_governance=pre_build_governance,
    )

    # finalize 阶段统一写 projection、质量摘要和返回值，
    # 让 worker / service / demo 看到的是同一份 L2 构建结论。
    return await _finalize_l2_scenario_build_result(
        session,
        user_id=user_id,
        session_id=session_id,
        memories=memories,
        existing_scenarios=existing_scenarios,
        source_memory_ids=source_memory_ids,
        parsed=parsed,
        scene_workspace=scene_workspace,
        scene_hint_groups=scene_hint_groups,
        scene_hint_quality_summary=scene_hint_quality_summary,
        pre_build_governance=pre_build_governance,
        built_count=applied.built_count,
        updated_count=applied.updated_count,
        built_scenario_ids=applied.built_scenario_ids,
        updated_scenario_ids=applied.updated_scenario_ids,
        merged_count=applied.merged_count,
        merged_scenario_ids=applied.merged_scenario_ids,
        accepted_scenario_count=applied.accepted_scenario_count,
        rejected_single_source_count=applied.rejected_single_source_count,
        rejected_no_evidence_count=applied.rejected_no_evidence_count,
        skipped_create_limit_count=applied.skipped_create_limit_count,
        skipped_non_create_count=applied.skipped_non_create_count,
        action_records=applied.action_records,
        touched_scenarios=applied.touched_scenarios,
    )
