"""Scenario 运维入口：从 snapshot 回滚 L2 场景块。

L2 主链负责 create/update/merge 场景；回滚是人工治理动作，不应该放在
app.memo.scenario 的主流程里。这里只做 snapshot 校验、dry-run 预览和执行恢复。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.memo.scenario import MAX_ACTIVE_SCENARIOS
from app.memo.scenario import write_scenario_index_projection
from app.memo.scenario import write_scenario_index_projection_with_history
from app.memo.scenario import write_scenario_markdown_projection
from app.memo.scenario import write_scenario_markdown_projection_with_history
from app.memo.scenario import write_scenario_snapshot
from app.memo.storage import get_active_persona
from app.memo.storage import get_scenario_by_id
from app.memo.storage import insert_scenario_operations
from app.memo.storage import list_memories_by_user
from app.memo.storage import list_scenarios_by_user


def _load_scenario_snapshot(snapshot_path: str | Path) -> dict[str, Any]:
    """读取并校验 L2 scenario snapshot。"""

    path = Path(snapshot_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    before = payload.get("before")
    if not isinstance(before, dict):
        raise ValueError("scenario snapshot 缺少 before 字段，无法回滚。")
    if not before.get("id"):
        raise ValueError("scenario snapshot 缺少 before.id。")
    if not before.get("user_id"):
        raise ValueError("scenario snapshot 缺少 before.user_id。")
    if not before.get("title") or not before.get("summary"):
        raise ValueError("scenario snapshot 缺少 before.title / before.summary。")
    return payload


def _normalize_snapshot_memory_ids(value: Any) -> list[int]:
    """从 snapshot 中恢复 source_memory_ids，只保留合法整数 id。"""

    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, int)]


def _scenario_rollback_field_changes(scenario, before: dict[str, Any]) -> list[dict[str, Any]]:
    """生成 L2 回滚的字段级差异预览，供 CLI/Demo 在执行前展示。"""

    field_pairs = [
        ("title", getattr(scenario, "title", None), before.get("title")),
        ("summary", getattr(scenario, "summary", None), before.get("summary")),
        ("session_id", getattr(scenario, "session_id", None), before.get("session_id")),
        ("scenario_type", getattr(scenario, "scenario_type", None), before.get("scenario_type")),
        ("heat", getattr(scenario, "heat", None), before.get("heat")),
        ("evidence_count", getattr(scenario, "evidence_count", None), before.get("evidence_count")),
        ("status", getattr(scenario, "status", None), before.get("status")),
    ]
    changes: list[dict[str, Any]] = []
    for field, current_value, restored_value in field_pairs:
        if current_value != restored_value:
            changes.append({"field": field, "current": current_value, "restored": restored_value})
    current_source_ids = _normalize_snapshot_memory_ids(getattr(scenario, "source_memory_ids", None))
    restored_source_ids = _normalize_snapshot_memory_ids(before.get("source_memory_ids"))
    if current_source_ids != restored_source_ids:
        changes.append(
            {
                "field": "source_memory_ids",
                "current": current_source_ids,
                "restored": restored_source_ids,
                "removed": [item for item in current_source_ids if item not in restored_source_ids],
                "added": [item for item in restored_source_ids if item not in current_source_ids],
            }
        )
    return changes


def _build_scenario_rollback_preview(
    *,
    scenario,
    before: dict[str, Any],
    snapshot_path: str | Path,
    active_persona: Any | None,
) -> dict[str, Any]:
    """构造 L2 rollback 的风险和影响预览。"""

    scenario_id = int(before["id"])
    persona_source_ids = getattr(active_persona, "source_scenario_ids", None) if active_persona is not None else []
    if not isinstance(persona_source_ids, list):
        persona_source_ids = []
    referenced_by_persona = scenario_id in [
        int(item) for item in persona_source_ids if isinstance(item, int) or str(item).isdigit()
    ]
    return {
        "snapshot_path": str(snapshot_path),
        "field_changes": _scenario_rollback_field_changes(scenario, before),
        "will_update_mysql_row": True,
        "will_rewrite_projection_files": [
            "scenario_blocks/{user_id}/{scenario_id}-{title}.md",
            "scenario_blocks/{user_id}/scene_index.json",
        ],
        "will_mark_embedding_pending": True,
        "will_write_operation_ledger": True,
        "affected_persona": {
            "referenced_by_active_persona": referenced_by_persona,
            "active_persona_id": getattr(active_persona, "id", None) if active_persona is not None else None,
            "active_persona_version": getattr(active_persona, "version", None) if active_persona is not None else None,
            "recommend_refresh_persona": referenced_by_persona,
        },
        "risk_notes": [
            "回滚会恢复当前 scenario 行，而不是新建场景；执行前请确认不会误覆盖新证据。",
            "回滚后 scenario embedding_status 会变成 pending，需要 worker 或 reindex 同步 Milvus。",
            "如果 active persona 引用了该 scenario，建议回滚后刷新 persona 或检查 persona.md diff。",
        ],
    }


async def rollback_scenario_from_snapshot(
    session: AsyncSession,
    *,
    user_id: str,
    snapshot_path: str | Path,
    dry_run: bool = True,
) -> dict[str, object]:
    """从 L2 scenario snapshot 恢复当前场景块；默认 dry-run。"""

    snapshot = _load_scenario_snapshot(snapshot_path)
    before = snapshot["before"]
    snapshot_user_id = str(before["user_id"])
    if snapshot_user_id != user_id:
        raise ValueError(f"snapshot 属于 user_id={snapshot_user_id}，不能用于 user_id={user_id}。")

    scenario_id = int(before["id"])
    scenario = await get_scenario_by_id(session, scenario_id)
    if scenario is None:
        raise ValueError(f"scenario_id={scenario_id} 不存在，无法回滚。")
    if scenario.user_id != user_id:
        raise ValueError(f"scenario_id={scenario_id} 属于 user_id={scenario.user_id}，不能用于 user_id={user_id}。")

    active_persona = await get_active_persona(session, user_id=user_id)
    restored_source_memory_ids = _normalize_snapshot_memory_ids(before.get("source_memory_ids"))
    result: dict[str, object] = {
        "operation": "scenario_rollback",
        "dry_run": dry_run,
        "user_id": user_id,
        "snapshot_path": str(snapshot_path),
        "scenario_id": scenario_id,
        "current_session_id": scenario.session_id,
        "restored_session_id": before.get("session_id"),
        "current_title": scenario.title,
        "restored_title": before["title"],
        "current_source_memory_ids": scenario.source_memory_ids or [],
        "restored_source_memory_ids": restored_source_memory_ids,
        "rollback_preview": _build_scenario_rollback_preview(
            scenario=scenario,
            before=before,
            snapshot_path=snapshot_path,
            active_persona=active_persona,
        ),
    }
    if dry_run:
        # dry-run 阶段只预览字段差异、persona 影响和后续动作，不实际改写 scenario。
        result["next_action"] = "确认 snapshot 无误后追加 --execute；执行后 scenario embedding_status=pending，需要 worker 或 reindex 刷新向量。"
        return result

    # 真正回滚前先把“当前状态”再保存一份 snapshot，避免连续回滚时丢失最新现场。
    write_scenario_snapshot(
        scenario,
        reason="before_rollback",
        payload={
            "rollback_snapshot_path": str(snapshot_path),
            "rollback_to_scenario_id": scenario_id,
            "rollback_to_title": before["title"],
        },
    )
    # 回滚是“恢复当前这一行”的字段值，而不是新建第二个 scenario。
    # 这样 L2 主体标识保持稳定，但历史变化仍通过 snapshot 和 operation ledger 留痕。
    scenario.title = str(before["title"]).strip()
    scenario.summary = str(before["summary"]).strip()
    scenario.source_memory_ids = restored_source_memory_ids
    scenario.session_id = before.get("session_id")
    scenario.scenario_type = str(before.get("scenario_type") or "general")
    scenario.heat = int(before.get("heat") or 1)
    scenario.evidence_count = int(before.get("evidence_count") or len(set(restored_source_memory_ids)))
    scenario.status = str(before.get("status") or "active")
    scenario.embedding_status = "pending"
    scenario.last_touched_at = datetime.now()
    await session.flush()
    await session.refresh(scenario)

    source_memories = await list_memories_by_user(session, user_id=user_id, limit=50)
    refreshed_scenarios = await list_scenarios_by_user(session, user_id=user_id, limit=MAX_ACTIVE_SCENARIOS)
    rollback_record = {
        "model_action": "rollback",
        "effective_action": "rollback",
        "reason": "snapshot_restore",
        "target_scenario_id": scenario.id,
        "model_scenario_id": before.get("id"),
        "source_memory_ids": restored_source_memory_ids,
        "merge_scenario_ids": [],
        "absorbed_scenario_ids": [],
        "snapshot_path": str(snapshot_path),
    }
    # projection 和 operation ledger 都要同步刷新，否则页面看到的 Markdown / scene_index
    # 会和 MySQL 当前状态脱节。
    write_scenario_markdown_projection(scenario, source_memories, operation_records=[rollback_record])
    write_scenario_index_projection(user_id, refreshed_scenarios)
    await insert_scenario_operations(
        session,
        user_id=user_id,
        session_id=scenario.session_id,
        records=[rollback_record],
    )
    await write_scenario_markdown_projection_with_history(session, scenario, source_memories)
    await write_scenario_index_projection_with_history(session, user_id=user_id, scenarios=refreshed_scenarios)
    await session.commit()
    result.update(
        {
            "dry_run": False,
            "status": "done",
            "restored_scenario_id": scenario.id,
            "reindex_required": True,
            "next_action": "场景已回滚；保持 worker 运行或执行 reindex 让 Milvus scenario 向量同步。",
        }
    )
    return result
