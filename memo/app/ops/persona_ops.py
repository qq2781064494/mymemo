"""Persona 运维入口：状态检查、人工 review 和 snapshot 回滚。

这些能力不属于 memo L3 画像刷新主链，所以放在 app.ops：
- app.memo.persona 负责从 L2/L1 生成新的稳定 persona
- 本文件负责人工检查、接受/拒绝 high-drift 候选、从 snapshot 恢复

这样外部 agent 正常使用 memo 时只需要 MemoService；排障和治理时才碰 ops。
"""

from __future__ import annotations

import json
from datetime import UTC
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import desc
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.persona import Persona
from app.memo.persona import _persona_markdown_path
from app.memo.persona import _persona_snapshot_root
from app.memo.persona import _select_persona_source_scenarios
from app.memo.persona import build_persona_drift_metrics
from app.memo.persona import write_persona_markdown_projection
from app.memo.persona import write_persona_snapshot
from app.memo.storage import deactivate_active_personas
from app.memo.storage import get_active_persona
from app.memo.storage import insert_persona
from app.memo.storage import list_scenarios_by_user


def _persona_version_summary(persona) -> dict[str, Any]:
    """把 persona 版本压成 CLI/诊断友好的安全摘要。"""

    # 状态报告里只展示 preview，而不是完整 persona 文本，避免输出过长难读。
    return {
        "id": getattr(persona, "id", None),
        "version": getattr(persona, "version", None),
        "status": getattr(persona, "status", None),
        "embedding_status": getattr(persona, "embedding_status", None),
        "source_scenario_ids": getattr(persona, "source_scenario_ids", None) or [],
        "content_preview": str(getattr(persona, "content", "") or "")[:240],
        "created_at": getattr(persona, "created_at", None),
        "updated_at": getattr(persona, "updated_at", None),
    }


def build_persona_status_report(user_id: str, personas: list) -> dict[str, Any]:
    """生成 L3 Persona 只读健康报告。

    这是运维视角的报告，不刷新 persona、不写库，只回答当前 active 版本、
    上一版本、漂移信号和下一步动作。
    """

    sorted_personas = sorted(
        personas,
        key=lambda item: (getattr(item, "version", 0) or 0, getattr(item, "id", 0) or 0),
        reverse=True,
    )
    active = next((item for item in sorted_personas if getattr(item, "status", None) == "active"), None)
    if active is None:
        return {
            "operation": "persona_status",
            "user_id": user_id,
            "status": "no_active_persona",
            "active_persona": None,
            "previous_persona": None,
            "drift": None,
            "recent_versions": [_persona_version_summary(item) for item in sorted_personas[:5]],
            "projection_path": None,
            "next_action": "当前没有 active persona；先运行 refresh_persona，或检查 L2 scenario 是否已有稳定来源。",
        }

    previous = next((item for item in sorted_personas if getattr(item, "id", None) != getattr(active, "id", None)), None)
    drift = build_persona_drift_metrics(
        getattr(previous, "content", None) if previous is not None else None,
        str(getattr(active, "content", "") or ""),
    )
    if drift.get("needs_attention"):
        next_action = "Persona 漂移较大；建议先查看 fragment_diff 和 snapshot，再决定是否 persona-rollback。"
    elif previous is None:
        next_action = "这是首个 active persona；继续积累 L2 场景后再观察稳定性。"
    else:
        next_action = "Persona 当前稳定；后续可通过诊断面板持续观察漂移趋势。"

    return {
        "operation": "persona_status",
        "user_id": user_id,
        "status": "needs_review" if drift.get("needs_attention") else "stable",
        "active_persona": _persona_version_summary(active),
        "previous_persona": _persona_version_summary(previous) if previous is not None else None,
        "drift": drift,
        "recent_versions": [_persona_version_summary(item) for item in sorted_personas[:5]],
        "projection_path": str(_persona_markdown_path(user_id)),
        "next_action": next_action,
    }


async def inspect_persona_status(
    session: AsyncSession,
    *,
    user_id: str,
    limit: int = 5,
) -> dict[str, Any]:
    """从数据库读取最近 persona 版本并生成只读漂移报告。"""

    result = await session.execute(
        select(Persona)
        .where(Persona.user_id == user_id)
        .order_by(desc(Persona.version), desc(Persona.id))
        .limit(limit)
    )
    # 真正的稳定/漂移判断统一收敛到 build_persona_status_report，避免查询层夹带业务规则。
    return build_persona_status_report(user_id, list(result.scalars()))


def _load_persona_snapshot(snapshot_path: str | Path) -> dict[str, Any]:
    """读取并校验 persona snapshot。

    snapshot 是 L3 回滚的依据，但它不是新真源；回滚时仍会写入新的
    `personas` 版本，避免直接篡改历史行。
    """
    import json

    path = Path(snapshot_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    before = payload.get("before") if isinstance(payload, dict) else None
    if not isinstance(before, dict):
        raise ValueError("persona snapshot 缺少 before 字段，无法回滚。")
    if not str(before.get("user_id") or "").strip():
        raise ValueError("persona snapshot 缺少 before.user_id。")
    if not str(before.get("content") or "").strip():
        raise ValueError("persona snapshot 缺少 before.content。")
    return payload


def _load_persona_review_snapshot(snapshot_path: str | Path, *, user_id: str) -> dict[str, Any]:
    """读取 needs_review snapshot，并校验里面是否有待人工接受的候选画像。"""

    snapshot = _load_persona_snapshot(snapshot_path)
    before = snapshot["before"]
    snapshot_user_id = str(before["user_id"])
    if snapshot_user_id != user_id:
        raise ValueError(f"snapshot 属于 user_id={snapshot_user_id}，不能用于 user_id={user_id}。")
    payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
    if not payload.get("review_required"):
        raise ValueError("该 snapshot 不是 persona needs_review 快照，不能执行 review accept/reject。")
    proposed_content = str(payload.get("proposed_content") or "").strip()
    if not proposed_content:
        raise ValueError("persona review snapshot 缺少 proposed_content。")
    return snapshot


def _persona_review_status(snapshot: dict[str, Any]) -> str:
    """读取 review 处理状态；旧文件没有该字段时视为 pending。"""

    payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
    return str(payload.get("review_status") or "pending")


def _mark_persona_review_snapshot_decided(snapshot_path: str | Path, *, action: str, result: dict[str, Any]) -> None:
    """把 review snapshot 标记为已处理，避免页面继续显示成待确认。

    review 的真结果已经写入 MySQL 或审计事件；这里更新 JSON 只是为了让白盒投影
    和 Streamlit 面板能准确表达“这个候选已经处理过了”。
    """

    path = Path(snapshot_path)
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
    payload["review_status"] = "accepted" if action == "accept" else "rejected"
    payload["review_action"] = action
    payload["review_decided_at"] = datetime.now(UTC).isoformat()
    payload["review_result"] = {
        key: value
        for key, value in result.items()
        if key in {"operation", "status", "accepted_persona_id", "current_persona_id", "current_version", "next_version"}
    }
    snapshot["payload"] = payload
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")


async def accept_persona_review_from_snapshot(
    session: AsyncSession,
    *,
    user_id: str,
    snapshot_path: str | Path,
    dry_run: bool = True,
) -> dict[str, Any]:
    """接受 high-drift review 候选，把 proposed persona 写成新的 active 版本。"""

    snapshot = _load_persona_review_snapshot(snapshot_path, user_id=user_id)
    payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
    proposed_content = str(payload["proposed_content"]).strip()
    source_scenario_ids = [
        int(item)
        for item in payload.get("source_scenario_ids") or []
        if isinstance(item, int) or str(item).isdigit()
    ]
    current = await get_active_persona(session, user_id=user_id)
    next_version = 1 if current is None else current.version + 1
    preview = {
        "operation": "persona_review_accept",
        "dry_run": dry_run,
        "user_id": user_id,
        "snapshot_path": str(snapshot_path),
        "current_persona_id": getattr(current, "id", None),
        "current_version": getattr(current, "version", None),
        "next_version": next_version,
        "source_scenario_ids": source_scenario_ids,
        "proposed_content_preview": proposed_content[:240],
        "persona_drift": payload.get("persona_drift"),
        "reindex_required": not dry_run,
        "next_action": (
            "确认 proposed_content 和 drift 指标后追加 --execute；执行后需要 worker 或 reindex 刷新 persona 向量。"
            if dry_run
            else "已接受 review 并写入新的 active persona；保持 worker 运行或执行 memo reindex --doc-type persona。"
        ),
    }
    if dry_run:
        # dry-run 只返回将发生的版本切换和来源摘要，不改 active persona。
        return preview

    if current is not None:
        # 真正接受 review 前，先把当前 active persona 再做一份快照，
        # 避免“review 接受”本身把回滚链路截断。
        write_persona_snapshot(
            current,
            reason="before_accept_review",
            payload={
                "review_snapshot_path": str(snapshot_path),
                "accepted_proposed_version": next_version,
                "persona_drift": payload.get("persona_drift"),
            },
        )
    # accept 的语义不是覆盖旧行，而是停用当前 active，再写入一个新的 active 版本。
    await deactivate_active_personas(session, user_id=user_id)
    persona = await insert_persona(
        session,
        user_id=user_id,
        version=next_version,
        content=proposed_content,
        source_scenario_ids=source_scenario_ids,
    )
    await session.commit()
    scenarios = await list_scenarios_by_user(session, user_id=user_id, limit=20)
    write_persona_markdown_projection(persona, _select_persona_source_scenarios(scenarios))
    result = {
        **preview,
        "status": "done",
        "accepted_persona_id": persona.id,
    }
    _mark_persona_review_snapshot_decided(snapshot_path, action="accept", result=result)
    return result


def reject_persona_review_snapshot(
    *,
    user_id: str,
    snapshot_path: str | Path,
    dry_run: bool = True,
) -> dict[str, Any]:
    """拒绝 high-drift review 候选，不修改 active persona。"""

    snapshot = _load_persona_review_snapshot(snapshot_path, user_id=user_id)
    payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
    # reject 的语义就是“保持当前 active 不变”，因此不写新 persona 版本。
    result = {
        "operation": "persona_review_reject",
        "dry_run": dry_run,
        "user_id": user_id,
        "snapshot_path": str(snapshot_path),
        "status": "preview" if dry_run else "rejected",
        "proposed_content_preview": str(payload.get("proposed_content") or "")[:240],
        "persona_drift": payload.get("persona_drift"),
        "next_action": (
            "确认要拒绝该候选后追加 --execute；执行只写审计事件，不改 active persona。"
            if dry_run
            else "已拒绝该 persona review 候选；active persona 保持不变。"
        ),
    }
    if not dry_run:
        _mark_persona_review_snapshot_decided(snapshot_path, action="reject", result=result)
    return result


def list_persona_review_snapshots(*, user_id: str, limit: int = 20) -> dict[str, Any]:
    """列出待人工处理的 high-drift persona review 快照。"""

    root = _persona_snapshot_root(user_id)
    if not root.exists():
        return {
            "operation": "persona_review_list",
            "user_id": user_id,
            "limit": limit,
            "count": 0,
            "items": [],
            "errors": [],
            "next_action": "当前没有待处理 persona review。",
        }

    items: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    paths = sorted(
        [path for path in root.glob("*.json") if path.is_file()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for path in paths:
        if len(items) >= limit:
            break
        try:
            snapshot = _load_persona_review_snapshot(path, user_id=user_id)
        except ValueError:
            # 普通 snapshot 或不匹配 user 的文件不进入待处理 review 列表。
            continue
        except Exception as exc:  # pragma: no cover - 坏文件不应阻断列表
            errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        if _persona_review_status(snapshot) != "pending":
            continue
        before = snapshot["before"]
        payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
        items.append(
            {
                "snapshot_path": str(path),
                "created_at": snapshot.get("created_at"),
                "current_persona_id": before.get("id"),
                "current_version": before.get("version"),
                "proposed_version": payload.get("proposed_version"),
                "source_scenario_ids": payload.get("source_scenario_ids") or [],
                "persona_drift": payload.get("persona_drift") or {},
                "proposed_content_preview": str(payload.get("proposed_content") or "")[:240],
                "actions": {
                    "preview_accept": f"memo persona-review --user-id {user_id} --snapshot-path {path} --action accept",
                    "execute_accept": f"memo persona-review --user-id {user_id} --snapshot-path {path} --action accept --execute",
                    "preview_reject": f"memo persona-review --user-id {user_id} --snapshot-path {path} --action reject",
                    "execute_reject": f"memo persona-review --user-id {user_id} --snapshot-path {path} --action reject --execute",
                },
            }
        )

    return {
        "operation": "persona_review_list",
        "user_id": user_id,
        "limit": limit,
        "count": len(items),
        "items": items,
        "errors": errors,
        "next_action": "逐条检查 proposed_content_preview 和 persona_drift，再用 persona-review accept/reject 处理。",
    }


async def rollback_persona_from_snapshot(
    session: AsyncSession,
    *,
    user_id: str,
    snapshot_path: str | Path,
    dry_run: bool = True,
) -> dict[str, Any]:
    """从 persona snapshot 恢复一个新的 active persona 版本。"""

    snapshot = _load_persona_snapshot(snapshot_path)
    before = snapshot["before"]
    snapshot_user_id = str(before["user_id"])
    if snapshot_user_id != user_id:
        raise ValueError(f"snapshot 属于 user_id={snapshot_user_id}，不能用于 user_id={user_id}。")

    current = await get_active_persona(session, user_id=user_id)
    restored_source_scenario_ids = before.get("source_scenario_ids") or []
    next_version = 1 if current is None else current.version + 1
    preview = {
        "operation": "persona_rollback",
        "dry_run": dry_run,
        "user_id": user_id,
        "snapshot_path": str(snapshot_path),
        "snapshot_persona_id": before.get("id"),
        "snapshot_version": before.get("version"),
        "current_persona_id": getattr(current, "id", None),
        "current_version": getattr(current, "version", None),
        "next_version": next_version,
        "restored_source_scenario_ids": restored_source_scenario_ids,
        "restored_content_preview": str(before.get("content") or "")[:200],
        "reindex_required": not dry_run,
        "next_action": (
            "确认 snapshot 无误后追加 --execute；执行后 persona embedding_status=pending，需要 worker 或 reindex 刷新向量。"
            if dry_run
            else "已写入新的 active persona 版本；保持 worker 运行以刷新 persona 向量，或执行 memo reindex --doc-type persona。"
        ),
    }
    if dry_run:
        # rollback 预览只展示“将恢复成什么”，不直接改当前 active persona。
        return preview

    if current is not None:
        # 回滚前先保存当前 active，形成“回滚前 -> 回滚后”的完整审计链。
        write_persona_snapshot(
            current,
            reason="before_rollback",
            payload={
                "rollback_snapshot_path": str(snapshot_path),
                "rollback_to_persona_id": before.get("id"),
                "rollback_to_version": before.get("version"),
            },
        )
    # L3 回滚也采用“写新版本”的策略，而不是把旧行改回 active，
    # 这样 persona 历史版本链始终单调可追踪。
    await deactivate_active_personas(session, user_id=user_id)
    persona = await insert_persona(
        session,
        user_id=user_id,
        version=next_version,
        content=str(before["content"]),
        source_scenario_ids=list(restored_source_scenario_ids),
    )
    await session.commit()
    scenarios = await list_scenarios_by_user(session, user_id=user_id, limit=20)
    write_persona_markdown_projection(persona, _select_persona_source_scenarios(scenarios))
    return {
        **preview,
        "restored_persona_id": persona.id,
        "status": "done",
    }
