"""短期上下文 offload：把大工具结果写成可下钻引用。

这一层对齐 TencentDB-Agent-Memory 的 short-term context offload 思路：
- 大 payload 不直接塞进长期记忆提取链
- 事件里只保留 result_ref / node_id / content_hash 等轻量索引
- 真实大内容写到 sandbox refs/*.md，必要时再人工或 recall 下钻查看

注意：这是接入层辅助能力，不是当前 memo 长期分层记忆主链。
"""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import get_settings

TASK_CONTEXT_OFFLOAD_THRESHOLD = 8000
DEFAULT_TOKEN_ENCODING = "cl100k_base"
L15_COMPACT_TOKEN_THRESHOLD = 4000
L15_COMPACT_REF_THRESHOLD = 3
L15_AUTO_RESUME_AFTER_SECONDS = 15 * 60


@lru_cache(maxsize=4)
def _get_token_encoder(encoding_name: str = DEFAULT_TOKEN_ENCODING) -> Any | None:
    """加载 tokenizer，失败时返回 None。

    TencentDB-Agent-Memory 的 offload 会记录 L3 token 节省。这里优先使用
    tiktoken 做更接近模型上下文的统计；如果本地环境没有 tiktoken 或编码加载失败，
    再退回原来的中文/英文启发式估算，保证短期 offload 不会因为计数器不可用而中断。
    """
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return None


def _estimate_tokens_heuristic(text: str) -> int:
    """无 tokenizer 时的保守估算：中文按字计，非中文约 4 字符/token。"""
    if not text:
        return 0
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    non_cjk_chars = max(0, len(text) - cjk_chars)
    return max(1, cjk_chars + (non_cjk_chars + 3) // 4)


def estimate_task_context_tokens(text: str) -> dict[str, Any]:
    """统计短期 offload 文本 token，并返回计数器来源。

    返回 dict 而不是只返回数字，是为了让 Demo/诊断包能解释“本次节省”是
    tokenizer 精算还是 fallback 粗估，避免把启发式估算误认为真实计费。
    """
    if not text:
        return {"tokens": 0, "estimator": "empty", "encoding": None, "is_exact": True}

    encoder = _get_token_encoder()
    if encoder is not None:
        try:
            return {
                "tokens": len(encoder.encode(text)),
                "estimator": "tiktoken",
                "encoding": DEFAULT_TOKEN_ENCODING,
                "is_exact": True,
            }
        except Exception:
            # 编码个别文本失败时，不影响 offload 主链，立刻退回启发式。
            pass

    return {
        "tokens": _estimate_tokens_heuristic(text),
        "estimator": "heuristic_cjk_char_plus_non_cjk_chars_div_4",
        "encoding": None,
        "is_exact": False,
    }


def _estimate_tokens(text: str) -> int:
    """兼容旧调用的 token 数入口。"""
    return int(estimate_task_context_tokens(text)["tokens"])


def _json_text(payload: dict[str, Any]) -> str:
    """把工具结果稳定序列化，方便计算哈希和落盘。"""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)


def _safe_node_id(value: str) -> str:
    """把 node_id 规整成适合文件名和 Mermaid 节点名的短字符串。"""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", value.strip())
    return cleaned.strip("_")[:96] or "node"


def _task_context_root(user_id: str, session_id: str) -> Path:
    """返回某个会话的短期上下文目录。"""
    root = Path(get_settings().TARGET_FILE_SANDBOX) / "task_context" / user_id / session_id
    root.mkdir(parents=True, exist_ok=True)
    (root / "refs").mkdir(parents=True, exist_ok=True)
    return root


def _load_graph(root: Path) -> dict[str, Any]:
    """读取已有任务图；没有时初始化一个空图。"""
    path = root / "task_graph.json"
    if not path.exists():
        return {"nodes": [], "edges": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"nodes": [], "edges": []}
    if not isinstance(payload, dict):
        return {"nodes": [], "edges": []}
    payload.setdefault("nodes", [])
    payload.setdefault("edges", [])
    return payload


def _write_mermaid_graph(root: Path, graph: dict[str, Any]) -> Path:
    """把 JSON 任务图同步写成 Mermaid，方便页面和诊断包直接预览。"""
    lines = ["flowchart TD"]
    for node in graph.get("nodes", []):
        node_id = _safe_node_id(str(node.get("node_id") or "node"))
        label = str(node.get("label") or node_id).replace('"', "'")
        lines.append(f'  {node_id}["{label}"]')
    for edge in graph.get("edges", []):
        source = _safe_node_id(str(edge.get("source") or ""))
        target = _safe_node_id(str(edge.get("target") or ""))
        if source and target:
            lines.append(f"  {source} --> {target}")
    path = root / "task_graph.mmd"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _append_task_event(root: Path, event: dict[str, Any]) -> Path:
    """追加短期上下文 JSONL 账本。

    refs/*.md 保存大正文，task_graph.mmd 保存结构图；JSONL 账本则负责按时间
    记录“哪次 offload 产生了哪个 node/ref/hash”。这对齐 Tencent 的
    short-term context offload：大内容可下钻，摘要账本可回放。
    """
    path = root / "task_events.jsonl"
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def _read_task_events(root: Path, *, limit: int = 20) -> list[dict[str, Any]]:
    """读取最近的短期上下文 JSONL 事件；坏行会被跳过。"""
    path = root / "task_events.jsonl"
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    for line in lines[-limit:]:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            events.append(payload)
    return events


def _upsert_graph_node(
    root: Path,
    *,
    node_id: str,
    parent_node_id: str | None,
    label: str,
    ref_path: Path,
    content_hash: str,
    event_type: str,
    actor: str,
) -> None:
    """更新会话级任务图，让大 payload 可以通过 node_id 下钻。"""
    graph = _load_graph(root)
    nodes = [node for node in graph.get("nodes", []) if node.get("node_id") != node_id]
    nodes.append(
        {
            "node_id": node_id,
            "label": label,
            "event_type": event_type,
            "actor": actor,
            "ref_path": str(ref_path),
            "content_hash": content_hash,
            "created_at": datetime.now().isoformat(),
        }
    )
    graph["nodes"] = nodes
    if parent_node_id:
        edge = {"source": parent_node_id, "target": node_id}
        edges = graph.get("edges", [])
        if edge not in edges:
            edges.append(edge)
        graph["edges"] = edges
    (root / "task_graph.json").write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_mermaid_graph(root, graph)


def maybe_offload_task_payload(
    *,
    user_id: str,
    session_id: str,
    event_type: str,
    actor: str,
    payload: dict[str, Any],
    parent_node_id: str | None = None,
    threshold: int = TASK_CONTEXT_OFFLOAD_THRESHOLD,
) -> dict[str, Any]:
    """必要时把大 payload 写入 sandbox，并返回事件可保存的轻量引用。

    如果 payload 不大，直接返回原 payload；如果超过阈值，则只返回
    result_ref/node_id/content_hash/preview，避免短期工具日志污染长期记忆层。
    """
    text = _json_text(payload)
    if len(text) <= threshold:
        # 小 payload 不值得走 refs/task_graph 这一整套短期 offload 流程，
        # 直接保留原结构，避免把简单工具结果过度复杂化。
        return payload

    original_token_usage = estimate_task_context_tokens(text)
    original_estimated_tokens = int(original_token_usage["tokens"])
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    node_id = _safe_node_id(f"{event_type}-{actor}-{content_hash[:12]}")
    root = _task_context_root(user_id, session_id)
    ref_path = root / "refs" / f"{node_id}.md"
    # 大 payload 先完整落到 refs/*.md，事件里只保留轻量引用。
    # 这样短期工具日志既能下钻，又不会直接污染 recall 和长期提取链。
    ref_path.write_text(
        "\n".join(
            [
                f"# {event_type}: {actor}",
                "",
                f"- node_id: {node_id}",
                f"- user_id: {user_id}",
                f"- session_id: {session_id}",
                f"- content_hash: {content_hash}",
                f"- original_length: {len(text)}",
                f"- original_estimated_tokens: {original_estimated_tokens}",
                f"- token_estimator: {original_token_usage['estimator']}",
                f"- token_encoding: {original_token_usage['encoding'] or ''}",
                f"- created_at: {datetime.now().isoformat()}",
                "",
                "## Payload",
                "",
                "```json",
                text,
                "```",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # task_graph 负责把多次 offload 串成 node/edge 结构，让后续可以按 node_id 导航。
    _upsert_graph_node(
        root,
        node_id=node_id,
        parent_node_id=parent_node_id,
        label=f"{event_type}:{actor}",
        ref_path=ref_path,
        content_hash=content_hash,
        event_type=event_type,
        actor=actor,
    )
    task_event_path = _append_task_event(
        root,
        {
            "event": "offload_payload",
            "node_id": node_id,
            "parent_node_id": parent_node_id,
            "event_type": event_type,
            "actor": actor,
            "ref_path": str(ref_path),
            "task_graph_ref": str(root / "task_graph.mmd"),
            "content_hash": content_hash,
            "original_length": len(text),
            "original_estimated_tokens": original_estimated_tokens,
            "token_estimator": original_token_usage["estimator"],
            "token_encoding": original_token_usage["encoding"],
            "token_estimator_is_exact": original_token_usage["is_exact"],
            "created_at": datetime.now().isoformat(),
        },
    )
    lightweight_ref_text = f"node_id={node_id} ref={ref_path}"
    injected_token_usage = estimate_task_context_tokens(lightweight_ref_text)
    injected_estimated_tokens = int(injected_token_usage["tokens"])
    # 返回值刻意只保留 preview/hash/ref/node_id 等摘要字段，
    # 让 capture 事件能解释“内容被 offload 了”，但不把大正文重新塞回上下文。
    return {
        "offloaded": True,
        "node_id": node_id,
        "result_ref": str(ref_path),
        "task_graph_ref": str(root / "task_graph.mmd"),
        "task_events_ref": str(task_event_path),
        "content_hash": content_hash,
        "original_length": len(text),
        "original_estimated_tokens": original_estimated_tokens,
        "injected_estimated_tokens": injected_estimated_tokens,
        "estimated_tokens_saved": max(0, original_estimated_tokens - injected_estimated_tokens),
        "token_estimator": original_token_usage["estimator"],
        "token_encoding": original_token_usage["encoding"],
        "token_estimator_is_exact": original_token_usage["is_exact"],
        "injected_token_estimator": injected_token_usage["estimator"],
        "payload_preview": text[:1000],
    }


def build_task_context_for_session(
    *,
    user_id: str,
    session_id: str,
    max_nodes: int = 5,
) -> tuple[str, list[dict[str, Any]]]:
    """读取短期任务图，生成可注入的轻量上下文。

    这里不会读取 refs/*.md 的大正文，只给模型 node_id、工具名、ref_path。
    如果模型需要证据，后续再通过 result_ref 下钻，避免把工具日志塞进长期上下文。
    """
    root = _task_context_root(user_id, session_id)
    graph = _load_graph(root)
    nodes = graph.get("nodes", [])
    if not nodes:
        return "", []

    # 这里只选最近若干节点，并且只返回 ref 路径和标签；
    # 大正文仍然留在 refs 文件中，需要时再 drill down。
    selected = nodes[-max_nodes:]
    lines = ["[相关短期任务上下文]"]
    for node in selected:
        lines.append(
            "- node_id={node_id} label={label} ref={ref_path}".format(
                node_id=node.get("node_id", ""),
                label=node.get("label", ""),
                ref_path=node.get("ref_path", ""),
            )
        )
    return "\n".join(lines), selected


def build_l15_boundary_decision(
    *,
    has_offload: bool,
    node_count: int,
    ref_count: int,
    task_event_count: int,
    total_original_tokens: int,
    latest_events: list[dict[str, Any]],
    latest_offload_age_seconds: int | None = None,
) -> dict[str, Any]:
    """判断短期上下文是否应停留在 L1.5 压缩层。

    TencentDB-Agent-Memory 的短期链路不是“工具结果一大就进长期记忆”，而是
    先把工具日志压成 refs + Mermaid + JSONL，再由 agent 按 node_id 下钻。
    这里给出一个可解释的边界判断：短期证据量大时，建议先使用任务图和 refs，
    不急着把这些工具细节沉淀进 L1/L2/L3。
    """
    if not has_offload:
        return {
            "stage": "idle",
            "should_delay_l1": False,
            "auto_extract_allowed": True,
            "should_inject_task_graph": False,
            "should_drilldown_before_l1": False,
            "resume_after_seconds": 0,
            "reasons": ["当前 session 没有短期 offload，暂不需要 L1.5 边界判断。"],
            "next_action": "继续正常 capture / recall；出现大工具结果后再进入短期 offload。",
        }

    latest_event_types = sorted(
        {
            str(event.get("event_type") or "unknown")
            for event in latest_events
            if isinstance(event, dict)
        }
    )
    reasons: list[str] = []
    if total_original_tokens >= L15_COMPACT_TOKEN_THRESHOLD:
        reasons.append(f"短期 refs 原始 token 量约 {total_original_tokens}，超过 L1.5 压缩阈值 {L15_COMPACT_TOKEN_THRESHOLD}。")
    if ref_count >= L15_COMPACT_REF_THRESHOLD:
        reasons.append(f"短期 refs 数量为 {ref_count}，超过 L1.5 refs 阈值 {L15_COMPACT_REF_THRESHOLD}。")
    if any(event_type in {"tool_result", "external_document"} for event_type in latest_event_types):
        reasons.append("最近 offload 来源包含 tool_result/external_document，默认先作为短期证据处理，避免污染长期记忆。")

    should_compact = bool(reasons)
    if should_compact:
        # 一旦短期证据量过大，默认先停留在 L1.5 压缩层：
        # 先看 task graph / refs，而不是急着把工具细节自动沉淀成长记忆。
        cooldown_elapsed = (
            latest_offload_age_seconds is not None
            and latest_offload_age_seconds >= L15_AUTO_RESUME_AFTER_SECONDS
        )
        if cooldown_elapsed:
            # 冷却期过后允许恢复自动 L1，但仍保留“建议先下钻证据”的提醒，
            # 避免把一次性大工具结果机械写成长记忆。
            return {
                "stage": "ready_for_l1_after_cooldown",
                "should_delay_l1": False,
                "auto_extract_allowed": True,
                "should_inject_task_graph": True,
                "should_drilldown_before_l1": True,
                "resume_after_seconds": 0,
                "latest_offload_age_seconds": latest_offload_age_seconds,
                "reasons": reasons
                + [
                    f"最近一次 offload 已超过 {L15_AUTO_RESUME_AFTER_SECONDS} 秒冷却期；允许下一轮自动 L1，但仍建议按 node_id 下钻核对证据。"
                ],
                "latest_event_types": latest_event_types,
                "next_action": "短期证据已过冷却期；可以恢复自动 L1，同时保留 task graph / node_id 作为证据下钻入口。",
            }
        return {
            "stage": "compact_short_term",
            "should_delay_l1": True,
            "auto_extract_allowed": False,
            "should_inject_task_graph": True,
            "should_drilldown_before_l1": True,
            "resume_after_seconds": max(
                0,
                L15_AUTO_RESUME_AFTER_SECONDS - int(latest_offload_age_seconds or 0),
            )
            if latest_offload_age_seconds is not None
            else L15_AUTO_RESUME_AFTER_SECONDS,
            "latest_offload_age_seconds": latest_offload_age_seconds,
            "reasons": reasons,
            "latest_event_types": latest_event_types,
            "next_action": "先注入 Mermaid/task graph 和 node_id；需要事实时按 node_id 下钻 refs，再决定是否人工或后续流程沉淀为 L1。",
        }

    # 有 offload 但规模还不大时，不阻断自动 L1；只是把 task graph 当作辅助短期线索保留。
    return {
        "stage": "ready_for_l1_review",
        "should_delay_l1": False,
        "auto_extract_allowed": True,
        "should_inject_task_graph": True,
        "should_drilldown_before_l1": False,
        "resume_after_seconds": 0,
        "latest_offload_age_seconds": latest_offload_age_seconds,
        "reasons": ["短期 offload 规模较小，可以在后续 L1 提取时作为辅助上下文观察。"],
        "latest_event_types": latest_event_types,
        "next_action": "保持 task graph 轻量注入；如果后续同主题反复出现，再由 L1 提取长期稳定信息。",
    }


def _latest_offload_age_seconds(task_events: list[dict[str, Any]]) -> int | None:
    """计算最近一次 offload 距现在多久，给 L1.5 恢复自动提取使用。"""
    created_at_values = [
        str(event.get("created_at"))
        for event in task_events
        if isinstance(event, dict) and event.get("created_at")
    ]
    if not created_at_values:
        return None
    try:
        latest = max(datetime.fromisoformat(value) for value in created_at_values)
    except ValueError:
        return None
    now = datetime.now(tz=latest.tzinfo) if latest.tzinfo is not None else datetime.now()
    return max(0, int((now - latest).total_seconds()))


def build_task_context_summary(*, user_id: str, session_id: str, max_nodes: int = 5) -> dict[str, Any]:
    """生成短期上下文 offload 的诊断摘要。

    refs/*.md 和 task_graph.mmd 是短期任务上下文的白盒投影。这个摘要不读取
    大 payload 正文，只统计节点、边、引用文件和最近节点，让 Demo/诊断包
    能快速判断：是否发生 offload、是否有图、是否可以通过 node_id 下钻。
    """
    root = _task_context_root(user_id, session_id)
    refs_root = root / "refs"
    graph = _load_graph(root)
    nodes = graph.get("nodes", []) if isinstance(graph.get("nodes"), list) else []
    edges = graph.get("edges", []) if isinstance(graph.get("edges"), list) else []
    ref_files = sorted(refs_root.glob("*.md"), key=lambda path: path.stat().st_mtime if path.exists() else 0, reverse=True)
    mermaid_path = root / "task_graph.mmd"
    task_events_path = root / "task_events.jsonl"
    task_events = _read_task_events(root, limit=max_nodes)
    all_task_events = _read_task_events(root, limit=10_000)
    total_original_chars = sum(int(event.get("original_length") or 0) for event in all_task_events)
    total_original_tokens = sum(int(event.get("original_estimated_tokens") or 0) for event in all_task_events)
    token_estimator_counts: dict[str, int] = {}
    exact_count = 0
    for event in all_task_events:
        estimator = str(event.get("token_estimator") or "legacy_unknown")
        token_estimator_counts[estimator] = token_estimator_counts.get(estimator, 0) + 1
        if event.get("token_estimator_is_exact") is True:
            exact_count += 1
    latest_nodes = nodes[-max_nodes:] if nodes else []
    drilldown_index: list[dict[str, Any]] = []
    for node in latest_nodes:
        ref_path = Path(str(node.get("ref_path") or ""))
        ref_preview = ""
        if ref_path.exists():
            # 只读少量预览，避免诊断面板把大工具结果重新塞回上下文。
            ref_preview = ref_path.read_text(encoding="utf-8", errors="ignore")[:1200]
        drilldown_index.append(
            {
                "node_id": node.get("node_id"),
                "label": node.get("label"),
                "ref_path": str(ref_path) if str(ref_path) else None,
                "ref_exists": ref_path.exists(),
                "content_hash": node.get("content_hash"),
                "event_type": node.get("event_type"),
                "actor": node.get("actor"),
                "ref_preview": ref_preview,
            }
        )
    mermaid_preview = mermaid_path.read_text(encoding="utf-8", errors="ignore")[:3000] if mermaid_path.exists() else ""
    has_offload = bool(nodes or ref_files)
    next_actions: list[str] = []
    if not has_offload:
        next_actions.append("当前 session 还没有短期上下文 offload；大工具结果或长 payload 捕获后才会出现 refs 和任务图。")
    if has_offload and not mermaid_path.exists():
        next_actions.append("已有 refs 或节点但缺少 task_graph.mmd；建议重建任务图投影。")
    if has_offload:
        next_actions.append("recall 只注入 node_id/ref_path；需要证据时再打开 result_ref 下钻，避免污染长期 L1/L2/L3。")
    l15_boundary = build_l15_boundary_decision(
        has_offload=has_offload,
        node_count=len(nodes),
        ref_count=len(ref_files),
        task_event_count=len(all_task_events),
        total_original_tokens=total_original_tokens,
        latest_events=task_events,
        latest_offload_age_seconds=_latest_offload_age_seconds(all_task_events),
    )
    next_actions.append(l15_boundary["next_action"])

    return {
        "has_offload": has_offload,
        "root": str(root),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "ref_count": len(ref_files),
        "task_event_count": len(all_task_events),
        "task_events_path": str(task_events_path) if task_events_path.exists() else None,
        "latest_task_events": task_events,
        "token_tracker": {
            "estimator": "mixed",
            "default_encoding": DEFAULT_TOKEN_ENCODING,
            "estimator_counts": dict(sorted(token_estimator_counts.items())),
            "exact_event_count": exact_count,
            "fallback_event_count": max(0, len(all_task_events) - exact_count),
            "total_original_chars": total_original_chars,
            "total_original_estimated_tokens": total_original_tokens,
            "latest_original_estimated_tokens": [event.get("original_estimated_tokens") for event in task_events],
            "latest_token_estimators": [event.get("token_estimator") or "legacy_unknown" for event in task_events],
            "note": "优先使用 tiktoken 统计；没有 tokenizer 或历史旧事件会退回启发式估算。",
        },
        "l15_boundary": l15_boundary,
        "has_mermaid_graph": mermaid_path.exists(),
        "mermaid_graph_path": str(mermaid_path) if mermaid_path.exists() else None,
        "mermaid_preview": mermaid_preview,
        "latest_nodes": latest_nodes,
        "drilldown_index": drilldown_index,
        "latest_refs": [str(path) for path in ref_files[:max_nodes]],
        "next_actions": next_actions,
    }


def drill_down_task_context_node(
    *,
    user_id: str,
    session_id: str,
    node_id: str,
    preview_chars: int = 6000,
) -> dict[str, Any]:
    """按 node_id 下钻短期 offload 证据。

    Tencent 的短期上下文不是把大工具日志塞进上下文，而是让模型看到轻量
    Mermaid / node_id；需要细节时再按 node_id 找到 refs/*.md。这个函数就是
    memo 的标准下钻口：返回节点元信息、引用文件状态、少量预览和任务图路径。
    """
    root = _task_context_root(user_id, session_id)
    graph = _load_graph(root)
    nodes = graph.get("nodes", []) if isinstance(graph.get("nodes"), list) else []
    matched_node = next((node for node in nodes if str(node.get("node_id") or "") == node_id), None)
    if not matched_node:
        return {
            "tool": "memo_drill_down_task_node",
            "found": False,
            "user_id": user_id,
            "session_id": session_id,
            "node_id": node_id,
            "reason": "node_id_not_found",
        }

    ref_path = Path(str(matched_node.get("ref_path") or ""))
    ref_exists = ref_path.exists() and ref_path.is_file()
    ref_preview = ""
    ref_size = None
    if ref_exists:
        ref_size = ref_path.stat().st_size
        # 只返回预览，完整 refs 文件仍保留在 sandbox，避免下钻接口把大 payload 重新注入。
        ref_preview = ref_path.read_text(encoding="utf-8", errors="ignore")[:preview_chars]

    mermaid_path = root / "task_graph.mmd"
    task_events_path = root / "task_events.jsonl"
    task_events = [
        event
        for event in _read_task_events(root, limit=10_000)
        if str(event.get("node_id") or "") == node_id
    ]

    return {
        "tool": "memo_drill_down_task_node",
        "found": True,
        "user_id": user_id,
        "session_id": session_id,
        "node": matched_node,
        "ref": {
            "path": str(ref_path) if str(ref_path) else None,
            "exists": ref_exists,
            "size": ref_size,
            "preview": ref_preview,
            "preview_chars": len(ref_preview),
        },
        "task_graph": {
            "json_path": str(root / "task_graph.json"),
            "mermaid_path": str(mermaid_path) if mermaid_path.exists() else None,
        },
        "task_events": {
            "path": str(task_events_path) if task_events_path.exists() else None,
            "matched": task_events,
        },
        "next_actions": [
            "如果 preview 不够，需要由宿主按 ref.path 打开完整 refs 文件。",
            "这个内容属于短期任务证据，默认不进入 L1/L2/L3 长期记忆沉淀。",
        ],
    }
