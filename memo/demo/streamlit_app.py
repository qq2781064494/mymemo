"""Streamlit 主页面：聊天、记忆观察面板、样例区都从这里进入。"""

from __future__ import annotations

import asyncio
import html
import hashlib
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import streamlit as st

# 让 `streamlit run demo/streamlit_app.py` 启动时也能稳定导入项目根目录下的 `app` 包。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings
from app.memo import MemoService
from app.ops.lifecycle import build_retention_policy_snapshot
from app.ops.service import MemoOpsService
from app.sandbox.manager import ensure_sandbox
from demo.auth import login_or_register
from demo.examples import MEMORY_TEST_QUESTION_GROUPS
from demo.debug_snapshot import build_debug_snapshot
from demo.debug_snapshot import list_chat_messages_for_session
from demo.debug_snapshot import list_sessions_for_user
from demo.langgraph_app import run_graph_turn_stream
from demo.state import build_default_ids
from demo.state import build_demo_turn_keys
from demo.state import new_chat_message
from demo.state import now_text
from demo.state import trace_to_dict
from scripts.export_diagnostic import export_diagnostic


def _ensure_page_state() -> None:
    """初始化页面级 session_state。"""
    # 这里集中初始化所有页面状态，避免不同 tab / helper 到处散落 setdefault 逻辑。
    st.session_state.setdefault("authenticated", False)
    st.session_state.setdefault("auth_user", "")
    st.session_state.setdefault("auth_message", "")
    if "session_id" not in st.session_state or "user_id" not in st.session_state:
        session_id, user_id = build_default_ids(st.session_state.auth_user or None)
        st.session_state.session_id = session_id
        st.session_state.user_id = user_id
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("latest_trace", {})
    st.session_state.setdefault("last_graph_state", {})
    st.session_state.setdefault("cleanup_preview", None)
    st.session_state.setdefault("reindex_preview", None)
    st.session_state.setdefault("reindex_result", None)
    st.session_state.setdefault("diagnostic_export", None)
    st.session_state.setdefault("archive_preview", None)
    st.session_state.setdefault("orphan_cleanup_preview", None)
    st.session_state.setdefault("drilldown_result", None)
    st.session_state.setdefault("pipeline_retry_result", None)
    st.session_state.setdefault("snapshot_rollback_result", None)
    st.session_state.setdefault("persona_review_result", None)


def _reset_conversation() -> None:
    """创建一组新的 session/user，并清空页面聊天历史。"""
    # reset 只重置当前前端会话，不会动数据库历史；老 session 仍可从侧边栏切回。
    session_id, user_id = build_default_ids(st.session_state.auth_user or None)
    st.session_state.session_id = session_id
    st.session_state.user_id = user_id
    st.session_state.messages = []
    st.session_state.latest_trace = {}
    st.session_state.last_graph_state = {}


def _save_uploaded_attachments(
    uploaded_files: list[Any], *, session_id: str, user_id: str
) -> list[dict[str, Any]]:
    """把上传附件写入 sandbox 并生成可回放的引用。

    Streamable HTTP Demo 当前不把附件传给 MCP 工具，但保留这个公共 helper
    兼容既有诊断/测试代码；后续开放附件工具时可以直接复用该契约。
    """
    if not uploaded_files:
        return []
    sandbox_root = ensure_sandbox() / "attachments" / user_id / session_id
    sandbox_root.mkdir(parents=True, exist_ok=True)
    refs: list[dict[str, Any]] = []
    for uploaded in uploaded_files:
        payload = uploaded.getvalue()
        attachment_id = f"att-{uuid4().hex}"
        target_path = sandbox_root / f"{attachment_id}-{uploaded.name}"
        target_path.write_bytes(payload)
        suffix = Path(uploaded.name).suffix.lower()
        mime_type = str(getattr(uploaded, "type", "") or "")
        refs.append(
            {
                "attachment_id": attachment_id,
                "source": "streamlit_upload",
                "user_id": user_id,
                "session_id": session_id,
                "file_name": uploaded.name,
                "file_ext": suffix,
                "mime_type": mime_type,
                "file_size": len(payload),
                "storage_path": str(target_path),
                "content_hash": hashlib.sha256(payload).hexdigest(),
                "attachment_type": "image" if mime_type.startswith("image/") else "document",
            }
        )
    return refs


def _load_session_messages(session_id: str) -> None:
    """从数据库回放某个 session 的历史消息。"""
    rows = list_chat_messages_for_session(session_id=session_id)
    st.session_state.messages = []
    for row in rows:
        attachment_refs = []
        if isinstance(row.get("content_json"), dict):
            attachment_refs = row["content_json"].get("attachment_refs") or []
        # 页面展示时把附件引用补成 markdown 附注，这样历史消息回放不会丢附件线索。
        rendered_content = f'{row["content"]}{_format_attachment_refs_markdown(attachment_refs)}'
        st.session_state.messages.append(new_chat_message(row["role"], rendered_content))


def _switch_session(session_id: str) -> None:
    """切换到已有会话，并同步页面聊天历史。"""
    st.session_state.session_id = session_id
    st.session_state.user_id = st.session_state.auth_user
    st.session_state.latest_trace = {}
    st.session_state.last_graph_state = {}
    _load_session_messages(session_id)


def _logout() -> None:
    """退出当前登录，并清空会话态。"""
    st.session_state.authenticated = False
    st.session_state.auth_user = ""
    st.session_state.auth_message = ""
    _reset_conversation()


def _render_login() -> None:
    """渲染最轻量登录页：不存在账号就注册。"""
    st.title("memo 登录")
    st.caption("输入账号和密码。账号不存在会自动注册；存在则校验密码。账号本身直接作为 user_id。")

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("账号")
        password = st.text_input("密码", type="password")
        submitted = st.form_submit_button("登录 / 注册")

    if submitted:
        result = login_or_register(username=username, password=password)
        st.session_state.auth_message = result.message
        if result.ok and result.username:
            st.session_state.authenticated = True
            st.session_state.auth_user = result.username
            st.session_state.user_id = result.username
            st.session_state.session_id, _ = build_default_ids(result.username)
            st.session_state.messages = []
            st.session_state.latest_trace = {}
            st.session_state.last_graph_state = {}
            st.rerun()

    if st.session_state.auth_message:
        if st.session_state.authenticated:
            st.success(st.session_state.auth_message)
        else:
            st.error(st.session_state.auth_message)


def _render_chat_history() -> None:
    """按 Streamlit 聊天消息组件回放历史对话。"""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def _format_attachment_refs_markdown(attachment_refs: list[dict[str, Any]] | None) -> str:
    """把附件真源引用整理成用户可读的消息附注。"""
    if not attachment_refs:
        return ""
    lines = ["", "附件："]
    for item in attachment_refs:
        file_name = str(item.get("file_name") or item.get("attachment_id") or "未命名附件")
        attachment_type = str(item.get("attachment_type") or "document")
        lines.append(f"- `{file_name}` ({attachment_type})")
    return "\n".join(lines)


def _render_projection_file_item(
    item: dict[str, Any],
    *,
    language: str,
    key_prefix: str,
) -> None:
    """统一渲染白盒投影文件：路径、下载入口和预览。

    投影文件不是新真源，只是 MySQL / sandbox 真源的可读镜像。下载按钮让
    demo 真正具备“打开可读投影”的入口，而不是只能看截断后的代码块。
    """
    path_text = str(item.get("path") or "")
    st.code(path_text)
    try:
        file_data = Path(path_text).read_text(encoding="utf-8")
    except OSError:
        file_data = str(item.get("preview") or "")
    st.download_button(
        "下载 / 打开这个投影文件",
        data=file_data,
        file_name=str(item.get("download_file_name") or item.get("name") or "projection.txt"),
        mime=str(item.get("download_mime") or "text/plain"),
        key=f"{key_prefix}-{path_text}",
    )
    st.code(str(item.get("preview") or ""), language=language)


def _render_session_list(sidebar: Any) -> None:
    """在侧边栏按 session_id 展示当前账号的历史对话。"""
    sidebar.header("历史会话")
    sessions = list_sessions_for_user(user_id=st.session_state.auth_user, limit=20)
    if not sessions:
        sidebar.caption("当前账号还没有历史会话。")
        return

    for index, session_item in enumerate(sessions):
        is_current = session_item["session_id"] == st.session_state.session_id
        label = session_item["session_id"] if not is_current else f"当前: {session_item['session_id']}"
        help_text = f'{session_item["updated_at"] or ""}\n{session_item["preview"]}'
        if sidebar.button(label, key=f"session-switch-{index}", help=help_text, use_container_width=True):
            _switch_session(session_item["session_id"])
            st.rerun()


def _run_cleanup(*, session_only: bool, dry_run: bool) -> dict[str, Any]:
    """调用 memo 生命周期清理接口；默认 dry-run 只统计影响范围。"""
    # 页面 helper 只负责从 session_state 提取 scope；真正的删除规则统一放在 MemoOpsService。
    return asyncio.run(
        MemoOpsService().cleanup_user_data(
            user_id=st.session_state.user_id,
            session_id=st.session_state.session_id if session_only else None,
            dry_run=dry_run,
        )
    )


def _run_reindex(*, session_only: bool, doc_type: str) -> str:
    """把当前用户/会话的向量检索副本重建任务送进队列。"""
    # 这里故意不直接碰 Milvus，而是统一走后台任务，避免页面请求阻塞或半途失败。
    return asyncio.run(
        MemoService().enqueue_reindex_vectors(
            doc_type=doc_type,
            user_id=st.session_state.user_id,
            session_id=st.session_state.session_id if session_only else None,
        )
    )


def _run_reindex_preview(*, session_only: bool, doc_type: str) -> dict[str, Any]:
    """预览当前范围内会被重建的向量副本，不入队、不修改 Milvus。"""
    return asyncio.run(
        MemoOpsService().preview_reindex_vectors(
            doc_type=doc_type,
            user_id=st.session_state.user_id,
            session_id=st.session_state.session_id if session_only else None,
        )
    )


def _run_archive_vectors(*, dry_run: bool) -> dict[str, Any]:
    """归档当前会话的热向量索引；只动 Milvus，不删除 MySQL 真源。"""
    # archive 是比 cleanup 更温和的操作：页面上单独给 helper，就是为了避免用户混淆。
    return asyncio.run(
        MemoOpsService().archive_session_vectors(
            user_id=st.session_state.user_id,
            session_id=st.session_state.session_id,
            dry_run=dry_run,
        )
    )


def _run_cleanup_orphans(*, session_only: bool, dry_run: bool) -> dict[str, Any]:
    """清理孤儿副本；只处理回不到真源的向量和文件，不删除 MySQL 真源。"""
    return asyncio.run(
        MemoOpsService().cleanup_orphan_artifacts(
            user_id=st.session_state.user_id,
            session_id=st.session_state.session_id if session_only else None,
            dry_run=dry_run,
        )
    )


def _run_pipeline_retry(*, stage: str, dry_run: bool) -> dict[str, Any]:
    """按 L1/L2/L3 阶段重试当前 session 的流水线。

    Demo 只负责触发用户选择的阶段；阶段别名、dry-run 和 RQ 入队都交给
    MemoOpsService，避免页面和核心服务各维护一套 pipeline 规则。
    """

    return asyncio.run(
        MemoOpsService().retry_pipeline_stage(
            user_id=st.session_state.user_id,
            session_id=st.session_state.session_id,
            stage=stage,
            dry_run=dry_run,
        )
    )


def _build_l2_evolution_cards(task_recovery_summary: dict[str, Any]) -> list[dict[str, Any]]:
    """把 L2 可演化状态整理成页面卡片。

    task_recovery_summary 里已经有完整 JSON；这里额外做一层“主功能卡片”，
    让用户不用展开 JSON 也能看到 L2 是否符合 Tencent 风格：是否 update/merge、
    是否有 snapshot、是否写了白盒投影、是否拦截重复 create。
    """

    latest = task_recovery_summary.get("latest_l2_quality") if isinstance(task_recovery_summary, dict) else None
    if not isinstance(latest, dict):
        return []
    # 这些卡片是从完整 JSON 摘出来的“高信号摘要”，让页面先给结论，再允许用户下钻明细。
    return [
        {
            "label": "L2 演化状态",
            "value": latest.get("evolution_status") or latest.get("quality_status") or "unknown",
            "help": latest.get("evolution_next_action") or latest.get("next_action") or "",
        },
        {
            "label": "L2 本轮动作",
            "value": latest.get("action_mix") or "create=0 update=0 merge=0 guard=0",
            "help": "create/update/merge 是真实写入动作；guard 表示系统拦截了同主题重复 create。",
        },
        {
            "label": "Tencent L2 Ready",
            "value": "是" if latest.get("tencent_l2_ready") else "否",
            "help": "是否同时具备可演化、可回滚、可投影的 L2 场景块信号。",
        },
        {
            "label": "Snapshot",
            "value": "ready" if latest.get("snapshot_ready") else "missing",
            "help": "update/merge 前是否保留旧场景快照。",
        },
        {
            "label": "Projection",
            "value": "written" if latest.get("projection_written") else "missing",
            "help": "是否已写 scenario_blocks / scene_index 白盒投影。",
        },
        {
            "label": "Governance",
            "value": latest.get("governance_status") or "unknown",
            "help": latest.get("governance_next_action") or "是否需要先 merge 旧场景，避免同主题重复 create。",
        },
    ]


def _build_l3_persona_cards(task_recovery_summary: dict[str, Any]) -> list[dict[str, Any]]:
    """把 L3 persona 是否真正从 L2 场景提炼整理成页面卡片。

    Tencent 主干不是“有 persona 文本就算完成”，而是要能确认 L3 是否来自
    稳定 L2 场景块、是否读到了 scene_blocks、是否因为漂移进入人工 review。
    """

    latest = task_recovery_summary.get("latest_l3_quality") if isinstance(task_recovery_summary, dict) else None
    if not isinstance(latest, dict):
        return []
    return [
        {
            "label": "L3 来源模式",
            "value": latest.get("source_mode") or "unknown",
            "help": latest.get("next_action") or "",
        },
        {
            "label": "L2 Primary",
            "value": "是" if latest.get("l3_uses_l2_primary") else "否",
            "help": "Persona 是否优先从 L2 场景块提炼；否表示可能退回 L1 兜底。",
        },
        {
            "label": "Scene Blocks",
            "value": f"{latest.get('selected_scenario_count') or 0}/{latest.get('scene_block_count') or 0}",
            "help": "本次真正参与 L3 的 L2 场景数 / persona refresh 可见的 scenario_blocks 数量。",
        },
        {
            "label": "L2 Evidence",
            "value": ",".join(str(item) for item in (latest.get("selected_scenario_ids") or [])[:3]) or "none",
            "help": "本次 L3 直接使用的 scenario id；可继续下钻到 L2 场景块和 source memory。",
        },
        {
            "label": "Drift",
            "value": latest.get("drift_level") or latest.get("quality_status") or "unknown",
            "help": "高漂移时应先 review，不直接覆盖 active persona。",
        },
        {
            "label": "Checkpoint",
            "value": "advanced" if latest.get("l3_checkpoint_advanced") else "skipped",
            "help": latest.get("checkpoint_skip_reason") or "本次 L3 checkpoint 是否推进。",
        },
    ]


def _render_metric_strip(cards: list[dict[str, Any]]) -> None:
    """渲染适合窄侧栏的指标条，避免 st.metric 多列挤压后只剩省略号。"""

    if not cards:
        return
    card_html = []
    for card in cards:
        label = html.escape(str(card.get("label") or ""))
        value = html.escape(str(card.get("value") or ""))
        help_text = html.escape(str(card.get("help") or ""))
        title_parts = [
            str(card.get("label") or ""),
            str(card.get("value") or ""),
            str(card.get("help") or ""),
        ]
        title = html.escape("：".join(part for part in title_parts if part))
        help_html = f'<div class="memo-metric-help">{help_text}</div>' if help_text else ""
        card_html.append(
            "\n".join(
                [
                    f'<div class="memo-metric-card" title="{title}">',
                    f'<div class="memo-metric-label">{label}</div>',
                    f'<div class="memo-metric-value">{value}</div>',
                    help_html,
                    "</div>",
                ]
            )
        )
    st.markdown(
        "\n".join(
            [
                "<style>",
                ".memo-metric-strip {",
                "display: flex;",
                "gap: 0.75rem;",
                "overflow-x: auto;",
                "padding: 0.1rem 0 0.7rem;",
                "margin-bottom: 0.35rem;",
                "scrollbar-gutter: stable;",
                "}",
                ".memo-metric-card {",
                "flex: 0 0 9.5rem;",
                "min-height: 5.5rem;",
                "border: 1px solid rgba(49, 51, 63, 0.16);",
                "border-radius: 0.5rem;",
                "padding: 0.65rem 0.75rem;",
                "background: rgba(250, 250, 252, 0.75);",
                "}",
                ".memo-metric-label {",
                "color: rgba(49, 51, 63, 0.72);",
                "font-size: 0.82rem;",
                "font-weight: 600;",
                "line-height: 1.25;",
                "margin-bottom: 0.35rem;",
                "overflow-wrap: anywhere;",
                "}",
                ".memo-metric-value {",
                "color: rgb(49, 51, 63);",
                "font-size: 1.25rem;",
                "font-weight: 700;",
                "line-height: 1.2;",
                "overflow-wrap: anywhere;",
                "word-break: break-word;",
                "}",
                ".memo-metric-help {",
                "color: rgba(49, 51, 63, 0.58);",
                "font-size: 0.74rem;",
                "line-height: 1.25;",
                "margin-top: 0.45rem;",
                "display: -webkit-box;",
                "-webkit-line-clamp: 2;",
                "-webkit-box-orient: vertical;",
                "overflow: hidden;",
                "}",
                "</style>",
                '<div class="memo-metric-strip">',
                "\n".join(card_html),
                "</div>",
            ]
        ),
        unsafe_allow_html=True,
    )


def _run_snapshot_rollback(*, kind: str, snapshot_path: str, dry_run: bool) -> dict[str, Any]:
    """从白盒 snapshot 执行 L2/L3 回滚。

    L2 scenario 和 L3 persona 的回滚语义不同，所以页面只做 kind 分发；
    真正恢复逻辑仍然放在 MemoOpsService，保持 Demo 是观察台而不是第二套内核。
    """

    service = MemoOpsService()
    if kind == "scenario":
        return asyncio.run(
            service.rollback_scenario(
                user_id=st.session_state.user_id,
                snapshot_path=snapshot_path,
                dry_run=dry_run,
                session_id=st.session_state.session_id,
            )
        )
    if kind == "persona":
        return asyncio.run(
            service.rollback_persona(
                user_id=st.session_state.user_id,
                snapshot_path=snapshot_path,
                dry_run=dry_run,
                session_id=st.session_state.session_id,
            )
        )
    return {
        "status": "failed",
        "error": f"未知 snapshot kind: {kind}",
        "next_action": "确认 snapshot 来自 scenario 或 persona 目录。",
    }


def _run_persona_review(*, snapshot_path: str, action: str, dry_run: bool) -> dict[str, Any]:
    """处理 high-drift persona review 候选。

    Demo 只负责把用户决策传给 MemoOpsService；真正的 accept/reject 语义仍然在
    ops facade 里，避免页面逻辑变成第二套 L3 状态机。
    """

    return asyncio.run(
        MemoOpsService().review_persona(
            user_id=st.session_state.user_id,
            session_id=st.session_state.session_id,
            snapshot_path=snapshot_path,
            action=action,
            dry_run=dry_run,
        )
    )


def _render_persona_review_controls(item: dict[str, Any], *, key_prefix: str) -> None:
    """渲染 high-drift persona 的人工确认按钮。

    Persona review 是“接受候选画像 / 拒绝候选画像”的治理动作，不是普通
    snapshot rollback。这里单独收成 helper，避免主面板和折叠详情里出现两套按钮逻辑。
    """

    st.warning("这是 high-drift persona review 候选。接受会写入新的 active persona；拒绝只写审计事件。")
    if item.get("review_drift_level"):
        st.caption(f"drift_level: {item['review_drift_level']}")
    if item.get("review_proposed_preview"):
        st.code(item["review_proposed_preview"], language="markdown")

    review_cols = st.columns(4)
    snapshot_path = str(item["path"])
    if review_cols[0].button("预览接受", key=f"{key_prefix}-accept-preview-{snapshot_path}"):
        st.session_state.persona_review_result = _run_persona_review(
            snapshot_path=snapshot_path,
            action="accept",
            dry_run=True,
        )
        st.rerun()
    if review_cols[1].button("执行接受", key=f"{key_prefix}-accept-execute-{snapshot_path}", type="primary"):
        st.session_state.persona_review_result = _run_persona_review(
            snapshot_path=snapshot_path,
            action="accept",
            dry_run=False,
        )
        st.rerun()
    if review_cols[2].button("预览拒绝", key=f"{key_prefix}-reject-preview-{snapshot_path}"):
        st.session_state.persona_review_result = _run_persona_review(
            snapshot_path=snapshot_path,
            action="reject",
            dry_run=True,
        )
        st.rerun()
    if review_cols[3].button("执行拒绝", key=f"{key_prefix}-reject-execute-{snapshot_path}"):
        st.session_state.persona_review_result = _run_persona_review(
            snapshot_path=snapshot_path,
            action="reject",
            dry_run=False,
        )
        st.rerun()
    result = st.session_state.get("persona_review_result")
    if isinstance(result, dict) and result.get("snapshot_path") == snapshot_path:
        st.markdown("##### 最近一次 Persona Review 结果")
        st.json(result)


def _run_diagnostic_export(*, session_only: bool) -> dict[str, str]:
    """导出当前账号/会话的诊断包，方便排查提取、召回、注入问题。"""
    settings = get_settings()
    session_part = st.session_state.session_id if session_only else "all-sessions"
    # 每次导出都写到独立目录，避免多次点击把不同时间点的诊断现场互相覆盖。
    output_dir = (
        Path(settings.TARGET_FILE_SANDBOX)
        / "diagnostics"
        / f"{st.session_state.user_id}-{session_part}-{uuid4().hex[:8]}"
    )
    archive_path = export_diagnostic(
        user_id=st.session_state.user_id,
        session_id=st.session_state.session_id if session_only else None,
        output_dir=output_dir,
        limit=500,
        make_archive=True,
    )
    return {
        "path": str(archive_path),
        "file_name": archive_path.name,
        "user_id": st.session_state.user_id,
        "session_id": st.session_state.session_id if session_only else "",
    }


def _run_drilldown(kind: str, item_id: str) -> dict[str, Any]:
    """按页面选择的类型执行精确下钻。

    这层只读 MySQL 真源和 memo 领域表，不修改数据。它的作用是让用户
    像 Tencent 的 node_id drill-down 一样，从页面上的 id 直接追到证据链。
    """
    service = MemoOpsService()
    user_id = st.session_state.user_id
    # event / attachment 既可能是整数 SQL id，也可能是公开 event_id / attachment_id，
    # 所以这里只做“像整数就转 int”的轻量归一化。
    normalized_id: int | str = int(item_id) if item_id.isdigit() else item_id

    async def _run() -> dict[str, Any]:
        # 分发只按 kind 选择 drill_down_*；真正的回源逻辑、权限和查询都在 ops facade。
        if kind == "memory":
            return await service.drill_down_memory(user_id=user_id, memory_id=int(normalized_id))
        if kind == "scenario":
            return await service.drill_down_scenario(user_id=user_id, scenario_id=int(normalized_id))
        if kind == "persona":
            return await service.drill_down_persona(user_id=user_id, persona_id=int(normalized_id))
        if kind == "event":
            return await service.drill_down_event(user_id=user_id, event_id=normalized_id)
        if kind == "attachment":
            return await service.drill_down_attachment(user_id=user_id, attachment_id=normalized_id)
        return {"error": f"未知下钻类型: {kind}", "item_id": item_id}

    return asyncio.run(_run())


def _set_drilldown_result(kind: str, item_id: int | str) -> None:
    """执行下钻并保存到 session_state，供页面统一展示。"""
    try:
        st.session_state.drilldown_result = _run_drilldown(kind, str(item_id))
    except Exception as exc:
        # 页面层捕获异常并结构化展示，避免一次下钻失败把整个 Demo 刷成错误页。
        st.session_state.drilldown_result = {"tool": f"memo_drill_down_{kind}", "found": False, "error": str(exc)}


def _extract_id(item: Any, *field_names: str) -> int | str | None:
    """从 dict 或对象里尽量取出一个可下钻 id。"""
    for field_name in field_names:
        if isinstance(item, dict):
            value = item.get(field_name)
        else:
            value = getattr(item, field_name, None)
        if value not in (None, ""):
            return value
    return None


def _unique_ids(values: list[int | str | None]) -> list[int | str]:
    """保持顺序去重，并丢掉空 id。"""
    seen: set[str] = set()
    ids: list[int | str] = []
    for value in values:
        if value in (None, ""):
            continue
        key = str(value)
        if key in seen:
            continue
        seen.add(key)
        ids.append(value)
    return ids


def _collect_drilldown_ids(trace: dict[str, Any], graph_state: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, list[int | str]]:
    """从本轮 trace、state 和数据库快照里收集可点击下钻 id。

    自动收集只是为了减少手输：真正的回源仍然走 MemoOpsService 的 drill_down_*。
    """
    selected_memories = trace.get("selected_memories") or []
    selected_summaries = trace.get("selected_summaries") or []
    selected_conversations = trace.get("selected_conversations") or []
    vector_hits = trace.get("vector_hits") or []

    # id 来源故意做多路合并：trace 里的本轮命中、graph_state 里的已注入对象、数据库快照
    # 里的当前实体都算候选，尽量减少用户手工复制 id。
    memory_ids = [_extract_id(item, "id", "memory_id") for item in selected_memories]
    memory_ids.extend(_extract_id(item, "id", "memory_id") for item in graph_state.get("recalled_memories", []) or [])
    memory_ids.extend(item.get("id") for item in snapshot.get("memories", []) or [])

    scenario_ids = [_extract_id(item, "id", "scenario_id") for item in graph_state.get("recalled_scenarios", []) or []]
    scenario_ids.extend(item.get("id") for item in snapshot.get("scenarios", []) or [])

    persona_ids = [_extract_id(graph_state.get("recalled_persona"), "id", "persona_id")]
    persona = snapshot.get("persona") or {}
    persona_ids.append(persona.get("id") if isinstance(persona, dict) else None)

    event_ids = [_extract_id(item, "event_id", "event_sql_id") for item in selected_summaries]
    event_ids.extend(_extract_id(item, "event_id", "event_sql_id") for item in selected_conversations)
    event_ids.extend(
        hit.get("sql_id")
        for hit in vector_hits
        if isinstance(hit, dict) and hit.get("doc_type") in {"conversation_chunk", "conversation_summary"}
    )
    event_ids.extend(item.get("id") for item in snapshot.get("events", []) or [])

    attachment_ids: list[int | str | None] = []
    for conversation in selected_conversations:
        for attachment in conversation.get("attachment_refs", []) if isinstance(conversation, dict) else []:
            attachment_ids.append(attachment.get("attachment_id") or attachment.get("id"))
    attachment_ids.extend(item.get("attachment_id") or item.get("id") for item in snapshot.get("attachments", []) or [])

    return {
        "memory": _unique_ids(memory_ids),
        "scenario": _unique_ids(scenario_ids),
        "persona": _unique_ids(persona_ids),
        "event": _unique_ids(event_ids),
        "attachment": _unique_ids(attachment_ids),
    }


def _render_drilldown_quick_buttons(kind: str, ids: list[int | str]) -> None:
    """渲染某类对象的快捷下钻按钮，最多展示 8 个，避免页面太挤。"""
    if not ids:
        st.caption("暂无可自动下钻的 id。")
        return
    # 快捷按钮只展示前 8 个，避免一次 recall 命中过多对象时把面板挤爆。
    cols = st.columns(4)
    for index, item_id in enumerate(ids[:8]):
        with cols[index % 4]:
            if st.button(f"{kind}:{item_id}", key=f"drilldown-{kind}-{item_id}-{index}"):
                _set_drilldown_result(kind, item_id)
                st.rerun()


def _render_drilldown_panel(trace: dict[str, Any], graph_state: dict[str, Any], snapshot: dict[str, Any]) -> None:
    """展示手动和快捷两种精确下钻入口。"""
    st.subheader("精确下钻")
    st.caption("先看 persona/scenario/memory 等高层上下文；需要证据时，再按 id 回到 L0 event 或附件真源。")

    drilldown_ids = _collect_drilldown_ids(trace, graph_state, snapshot)
    st.markdown("#### 本轮可点击 id")
    for kind, label in [
        ("memory", "L1 Memory"),
        ("scenario", "L2 Scenario"),
        ("persona", "L3 Persona"),
        ("event", "L0 Event"),
        ("attachment", "Attachment"),
    ]:
        with st.expander(label, expanded=kind in {"memory", "event"}):
            _render_drilldown_quick_buttons(kind, drilldown_ids[kind])

    st.markdown("#### 手动下钻")
    kind = st.selectbox(
        "下钻类型",
        options=["memory", "scenario", "persona", "event", "attachment"],
        format_func=lambda value: {
            "memory": "L1 memory",
            "scenario": "L2 scenario",
            "persona": "L3 persona",
            "event": "L0 event",
            "attachment": "Attachment",
        }[value],
    )
    item_id = st.text_input("输入 id", placeholder="例如 memory_id=12，event_id=evt-xxx 或 attachment_id=att-xxx")
    if st.button("执行下钻", disabled=not item_id.strip()):
        _set_drilldown_result(kind, item_id.strip())
        st.rerun()

    st.markdown("#### 下钻结果")
    result = st.session_state.drilldown_result
    if result:
        st.json(result)
    else:
        st.info("还没有下钻结果。可以点击上面的 id，或手动输入 id。")


def _render_lifecycle_controls(sidebar: Any) -> None:
    """侧边栏高级维护区。

    用户当前关注的是 TencentDB-Agent-Memory 的主干能力：L0/L1/L2/L3、
    分层 recall、pipeline checkpoint 和白盒投影。清理、归档、诊断包属于
    运维支撑能力，功能保留但默认收起，避免 demo 主线被小功能带偏。
    """
    sidebar.header("高级维护")
    show_advanced = sidebar.checkbox("显示清理 / 重建 / 诊断等外围维护功能", value=False)
    if not show_advanced:
        sidebar.caption("默认隐藏外围功能；主界面优先观察 L0/L1/L2/L3、Recall、Pipeline 和白盒投影。")
        return

    with sidebar.expander("当前保留 / 归档策略", expanded=False):
        sidebar.json(build_retention_policy_snapshot())

    session_only = sidebar.checkbox("只清理当前会话", value=True)
    if sidebar.button("预览清理范围"):
        st.session_state.cleanup_preview = _run_cleanup(session_only=session_only, dry_run=True)
    if st.session_state.cleanup_preview:
        sidebar.json(st.session_state.cleanup_preview)

    confirm = sidebar.checkbox("我确认要执行删除", value=False)
    if sidebar.button("执行清理", disabled=not confirm):
        result = _run_cleanup(session_only=session_only, dry_run=False)
        st.session_state.cleanup_preview = result
        # session 级清理后保留登录态但重置当前会话；user 级清理则直接退出，避免页面继续
        # 挂着已经被删掉的 user/session。
        if session_only:
            _reset_conversation()
        else:
            _logout()
        sidebar.success("清理完成。")
        st.rerun()

    sidebar.divider()
    sidebar.caption("重建索引只会重写 Milvus 检索副本，不会修改 MySQL 真源。")
    reindex_session_only = sidebar.checkbox("只重建当前会话索引", value=True)
    reindex_doc_type = sidebar.selectbox(
        "重建类型",
        options=[
            "all",
            "conversation_chunk",
            "conversation_summary",
            "memory",
            "scenario",
            "persona",
        ],
        index=0,
    )
    if sidebar.button("预览重建范围"):
        st.session_state.reindex_preview = _run_reindex_preview(
            session_only=reindex_session_only,
            doc_type=reindex_doc_type,
        )
    if st.session_state.reindex_preview:
        sidebar.json(st.session_state.reindex_preview)
    if sidebar.button("重建当前索引"):
        job_id = _run_reindex(session_only=reindex_session_only, doc_type=reindex_doc_type)
        st.session_state.reindex_result = {
            "job_id": job_id,
            "doc_type": reindex_doc_type,
            "user_id": st.session_state.user_id,
            "session_id": st.session_state.session_id if reindex_session_only else None,
        }
    if st.session_state.reindex_result:
        sidebar.json(st.session_state.reindex_result)

    sidebar.divider()
    sidebar.caption("归档当前会话只移除热向量索引，MySQL 真源仍保留，可用重建索引恢复。")
    if sidebar.button("预览当前会话归档"):
        st.session_state.archive_preview = _run_archive_vectors(dry_run=True)
    if st.session_state.archive_preview:
        sidebar.json(st.session_state.archive_preview)
    archive_confirm = sidebar.checkbox("我确认要归档当前会话索引", value=False)
    if sidebar.button("执行当前会话归档", disabled=not archive_confirm):
        st.session_state.archive_preview = _run_archive_vectors(dry_run=False)
        sidebar.success("当前会话向量索引已归档。")

    sidebar.divider()
    sidebar.caption("孤儿清理只处理回不到真源的向量/附件/投影，不删除 MySQL 真源。")
    orphan_session_only = sidebar.checkbox("只检查当前会话孤儿副本", value=True)
    if sidebar.button("预览孤儿副本清理"):
        st.session_state.orphan_cleanup_preview = _run_cleanup_orphans(session_only=orphan_session_only, dry_run=True)
    if st.session_state.orphan_cleanup_preview:
        sidebar.json(st.session_state.orphan_cleanup_preview)
    orphan_confirm = sidebar.checkbox("我确认要清理孤儿副本", value=False)
    if sidebar.button("执行孤儿副本清理", disabled=not orphan_confirm):
        st.session_state.orphan_cleanup_preview = _run_cleanup_orphans(session_only=orphan_session_only, dry_run=False)
        sidebar.success("孤儿副本清理完成。")

    sidebar.divider()
    sidebar.caption("诊断包会导出 L0-L3、任务、checkpoint 和白盒投影，并做基础脱敏。")
    export_session_only = sidebar.checkbox("只导出当前会话诊断", value=True)
    if sidebar.button("导出当前诊断包"):
        st.session_state.diagnostic_export = _run_diagnostic_export(session_only=export_session_only)
    if st.session_state.diagnostic_export:
        export_info = st.session_state.diagnostic_export
        export_path = Path(export_info["path"])
        sidebar.json(export_info)
        if export_path.exists():
            sidebar.download_button(
                "下载诊断包",
                data=export_path.read_bytes(),
                file_name=export_info["file_name"],
                mime="application/gzip",
            )


def _run_single_turn(
    prompt: str,
    *,
    render_container: Any | None = None,
) -> None:
    """通过 Streamable HTTP MCP 执行一轮真实 LangGraph 对话，并实时显示 token。"""
    rendered_user_content = prompt
    # Demo 是 memo 的外部 Agent：每次 UI 提交都由它生成完整业务 key，
    # 而不是让 memo 替它定义 request/turn/run/event 的业务语义。
    turn_keys = build_demo_turn_keys(st.session_state.session_id)
    # 先把用户消息写进前端聊天历史，再启动真实 LangGraph 流程，保证 UI 与事件流顺序一致。
    st.session_state.messages.append(new_chat_message("user", rendered_user_content))
    container = render_container or st
    with container.chat_message("user"):
        container.markdown(rendered_user_content)

    with container.chat_message("assistant"):
        placeholder = container.empty()
        streamed_text = ""

        def on_token(token: str) -> None:
            nonlocal streamed_text
            streamed_text += token
            placeholder.markdown(streamed_text)

        # run_graph_turn_stream 会同时完成 recall、agent、capture、extract enqueue；
        # 页面这里只负责把 token 和最终 trace 显示出来。
        final_state, trace = asyncio.run(
            run_graph_turn_stream(
                session_id=st.session_state.session_id,
                user_id=st.session_state.user_id,
                user_input=prompt,
                request_id=turn_keys.request_id,
                turn_id=turn_keys.turn_id,
                run_id=turn_keys.run_id,
                user_event_id=turn_keys.user_event_id,
                user_dedupe_key=turn_keys.user_dedupe_key,
                assistant_event_id=turn_keys.assistant_event_id,
                assistant_dedupe_key=turn_keys.assistant_dedupe_key,
                error_event_id=turn_keys.error_event_id,
                error_dedupe_key=turn_keys.error_dedupe_key,
                on_token=on_token,
            )
        )
        # 有些模型/网关可能流式阶段正常、最终 state 却给空字符串；
        # 页面展示时用 or 兜底，避免空字符串把已经收到的 token 覆盖掉。
        assistant_output = final_state.get("assistant_output") or streamed_text or "（模型没有返回可展示内容，请检查模型路由或网关返回格式。）"
        placeholder.markdown(assistant_output)

    # 最终以 LangGraph 返回的 assistant_output 为准；如果流式中断，再退回已收到的 token。
    st.session_state.messages.append(new_chat_message("assistant", assistant_output))
    st.session_state.latest_trace = trace_to_dict(trace)
    st.session_state.last_graph_state = final_state


def _render_observability(snapshot: dict[str, Any]) -> None:
    """渲染右侧全链路调试面板。"""
    trace = st.session_state.latest_trace or {}
    graph_state = st.session_state.last_graph_state or {}

    # 面板顺序按“状态总览 -> recall -> 最终注入 -> drill-down -> 投影/任务/DB”组织，
    # 让用户先看高层结论，再逐步下钻证据。
    tab_state, tab_recall, tab_input, tab_drilldown, tab_projection, tab_events, tab_tasks, tab_pipeline, tab_db = st.tabs(
        ["LangGraph 状态", "召回命中", "最终注入", "精确下钻", "白盒投影", "Capture Events", "后台任务", "流水线状态", "数据库快照"]
    )

    with tab_state:
        st.caption(f"最后刷新时间：{now_text()}")
        st.subheader("memo 调用通道")
        st.json(
            {
                "mode": "mcp",
                "mcp_tool_names": trace.get("mcp_tool_names", []),
                "mcp_calls": trace.get("mcp_calls", []),
            }
        )
        st.json(graph_state or {"hint": "发送消息后这里会显示本轮 LangGraph 状态。"})
        st.subheader("当前模型路由")
        st.json(snapshot["model_routes"])
        st.subheader("当前 Recall 策略")
        st.json(snapshot.get("recall_config", {}))
        st.subheader("本次长文本摘要预算")
        budget = snapshot["long_text_summary_budget"]
        st.json(
            {
                "当前模型": budget["model"],
                "provider": budget["provider"],
                "当前模型上下文上限": budget["context_window"],
                "输出保留": budget["output_window"],
                "本轮最大输入字符预算": budget["max_input_chars"],
                "本轮 carry 大小": budget["carry_chars"],
                "本轮 raw chunk 大小": budget["raw_chunk_chars"],
            }
        )

    with tab_recall:
        st.subheader("本轮 Recall 决策")
        st.json(
            {
                "recall_route": graph_state.get("recall_route", ""),
                "recall_quality": graph_state.get("recall_quality", ""),
                "used_fallback": graph_state.get("used_fallback", False),
                "covered_topics": graph_state.get("covered_topics", []),
                "dropped_memory_ids": graph_state.get("dropped_memory_ids", []),
                "dropped_summary_event_ids": graph_state.get("dropped_summary_event_ids", []),
                "dropped_raw_chunk_keys": graph_state.get("dropped_raw_chunk_keys", []),
                "drop_reasons": graph_state.get("drop_reasons", {}),
                "decision_summary": graph_state.get("recall_decision_summary", {}),
                "layer_policy_summary": graph_state.get("layer_policy_summary", {}),
                "context_budget_summary": trace.get("context_budget_summary", {}),
            }
        )
        st.subheader("Milvus 命中的向量元信息")
        st.json(trace.get("vector_hits", []))
        st.subheader("摘要命中")
        st.json(trace.get("summary_vector_hits", []))
        st.subheader("原文证据命中")
        st.json(trace.get("raw_vector_hits", []))
        st.subheader("关键词召回命中")
        st.json(trace.get("keyword_hits", []))
        st.subheader("RRF 融合命中")
        st.json(trace.get("fused_hits", []))
        st.subheader("Recall Trace 文件")
        st.code(trace.get("recall_trace_path") or "本轮未生成 trace 文件。")
        st.subheader("按 sql_id 回表后的长文本摘要")
        st.json(trace.get("selected_summaries", []))
        st.subheader("按 sql_id 回表后的长期记忆")
        st.json(trace.get("selected_memories", []))
        st.subheader("按 sql_id 回表后的原始对话")
        st.json(trace.get("selected_conversations", []))
        st.subheader("用户画像")
        st.code(graph_state.get("persona_context_text", ""), language="markdown")
        st.subheader("相关场景")
        st.code(graph_state.get("scenario_context_text", ""), language="markdown")
        st.subheader("记忆上下文")
        st.code(graph_state.get("memory_context_text", ""), language="markdown")
        st.subheader("长文本摘要上下文")
        st.code(graph_state.get("summary_context_text", ""), language="markdown")
        st.subheader("原文证据上下文")
        st.code(graph_state.get("raw_chunk_context_text", ""), language="markdown")
        st.subheader("短期任务上下文")
        st.code(graph_state.get("task_context_text", ""), language="markdown")
        st.json(graph_state.get("task_context_refs", []))
        st.subheader("对话上下文")
        st.code(graph_state.get("conversation_context_text", ""), language="markdown")
        st.subheader("稳定上下文")
        st.code(graph_state.get("stable_context_text", ""), language="markdown")

    with tab_input:
        st.subheader("自动 recall 初始注入")
        st.caption("这是 memo.recall() 在 agent 调工具前拼出的初始上下文，不包含后续 memo tool 返回结果。")
        st.code(graph_state.get("model_input", ""), language="markdown")
        st.subheader("本轮工具下钻")
        tool_results = trace.get("tool_results", [])
        if tool_results:
            st.caption("这里展示模型主动调用 memo 工具后的参数和结果，用来解释“额外证据从哪里来”。")
            st.json(tool_results)
        else:
            st.info("本轮模型没有主动调用 memo 工具，只使用了自动 recall 注入的上下文。")
        st.subheader("最终回答模型实际消息")
        st.caption("最终流式回答基于这组消息生成：system prompt + 初始注入 + 可选 tool_call/tool_result。")
        st.json(trace.get("final_agent_messages", []))
        st.subheader("为什么会这样回答")
        st.json(
            {
                "input_user_text": trace.get("input_user_text"),
                "selected_memories": trace.get("selected_memories", []),
                "selected_summaries": trace.get("selected_summaries", []),
                "selected_task_context_refs": trace.get("selected_task_context_refs", []),
                "selected_conversations": trace.get("selected_conversations", []),
                "vector_hits": trace.get("vector_hits", []),
                "summary_vector_hits": trace.get("summary_vector_hits", []),
                "raw_vector_hits": trace.get("raw_vector_hits", []),
                "keyword_hits": trace.get("keyword_hits", []),
                "fused_hits": trace.get("fused_hits", []),
                "recall_trace_path": trace.get("recall_trace_path"),
                "selected_scenarios": trace.get("selected_scenarios", []),
                "selected_persona": trace.get("selected_persona", ""),
                "recall_route": trace.get("recall_route", ""),
                "recall_quality": trace.get("recall_quality", ""),
                "used_fallback": trace.get("used_fallback", False),
                "covered_topics": trace.get("covered_topics", []),
                "dropped_memory_ids": trace.get("dropped_memory_ids", []),
                "dropped_summary_event_ids": trace.get("dropped_summary_event_ids", []),
                "dropped_raw_chunk_keys": trace.get("dropped_raw_chunk_keys", []),
                "drop_reasons": trace.get("drop_reasons", {}),
                "decision_summary": trace.get("recall_decision_summary", {}),
                "layer_policy_summary": trace.get("layer_policy_summary", {}),
                "context_budget_summary": trace.get("context_budget_summary", {}),
                "tool_results": tool_results,
                "final_agent_messages": trace.get("final_agent_messages", []),
                "assistant_output": trace.get("assistant_output", ""),
                "extract_enqueue_result": trace.get("extract_enqueue_result"),
            }
        )

    with tab_drilldown:
        _render_drilldown_panel(trace, graph_state, snapshot)

    with tab_projection:
        st.subheader("白盒可读投影")
        st.caption("这些文件对齐 TencentDB-Agent-Memory 的可检查思路，只是 MySQL 真源的 Markdown/JSON 镜像，不是真源。")
        projection_files = snapshot.get("projection_files", {})

        st.markdown("#### Scene Index")
        scene_index = projection_files.get("scene_index")
        if scene_index:
            _render_projection_file_item(scene_index, language="json", key_prefix="scene-index")
        else:
            st.info("还没有 scene_index.json。完成 L2 构建后这里会出现场景导航索引。")

        st.markdown("#### Scene Navigation")
        scene_navigation = projection_files.get("scene_navigation") or {}
        if scene_navigation.get("has_navigation"):
            st.caption("这是从 scene_index.json 派生出的导航视图：先选高层场景，需要证据再按 scenario_id 下钻。")
            st.json(
                {
                    "active_count": scene_navigation.get("active_count"),
                    "generated_at": scene_navigation.get("generated_at"),
                    "drilldown_order": scene_navigation.get("drilldown_order", []),
                    "by_type": scene_navigation.get("by_type", {}),
                    "next_actions": scene_navigation.get("next_actions", []),
                }
            )
            st.code(scene_navigation.get("context_block", ""), language="markdown")
        else:
            st.info("还没有可导航的场景索引。完成 L2 构建后，这里会出现 top_scenarios / by_type / drilldown_order。")

        st.markdown("#### L2 Scenario Blocks")
        scenario_blocks = projection_files.get("scenario_blocks") or []
        if scenario_blocks:
            for item in scenario_blocks:
                with st.expander(f'{item["name"]} · {item["updated_at"]}', expanded=False):
                    _render_projection_file_item(item, language="markdown", key_prefix="scenario-block")
        else:
            st.info("还没有 scenario_blocks 投影。完成 L2 构建后这里会出现 Markdown 文件。")

        st.markdown("#### L2 场景操作时间线")
        st.caption("这里解释模型想 create/update/merge，系统最后实际执行了什么，以及是否发生纠偏。")
        st.json(snapshot.get("scenario_operation_timeline", {}))

        st.markdown("#### L3 Persona")
        persona_projection = projection_files.get("persona")
        if persona_projection:
            _render_projection_file_item(persona_projection, language="markdown", key_prefix="persona-projection")
        else:
            st.info("还没有 persona.md。完成 persona refresh 后这里会出现用户画像投影。")

        st.markdown("#### Recall Trace")
        recall_traces = projection_files.get("recall_traces") or []
        if recall_traces:
            for item in recall_traces:
                with st.expander(f'{item["name"]} · {item["updated_at"]}', expanded=False):
                    _render_projection_file_item(item, language="markdown", key_prefix="recall-trace")
        else:
            st.info("还没有 recall trace。发送一轮消息并完成 recall 后这里会出现 trace.md。")

        with st.expander("高级：短期上下文 Offload（非当前主线）", expanded=False):
            st.caption("这是工具日志/长 payload 的临时下钻能力，不属于当前优先实现的 L0/L1/L2/L3 长期记忆主干。")
            st.json(projection_files.get("task_context_summary", {}))
            task_graph = projection_files.get("task_context_graph")
            task_refs = projection_files.get("task_context_refs") or []
            if task_graph:
                st.caption("任务图是短期工具结果/长 payload 的可下钻索引，不属于长期记忆。")
                _render_projection_file_item(task_graph, language="mermaid", key_prefix="task-graph")
            if task_refs:
                for item in task_refs:
                    with st.expander(f'{item["name"]} · {item["updated_at"]}', expanded=False):
                        _render_projection_file_item(item, language="markdown", key_prefix="task-ref")
            if not task_graph and not task_refs:
                st.info("还没有短期上下文 offload。捕获大工具结果后这里会出现 refs/*.md 和 task_graph.mmd。")

        st.markdown("#### L2/L3 Snapshots")
        snapshot_items = (projection_files.get("scenario_snapshots") or []) + (projection_files.get("persona_snapshots") or [])
        if snapshot_items:
            review_items = [
                item
                for item in snapshot_items
                if str(item.get("kind") or "") == "persona" and item.get("is_persona_review")
            ]
            if review_items:
                # 把待人工确认的 persona review 提到列表顶部，避免用户必须展开
                # 某个 needs_review JSON 才能发现 accept/reject 按钮。
                st.markdown("##### 待人工确认的 Persona Review")
                for item in review_items[:3]:
                    with st.container(border=True):
                        st.caption(f'{item["name"]} · {item["updated_at"]}')
                        _render_persona_review_controls(item, key_prefix="persona-review-top")

            for item in snapshot_items:
                language = "json" if item["name"].endswith(".json") else "markdown"
                with st.expander(f'{item["name"]} · {item["updated_at"]}', expanded=False):
                    _render_projection_file_item(item, language=language, key_prefix="snapshot")
                    kind = str(item.get("kind") or "")
                    if kind in {"scenario", "persona"}:
                        if kind == "persona" and item.get("is_persona_review"):
                            # high-drift persona 不直接给“回滚”，而是走 accept/reject review，
                            # 避免把 review 候选误当成普通快照恢复。
                            _render_persona_review_controls(item, key_prefix="persona-review-detail")
                            continue
                        cols = st.columns(2)
                        if cols[0].button("预览回滚", key=f"snapshot-rollback-preview-{kind}-{item['path']}"):
                            st.session_state.snapshot_rollback_result = _run_snapshot_rollback(
                                kind=kind,
                                snapshot_path=str(item["path"]),
                                dry_run=True,
                            )
                            st.rerun()
                        if cols[1].button("执行回滚", key=f"snapshot-rollback-execute-{kind}-{item['path']}", type="primary"):
                            st.session_state.snapshot_rollback_result = _run_snapshot_rollback(
                                kind=kind,
                                snapshot_path=str(item["path"]),
                                dry_run=False,
                            )
                            st.rerun()
        else:
            st.info("还没有 L2/L3 更新前快照。场景或 persona 更新后这里会出现 JSON snapshot。")

        st.markdown("#### L2/L3 变更 Diff")
        snapshot_diffs = projection_files.get("snapshot_diffs") or []
        if snapshot_diffs:
            st.caption("这里把更新前 snapshot 和当前 Markdown 投影做对比，方便检查 L2/L3 是否被错误覆盖。")
            for item in snapshot_diffs:
                with st.expander(f'{item["kind"]} · {item["name"]} · {item["updated_at"]}', expanded=False):
                    st.code(item["path"])
                    st.code(item["diff"], language="diff")
                    kind = str(item.get("kind") or "")
                    if kind in {"scenario", "persona"}:
                        cols = st.columns(2)
                        if cols[0].button("基于此 diff 预览回滚", key=f"diff-rollback-preview-{kind}-{item['path']}"):
                            st.session_state.snapshot_rollback_result = _run_snapshot_rollback(
                                kind=kind,
                                snapshot_path=str(item["path"]),
                                dry_run=True,
                            )
                            st.rerun()
                        if cols[1].button("基于此 diff 执行回滚", key=f"diff-rollback-execute-{kind}-{item['path']}", type="primary"):
                            st.session_state.snapshot_rollback_result = _run_snapshot_rollback(
                                kind=kind,
                                snapshot_path=str(item["path"]),
                                dry_run=False,
                            )
                            st.rerun()
        else:
            st.info("还没有可对比的 L2/L3 diff。需要先产生 snapshot 和当前投影文件。")
        if st.session_state.snapshot_rollback_result:
            st.markdown("#### 最近一次 Snapshot 回滚结果")
            st.json(st.session_state.snapshot_rollback_result)
        if st.session_state.persona_review_result:
            st.markdown("#### 最近一次 Persona Review 结果")
            st.json(st.session_state.persona_review_result)

    with tab_events:
        st.subheader("原始事件流")
        st.json(snapshot["events"] or {"hint": "发送消息后，这里会显示 event-first capture 流。"})

    with tab_tasks:
        st.subheader("任务恢复状态摘要")
        task_recovery_summary = snapshot.get("task_recovery_summary", {})
        l2_cards = _build_l2_evolution_cards(task_recovery_summary if isinstance(task_recovery_summary, dict) else {})
        if l2_cards:
            # 这里优先展示“主功能卡片”，避免用户一上来就被大块 JSON 吓退。
            st.caption("L2 主功能状态：这里直接展示最近一次 build_l2 是否具备可演化场景块能力。")
            _render_metric_strip(l2_cards)
        l3_cards = _build_l3_persona_cards(task_recovery_summary if isinstance(task_recovery_summary, dict) else {})
        if l3_cards:
            st.caption("L3 主功能状态：这里直接展示最近一次 refresh_persona 是否真的从 L2 场景块提炼。")
            _render_metric_strip(l3_cards)
        st.json(task_recovery_summary)
        st.subheader("最近 memo_tasks")
        st.json(snapshot["tasks"] or {"hint": "发送消息后，这里会显示 memo_tasks 的最新记录。"})

    with tab_pipeline:
        st.subheader("Pipeline Checkpoint 摘要")
        st.caption("这里把 L1/L2/L3 游标、warmup 状态和失败阶段整理成人能直接读懂的检查点。")
        pipeline_summary = snapshot.get("pipeline_checkpoint_summary", {})
        st.json(pipeline_summary)

        st.subheader("Pipeline Recovery Plan")
        st.caption("这里把 task 侧 summary/embedding/reindex 和业务侧 L1/L2/L3 合成有顺序的恢复计划。")
        recovery_plan = snapshot.get("pipeline_recovery_plan", {})
        if isinstance(recovery_plan, dict) and isinstance(recovery_plan.get("primary_step"), dict):
            primary = recovery_plan["primary_step"]
            _render_metric_strip(
                [
                    {"label": "优先区域", "value": str(primary.get("area") or "unknown")},
                    {"label": "优先阶段", "value": str(primary.get("stage") or "unknown")},
                    {"label": "状态", "value": str(primary.get("status") or "unknown")},
                    {"label": "需要恢复", "value": "是" if recovery_plan.get("has_recovery_work") else "否"},
                ]
            )
            if primary.get("command"):
                st.code(str(primary["command"]))
        st.json(recovery_plan)
        st.subheader("任务侧 Stage Snapshot")
        st.json(snapshot.get("pipeline_task_stage_snapshot", {}))

        st.subheader("阶段重试建议")
        st.caption("这里复用 checkpoint 摘要给出的 retry_actions；默认先预览，确认后再执行。")
        retry_actions = pipeline_summary.get("retry_actions") if isinstance(pipeline_summary, dict) else []
        if retry_actions:
            for action in retry_actions:
                stage = str(action.get("stage") or "")
                task_type = str(action.get("task_type") or "")
                reason = str(action.get("reason") or "")
                cols = st.columns([1.4, 1, 1])
                cols[0].markdown(f"**{stage.upper()}** · `{task_type}` · {reason}")
                if cols[1].button("预览重试", key=f"pipeline-retry-preview-{stage}-{reason}"):
                    st.session_state.pipeline_retry_result = _run_pipeline_retry(stage=stage, dry_run=True)
                    st.rerun()
                if cols[2].button("执行重试", key=f"pipeline-retry-execute-{stage}-{reason}", type="primary"):
                    st.session_state.pipeline_retry_result = _run_pipeline_retry(stage=stage, dry_run=False)
                    st.rerun()
        else:
            st.info("当前没有需要手动重试的 L1/L2/L3 阶段。")
        if st.session_state.pipeline_retry_result:
            st.markdown("#### 最近一次阶段重试结果")
            st.json(st.session_state.pipeline_retry_result)

        st.subheader("宿主 Shutdown Flush")
        st.caption("这里展示 HostAdapter 关闭宿主时是否仍有未完成任务，方便判断插件是否安全卸载。")
        st.json(snapshot.get("shutdown_flush_summary", {}))
        st.subheader("调度策略")
        st.json(snapshot.get("pipeline_schedule", {}))
        st.subheader("Pipeline Checkpoint 原始字段")
        st.json(snapshot["pipeline_state"] or {"hint": "当前 session 还没有 pipeline_state 记录。"})

    with tab_db:
        st.subheader("原始事件")
        st.json(snapshot["events"])
        st.subheader("附件真源")
        st.json(snapshot.get("attachments", []))
        st.subheader("事件派生块")
        st.json(snapshot.get("event_chunks", []))
        st.subheader("向量文档")
        st.json(snapshot["vector_documents"])
        st.subheader("对话记录")
        st.json(snapshot["conversations"])
        st.subheader("长期记忆")
        st.json(snapshot["memories"])
        st.subheader("L2 场景膨胀诊断")
        st.json(snapshot.get("scenario_inflation_diagnostics", {}))
        st.subheader("长期场景")
        st.json(snapshot["scenarios"])
        st.subheader("用户画像")
        st.json(snapshot["persona"] or {})


def main() -> None:
    """Streamlit Demo 主入口。"""
    st.set_page_config(page_title="memo LangGraph 演示", layout="wide")
    _ensure_page_state()

    # 整个 Demo 先过登录，再渲染主界面，避免后续所有 helper 都自己判 authenticated。
    if not st.session_state.authenticated:
        _render_login()
        return

    st.title("memo LangGraph 可观测演示")
    st.caption("这个页面会展示实时对话、命中的记忆、最终注入文本、后台队列任务和数据库快照。")

    sidebar = st.sidebar
    sidebar.header("账号信息")
    sidebar.text_input("当前账号", value=st.session_state.auth_user, disabled=True)
    sidebar.text_input("当前 user_id", value=st.session_state.user_id, disabled=True)
    if sidebar.button("退出登录"):
        _logout()
        st.rerun()

    sidebar.header("会话控制")
    mcp_url = os.getenv("MEMO_MCP_URL", "http://127.0.0.1:8000/mcp")
    sidebar.success("调用通道：MCP Streamable HTTP（固定）")
    sidebar.caption(f"每轮对话都会通过 {mcp_url} 执行工具发现、记忆召回和回答落库。")
    sidebar.text_input("当前 session_id", value=st.session_state.session_id, disabled=True)
    if sidebar.button("新建会话"):
        # 新建会话只切前端正在使用的 session_id，不会删除旧会话，方便横向对比回放结果。
        _reset_conversation()
        st.rerun()
    if sidebar.button("刷新观测面板"):
        # Streamlit 的观测视图按 rerun 重新抓 snapshot；这里不做额外业务动作，只强制刷新页面。
        st.rerun()
    _render_session_list(sidebar)
    _render_lifecycle_controls(sidebar)

    # 左栏负责“发起真实交互”，右栏负责“观察这轮交互在 L0-L3、任务、投影里的后果”。
    left, right = st.columns([1.2, 1])
    with left:
        st.caption("聊天记录放在独立滚动区，长对话不用拖整页。")
        chat_panel = st.container(height=620, border=True)
        with chat_panel:
            _render_chat_history()
        st.caption("当前 MCP v1 暂未开放附件 capture，Demo 仅测试文本对话和记忆工具。")
        prompt = st.chat_input("输入你的问题，观察召回、落库、提取和画像刷新的变化")
        if prompt:
            _run_single_turn(prompt, render_container=chat_panel)
            st.rerun()

        st.divider()
        st.subheader("记忆测试问题库")
        st.caption("这里只展示建议问题，不会自动发送。你可以按顺序复制到输入框，观察 L0/L1/L2/L3、召回和后台任务变化。")
        for group in MEMORY_TEST_QUESTION_GROUPS:
            title = str(group["title"])
            goal = str(group["goal"])
            questions = list(group["questions"])
            with st.expander(title, expanded=False):
                st.markdown(goal)
                for index, question in enumerate(questions, start=1):
                    # 用 code block 展示，方便手动复制；不做按钮，避免 demo 自己制造对话和记忆。
                    st.markdown(f"**问题 {index}**")
                    st.code(str(question), language="text")

    with right:
        # 观测面板每次都从当前 user/session 重新构建 snapshot，确保页面展示的是最新真源状态。
        snapshot = build_debug_snapshot(
            session_id=st.session_state.session_id,
            user_id=st.session_state.user_id,
        )
        _render_observability(snapshot)


if __name__ == "__main__":
    main()
