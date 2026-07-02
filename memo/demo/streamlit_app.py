"""Streamlit 主页面：聊天、记忆观察面板、样例区都从这里进入。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import streamlit as st

# 让 `streamlit run demo/streamlit_app.py` 启动时也能稳定导入项目根目录下的 `app` 包。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.memo import MemoService
from demo.auth import login_or_register
from demo.examples import MULTI_TURN_EXAMPLES
from demo.examples import SINGLE_TURN_EXAMPLES
from demo.debug_snapshot import build_debug_snapshot
from demo.debug_snapshot import list_chat_messages_for_session
from demo.debug_snapshot import list_sessions_for_user
from demo.langgraph_app import run_demo_script_stream
from demo.langgraph_app import run_graph_turn_stream
from demo.state import build_default_ids
from demo.state import new_chat_message
from demo.state import now_text
from demo.state import trace_to_dict


def _ensure_page_state() -> None:
    """初始化页面级 session_state。"""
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
    st.session_state.setdefault("pending_example_prompt", None)


def _reset_conversation() -> None:
    """创建一组新的 session/user，并清空页面聊天历史。"""
    session_id, user_id = build_default_ids(st.session_state.auth_user or None)
    st.session_state.session_id = session_id
    st.session_state.user_id = user_id
    st.session_state.messages = []
    st.session_state.latest_trace = {}
    st.session_state.last_graph_state = {}
    st.session_state.pending_example_prompt = None


def _load_session_messages(session_id: str) -> None:
    """从数据库回放某个 session 的历史消息。"""
    rows = list_chat_messages_for_session(session_id=session_id)
    st.session_state.messages = [new_chat_message(row["role"], row["content"]) for row in rows]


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


def _run_single_turn(prompt: str) -> None:
    """执行一轮真实 LangGraph 对话，并实时把 token 打到页面上。"""
    memo_service = MemoService.from_settings()
    st.session_state.messages.append(new_chat_message("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        streamed_text = ""

        def on_token(token: str) -> None:
            nonlocal streamed_text
            streamed_text += token
            placeholder.markdown(streamed_text)

        final_state, trace = asyncio.run(
            run_graph_turn_stream(
                memo_service=memo_service,
                session_id=st.session_state.session_id,
                user_id=st.session_state.user_id,
                user_input=prompt,
                on_token=on_token,
            )
        )
        placeholder.markdown(final_state.get("assistant_output", streamed_text))

    st.session_state.messages.append(new_chat_message("assistant", final_state.get("assistant_output", streamed_text)))
    st.session_state.latest_trace = trace_to_dict(trace)
    st.session_state.last_graph_state = final_state


def _run_multi_turn_example(turns: list[str]) -> None:
    """执行一组多轮样例，便于直接观察长期记忆逐步沉淀。"""
    memo_service = MemoService.from_settings()
    progress = st.empty()

    def on_token(_token: str) -> None:
        # 多轮脚本场景下不逐 token 刷新聊天区，只在页面上提示正在运行。
        progress.info("多轮样例执行中，正在流式生成回答...")

    results = asyncio.run(
        run_demo_script_stream(
            memo_service=memo_service,
            session_id=st.session_state.session_id,
            user_id=st.session_state.user_id,
            prompts=turns,
            on_token=on_token,
        )
    )
    progress.success("多轮样例执行完成。")
    st.session_state.messages = []
    for prompt, result in zip(turns, results, strict=True):
        st.session_state.messages.append(new_chat_message("user", prompt))
        st.session_state.messages.append(new_chat_message("assistant", result.get("assistant_output", "")))
    if results:
        st.session_state.last_graph_state = results[-1]
        st.session_state.latest_trace = results[-1].get("latest_trace", {})


def _render_observability(snapshot: dict[str, Any]) -> None:
    """渲染右侧全链路调试面板。"""
    trace = st.session_state.latest_trace or {}
    graph_state = st.session_state.last_graph_state or {}

    tab_state, tab_recall, tab_input, tab_events, tab_tasks, tab_pipeline, tab_db = st.tabs(
        ["LangGraph 状态", "召回命中", "最终注入", "Capture Events", "后台任务", "流水线状态", "数据库快照"]
    )

    with tab_state:
        st.caption(f"最后刷新时间：{now_text()}")
        st.json(graph_state or {"hint": "发送消息后这里会显示本轮 LangGraph 状态。"})
        st.subheader("当前模型路由")
        st.json(snapshot["model_routes"])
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
        st.subheader("Milvus 命中的向量元信息")
        st.json(trace.get("vector_hits", []))
        st.subheader("摘要命中")
        st.json(trace.get("summary_vector_hits", []))
        st.subheader("原文证据命中")
        st.json(trace.get("raw_vector_hits", []))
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
        st.subheader("对话上下文")
        st.code(graph_state.get("conversation_context_text", ""), language="markdown")
        st.subheader("稳定上下文")
        st.code(graph_state.get("stable_context_text", ""), language="markdown")

    with tab_input:
        st.subheader("最终注入给模型的文本")
        st.code(graph_state.get("model_input", ""), language="markdown")
        st.subheader("为什么会这样回答")
        st.json(
            {
                "input_user_text": trace.get("input_user_text"),
                "selected_memories": trace.get("selected_memories", []),
                "selected_summaries": trace.get("selected_summaries", []),
                "selected_conversations": trace.get("selected_conversations", []),
                "vector_hits": trace.get("vector_hits", []),
                "summary_vector_hits": trace.get("summary_vector_hits", []),
                "raw_vector_hits": trace.get("raw_vector_hits", []),
                "selected_scenarios": trace.get("selected_scenarios", []),
                "selected_persona": trace.get("selected_persona", ""),
                "assistant_output": trace.get("assistant_output", ""),
                "extract_enqueue_result": trace.get("extract_enqueue_result"),
            }
        )

    with tab_events:
        st.subheader("原始事件流")
        st.json(snapshot["events"] or {"hint": "发送消息后，这里会显示 event-first capture 流。"})

    with tab_tasks:
        st.json(snapshot["tasks"] or {"hint": "发送消息后，这里会显示 memo_tasks 的最新记录。"})

    with tab_pipeline:
        st.json(snapshot["pipeline_state"] or {"hint": "当前 session 还没有 pipeline_state 记录。"})

    with tab_db:
        st.subheader("原始事件")
        st.json(snapshot["events"])
        st.subheader("向量文档")
        st.json(snapshot["vector_documents"])
        st.subheader("对话记录")
        st.json(snapshot["conversations"])
        st.subheader("长期记忆")
        st.json(snapshot["memories"])
        st.subheader("长期场景")
        st.json(snapshot["scenarios"])
        st.subheader("用户画像")
        st.json(snapshot["persona"] or {})


def main() -> None:
    """Streamlit Demo 主入口。"""
    st.set_page_config(page_title="memo LangGraph 演示", layout="wide")
    _ensure_page_state()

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
    sidebar.text_input("当前 session_id", value=st.session_state.session_id, disabled=True)
    if sidebar.button("新建会话"):
        _reset_conversation()
        st.rerun()
    if sidebar.button("刷新观测面板"):
        st.rerun()
    _render_session_list(sidebar)

    left, right = st.columns([1.2, 1])
    with left:
        _render_chat_history()
        prompt = st.chat_input("输入你的问题，观察召回、落库、提取和画像刷新的变化")
        if prompt:
            _run_single_turn(prompt)
            st.rerun()

        st.divider()
        st.subheader("示例用例")
        example_cols = st.columns(2)
        for index, example in enumerate(SINGLE_TURN_EXAMPLES):
            with example_cols[index % 2]:
                if st.button(example["label"], key=f"single-example-{index}"):
                    _run_single_turn(example["prompt"])
                    st.rerun()
        for index, example in enumerate(MULTI_TURN_EXAMPLES):
            if st.button(example["label"], key=f"multi-example-{index}"):
                _run_multi_turn_example(example["turns"])
                st.rerun()

    with right:
        snapshot = build_debug_snapshot(
            session_id=st.session_state.session_id,
            user_id=st.session_state.user_id,
        )
        _render_observability(snapshot)


if __name__ == "__main__":
    main()
