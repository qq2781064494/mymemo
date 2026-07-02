"""Streamlit Demo 的页面状态与 LangGraph 状态定义。"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypedDict
from uuid import uuid4

from app.memo.types import RecallResult


class DemoGraphState(TypedDict, total=False):
    """LangGraph 运行时共享的最小 state。"""

    session_id: str
    user_id: str
    turn_id: str
    run_id: str
    user_input: str
    assistant_output: str
    recalled_memories: list[Any]
    recalled_scenarios: list[Any]
    recalled_persona: Any
    recalled_conversations: list[Any]
    vector_hits: list[Any]
    persona_context_text: str
    scenario_context_text: str
    memory_context_text: str
    summary_context_text: str
    raw_chunk_context_text: str
    conversation_context_text: str
    stable_context_text: str
    model_input: str
    extract_result: Any
    extract_job_id: str
    latest_trace: dict[str, Any]


@dataclass(slots=True)
class DemoTrace:
    """页面展示用的本轮链路追踪对象。"""

    input_user_text: str
    selected_memories: list[dict[str, Any]]
    selected_scenarios: list[str]
    selected_persona: str
    selected_summaries: list[dict[str, Any]]
    selected_conversations: list[dict[str, Any]]
    vector_hits: list[dict[str, Any]]
    summary_vector_hits: list[dict[str, Any]]
    raw_vector_hits: list[dict[str, Any]]
    final_model_input: str
    assistant_output: str
    extract_enqueue_result: str | None
    langgraph_updates: list[dict[str, Any]]


def build_default_ids(user_id: str | None = None) -> tuple[str, str]:
    """生成新的默认 session_id；user_id 优先沿用当前登录账号。"""
    suffix = uuid4().hex[:8]
    return f"demo-session-{suffix}", (user_id or f"demo-user-{suffix}")


def new_chat_message(role: str, content: str) -> dict[str, str]:
    """构造页面聊天历史中的单条消息。"""
    return {"role": role, "content": content}


def empty_trace(user_input: str) -> DemoTrace:
    """创建一份空白 trace，便于页面初始化。"""
    return DemoTrace(
        input_user_text=user_input,
        selected_memories=[],
        selected_scenarios=[],
        selected_persona="",
        selected_summaries=[],
        selected_conversations=[],
        vector_hits=[],
        summary_vector_hits=[],
        raw_vector_hits=[],
        final_model_input="",
        assistant_output="",
        extract_enqueue_result=None,
        langgraph_updates=[],
    )


def trace_from_recall_result(
    user_input: str,
    recall_result: RecallResult,
) -> DemoTrace:
    """根据 recall 结果初始化一份可展示的 trace。"""
    return DemoTrace(
        input_user_text=user_input,
        selected_memories=[
            {
                "id": memory.id,
                "memory_type": memory.memory_type,
                "content": memory.content,
                "priority": memory.priority,
            }
            for memory in recall_result.recalled_memories
        ],
        selected_scenarios=[],
        selected_persona=recall_result.persona_context_text,
        selected_summaries=[],
        selected_conversations=[
            {
                "id": conversation.id,
                "role": conversation.role,
                "content": conversation.content,
            }
            for conversation in recall_result.recalled_conversations
        ],
        vector_hits=[
            {
                "doc_type": hit.doc_type,
                "sql_id": hit.sql_id,
                "user_id": hit.user_id,
                "session_id": hit.session_id,
                "chunk_index": hit.chunk_index,
                "role": hit.role,
                "score": hit.score,
                "content_hash": hit.content_hash,
            }
            for hit in recall_result.vector_hits
        ],
        summary_vector_hits=[],
        raw_vector_hits=[],
        final_model_input=recall_result.model_input,
        assistant_output="",
        extract_enqueue_result=None,
        langgraph_updates=[],
    )


def trace_to_dict(trace: DemoTrace) -> dict[str, Any]:
    """把 dataclass trace 转成页面好展示的字典。"""
    return asdict(trace)


def now_text() -> str:
    """返回页面展示用的当前 UTC 时间。"""
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
