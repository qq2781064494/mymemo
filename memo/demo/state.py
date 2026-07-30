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
    request_id: str
    user_event_id: str
    user_dedupe_key: str
    assistant_event_id: str
    assistant_dedupe_key: str
    error_event_id: str
    error_dedupe_key: str
    host_context: Any
    user_input: str
    assistant_output: str
    recall_route: str
    recall_quality: str
    used_fallback: bool
    covered_topics: list[str]
    dropped_memory_ids: list[int]
    dropped_summary_event_ids: list[int]
    dropped_raw_chunk_keys: list[str]
    drop_reasons: dict[str, Any]
    recall_decision_summary: dict[str, Any]
    layer_policy_summary: dict[str, Any]
    context_budget_summary: dict[str, Any]
    recalled_memories: list[Any]
    recalled_scenarios: list[Any]
    recalled_persona: Any
    recalled_summaries: list[Any]
    recalled_conversations: list[Any]
    vector_hits: list[Any]
    keyword_hits: list[Any]
    fused_hits: list[Any]
    recall_trace_path: str
    persona_context_text: str
    scenario_context_text: str
    memory_context_text: str
    summary_context_text: str
    task_context_text: str
    task_context_refs: list[Any]
    raw_chunk_context_text: str
    conversation_context_text: str
    stable_context_text: str
    model_input: str
    agent_messages: list[Any]
    agent_stream_fallback_used: bool
    agent_llm_output_warnings: list[str]
    agent_llm_output_raw_shapes: list[str]
    tool_results: list[Any]
    extract_result: Any
    extract_job_id: str
    latest_trace: dict[str, Any]


@dataclass(slots=True)
class DemoTrace:
    """页面展示用的本轮链路追踪对象。"""

    input_user_text: str
    selected_memories: list[dict[str, Any]]
    selected_scenarios: list[dict[str, Any]]
    selected_persona: str
    selected_summaries: list[dict[str, Any]]
    selected_task_context_refs: list[dict[str, Any]]
    selected_conversations: list[dict[str, Any]]
    vector_hits: list[dict[str, Any]]
    summary_vector_hits: list[dict[str, Any]]
    raw_vector_hits: list[dict[str, Any]]
    keyword_hits: list[dict[str, Any]]
    fused_hits: list[dict[str, Any]]
    recall_trace_path: str | None
    recall_route: str
    recall_quality: str
    used_fallback: bool
    covered_topics: list[str]
    dropped_memory_ids: list[int]
    dropped_summary_event_ids: list[int]
    dropped_raw_chunk_keys: list[str]
    drop_reasons: dict[str, Any]
    recall_decision_summary: dict[str, Any]
    layer_policy_summary: dict[str, Any]
    context_budget_summary: dict[str, Any]
    final_model_input: str
    final_agent_messages: list[dict[str, Any]]
    assistant_output: str
    agent_stream_fallback_used: bool
    agent_llm_output_warnings: list[str]
    agent_llm_output_raw_shapes: list[str]
    tool_results: list[dict[str, Any]]
    mcp_calls: list[dict[str, Any]]
    mcp_tool_names: list[str]
    extract_enqueue_result: str | None
    langgraph_updates: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class DemoTurnKeys:
    """由 Demo 这个外部 Agent 为一轮提交生成的全部业务 key。

    memo 不创建这些业务关联键；它只接收、透传并按其做幂等。唯一例外是
    ``context_key``，它由 MCP Server 为一次 before/after 临时上下文生成。
    """

    request_id: str
    turn_id: str
    run_id: str
    user_event_id: str
    user_dedupe_key: str
    assistant_event_id: str
    assistant_dedupe_key: str
    error_event_id: str
    error_dedupe_key: str


def build_demo_turn_keys(session_id: str, *, submission_id: str | None = None) -> DemoTurnKeys:
    """为一次 UI 提交生成外部 Agent 的完整业务 key 集合。

    重试同一次提交时，调用方应保存并复用同一个 ``submission_id``；真正再次
    发送一条消息时则生成新的 submission_id，因此即使文本相同也会是一轮新事件。
    """

    submission = submission_id or uuid4().hex
    request_id = f"demo-request:{session_id}:{submission}"
    turn_id = f"demo-turn:{session_id}:{submission}"
    run_id = f"demo-run:{session_id}:{submission}"
    return DemoTurnKeys(
        request_id=request_id,
        turn_id=turn_id,
        run_id=run_id,
        user_event_id=f"demo-event:user:{session_id}:{submission}",
        user_dedupe_key=f"user_input:{turn_id}",
        assistant_event_id=f"demo-event:assistant:{session_id}:{submission}",
        assistant_dedupe_key=f"assistant_final:{turn_id}",
        error_event_id=f"demo-event:error:{session_id}:{submission}",
        error_dedupe_key=f"agent_error:{turn_id}:langgraph_run",
    )


def build_default_ids(user_id: str | None = None) -> tuple[str, str]:
    """生成新的默认 session_id；user_id 优先沿用当前登录账号。"""
    # session 每次新开都生成新后缀；如果页面已有登录用户，则 user_id 保持稳定，避免
    # demo 每次刷新都切断同一用户画像。
    suffix = uuid4().hex[:8]
    return f"demo-session-{suffix}", (user_id or f"demo-user-{suffix}")


def new_chat_message(role: str, content: str) -> dict[str, str]:
    """构造页面聊天历史中的单条消息。"""
    return {"role": role, "content": content}


def empty_trace(user_input: str) -> DemoTrace:
    """创建一份空白 trace，便于页面初始化。"""
    # 页面在第一次发送消息前也需要一份完整结构，避免渲染层到处判空。
    return DemoTrace(
        input_user_text=user_input,
        selected_memories=[],
        selected_scenarios=[],
        selected_persona="",
        selected_summaries=[],
        selected_task_context_refs=[],
        selected_conversations=[],
        vector_hits=[],
        summary_vector_hits=[],
        raw_vector_hits=[],
        keyword_hits=[],
        fused_hits=[],
        recall_trace_path=None,
        recall_route="",
        recall_quality="empty",
        used_fallback=False,
        covered_topics=[],
        dropped_memory_ids=[],
        dropped_summary_event_ids=[],
        dropped_raw_chunk_keys=[],
        drop_reasons={},
        recall_decision_summary={},
        layer_policy_summary={},
        context_budget_summary={},
        final_model_input="",
        final_agent_messages=[],
        assistant_output="",
        agent_stream_fallback_used=False,
        agent_llm_output_warnings=[],
        agent_llm_output_raw_shapes=[],
        tool_results=[],
        mcp_calls=[],
        mcp_tool_names=[],
        extract_enqueue_result=None,
        langgraph_updates=[],
    )


def trace_from_recall_result(
    user_input: str,
    recall_result: RecallResult,
) -> DemoTrace:
    """根据 recall 结果初始化一份可展示的 trace。"""
    # 这里把 RecallResult 拆成前端真正关心的展示字段，而不是直接把 ORM / dataclass
    # 对象原样塞给页面。
    return DemoTrace(
        input_user_text=user_input,
        selected_memories=[
            # memory/scenario/persona 都先投影成纯 dict，避免页面误依赖底层对象结构。
            {
                "id": memory.id,
                "memory_type": memory.memory_type,
                "content": memory.content,
                "priority": memory.priority,
            }
            for memory in recall_result.recalled_memories
        ],
        selected_scenarios=[
            {
                "id": scenario.id,
                "title": scenario.title,
                "summary": scenario.summary,
                "source_memory_ids": scenario.source_memory_ids,
            }
            for scenario in recall_result.recalled_scenarios
        ],
        selected_persona=recall_result.persona_context_text,
        selected_summaries=[
            {
                "event_id": getattr(item, "id", None),
                "public_event_id": getattr(item, "event_id", None),
                "summary_text": getattr(item, "summary_text", ""),
                "attachment_refs": getattr(item, "attachment_refs", []),
            }
            for item in recall_result.recalled_summaries
        ],
        selected_task_context_refs=recall_result.task_context_refs,
        selected_conversations=[
            # conversation 这里既保留注入文本，也保留 raw_content / attachment_refs，
            # 方便页面做证据下钻。
            {
                "id": conversation.id,
                "role": conversation.role,
                "content": conversation.content,
                "raw_content": getattr(conversation, "raw_content", conversation.content),
                "summary_text": getattr(conversation, "summary_text", None),
                "event_id": getattr(conversation, "event_id", None),
                "attachment_refs": getattr(conversation, "attachment_refs", []),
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
        summary_vector_hits=[
            {
                "doc_type": hit.doc_type,
                "sql_id": hit.sql_id,
                "event_id": hit.event_id,
                "score": hit.score,
            }
            for hit in recall_result.summary_vector_hits
        ],
        raw_vector_hits=[
            {
                "doc_type": hit.doc_type,
                "sql_id": hit.sql_id,
                "event_id": hit.event_id,
                "chunk_index": hit.chunk_index,
                "score": hit.score,
            }
            for hit in recall_result.raw_vector_hits
        ],
        keyword_hits=[
            {
                "doc_type": hit.doc_type,
                "sql_id": hit.sql_id,
                "event_id": hit.event_id,
                "chunk_index": hit.chunk_index,
                "score": hit.score,
            }
            for hit in (recall_result.keyword_hits or [])
        ],
        fused_hits=[
            {
                "doc_type": hit.doc_type,
                "sql_id": hit.sql_id,
                "event_id": hit.event_id,
                "chunk_index": hit.chunk_index,
                "score": hit.score,
            }
            for hit in (recall_result.fused_hits or [])
        ],
        recall_trace_path=recall_result.recall_trace_path,
        recall_route=recall_result.recall_route,
        recall_quality=recall_result.recall_quality,
        used_fallback=recall_result.used_fallback,
        covered_topics=recall_result.covered_topics,
        dropped_memory_ids=recall_result.dropped_memory_ids,
        dropped_summary_event_ids=recall_result.dropped_summary_event_ids,
        dropped_raw_chunk_keys=recall_result.dropped_raw_chunk_keys,
        drop_reasons=(recall_result.recall_trace or {}).get("drop_reasons", {}),
        recall_decision_summary=(recall_result.recall_trace or {}).get("decision_summary", {}),
        layer_policy_summary=(recall_result.recall_trace or {}).get("layer_policy_summary", {}),
        # 记录每层上下文字符占比，方便页面解释“模型输入预算花在哪里”。
        context_budget_summary=(recall_result.recall_trace or {}).get("context_budget_summary", {}),
        final_model_input=recall_result.model_input,
        final_agent_messages=[],
        assistant_output="",
        agent_stream_fallback_used=False,
        agent_llm_output_warnings=[],
        agent_llm_output_raw_shapes=[],
        tool_results=[],
        mcp_calls=[],
        mcp_tool_names=[],
        extract_enqueue_result=None,
        langgraph_updates=[],
    )


def trace_to_dict(trace: DemoTrace) -> dict[str, Any]:
    """把 dataclass trace 转成页面好展示的字典。"""
    return asdict(trace)


def now_text() -> str:
    """返回页面展示用的当前 UTC 时间。"""
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
