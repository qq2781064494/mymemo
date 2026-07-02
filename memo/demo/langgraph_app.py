"""Demo LangGraph 主链：负责真实对话、流式输出和本轮追踪。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import uuid4

from langgraph.config import get_stream_writer
from langgraph.graph import END
from langgraph.graph import START
from langgraph.graph import StateGraph

from app.integrations.llm import get_all_text_model_configs
from app.integrations.llm import get_text_model_client
from app.integrations.llm import get_text_model_config
from app.memo.langgraph import capture_node
from app.memo.langgraph import extract_node
from app.memo.langgraph import recall_node
from app.memo.service import MemoService
from demo.state import DemoGraphState
from demo.state import DemoTrace
from demo.state import empty_trace
from demo.state import trace_to_dict


AGENT_SYSTEM_PROMPT = """你是一个带长期记忆观察能力的中文助手。
请直接根据提供的记忆上下文回答，不要假装看过未提供的信息。
回答风格保持清晰、简洁。"""


def _extract_stream_token(chunk: Any) -> str:
    """兼容不同 OpenAI-compatible 网关的流式 chunk 结构，尽量安全取出文本。"""
    choices = getattr(chunk, "choices", None) or []
    if choices:
        first_choice = choices[0]
        delta = getattr(first_choice, "delta", None)
        if delta is not None:
            content = getattr(delta, "content", None)
            if isinstance(content, str) and content:
                return content
        message = getattr(first_choice, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if isinstance(content, str) and content:
                return content

    # 少数兼容层会把文本直接挂在额外字段上，这里做兜底探测。
    for field_name in ("content", "text", "output_text"):
        value = getattr(chunk, field_name, None)
        if isinstance(value, str) and value:
            return value
    return ""


def _build_recall_node(memo_service: MemoService):
    """构造可被 LangGraph 正确 await 的 recall 异步节点。"""

    async def _node(state: DemoGraphState) -> dict[str, Any]:
        return await recall_node(state, memo_service)

    return _node


def _build_capture_node(memo_service: MemoService):
    """构造可被 LangGraph 正确 await 的 capture 异步节点。"""

    async def _node(state: DemoGraphState) -> dict[str, Any]:
        return await capture_node(state, memo_service)

    return _node


def _build_extract_node(memo_service: MemoService):
    """构造可被 LangGraph 正确 await 的 extract 异步节点。"""

    async def _node(state: DemoGraphState) -> dict[str, Any]:
        return await extract_node(state, memo_service, enqueue=True)

    return _node


async def agent_node(state: DemoGraphState) -> dict[str, Any]:
    """真实 LLM 节点：读取 model_input，并把 token 流推给 LangGraph writer。"""
    writer = None
    try:
        writer = get_stream_writer()
    except Exception:
        writer = None

    client = get_text_model_client("agent_chat")
    model_config = get_text_model_config("agent_chat")
    stream = await client.chat.completions.create(
        model=model_config.model,
        temperature=0,
        stream=True,
        messages=[
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": state["model_input"]},
        ],
    )

    chunks: list[str] = []
    async for chunk in stream:
        token = _extract_stream_token(chunk)
        if not token:
            continue
        chunks.append(token)
        if writer is not None:
            writer({"event": "token", "token": token})

    return {"assistant_output": "".join(chunks)}


def build_demo_graph(memo_service: MemoService):
    """构建 Demo 使用的真实 LangGraph。"""
    graph = StateGraph(DemoGraphState)
    # 记忆链路固定为：先召回，再生成，再落库，最后触发提取。
    graph.add_node("recall", _build_recall_node(memo_service))
    graph.add_node("agent", agent_node)
    graph.add_node("capture", _build_capture_node(memo_service))
    graph.add_node("extract", _build_extract_node(memo_service))
    graph.add_edge(START, "recall")
    graph.add_edge("recall", "agent")
    graph.add_edge("agent", "capture")
    graph.add_edge("capture", "extract")
    graph.add_edge("extract", END)
    return graph.compile()


async def run_graph_turn_stream(
    *,
    memo_service: MemoService,
    session_id: str,
    user_id: str,
    user_input: str,
    on_token: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], DemoTrace]:
    """运行一轮真实 LangGraph，对外暴露流式 token 回调。"""
    compiled_graph = build_demo_graph(memo_service)
    turn_id = await memo_service.kernel.start_turn(session_id=session_id, user_id=user_id)
    run_id = f"run-{uuid4().hex}"
    user_record = await memo_service.capture_user_message(
        session_id=session_id,
        user_id=user_id,
        content=user_input,
        turn_id=turn_id,
        run_id=run_id,
        dedupe_key=f"user:{turn_id}",
    )
    initial_state: DemoGraphState = {
        "session_id": session_id,
        "user_id": user_id,
        "turn_id": turn_id,
        "run_id": run_id,
        "user_input": user_input,
    }

    final_state: dict[str, Any] = dict(initial_state)
    trace = empty_trace(user_input)

    try:
        async for mode, payload in compiled_graph.astream(
            initial_state,
            stream_mode=["custom", "updates", "values"],
        ):
            if mode == "custom":
                token = payload.get("token")
                if token and on_token is not None:
                    on_token(token)
            elif mode == "updates":
                trace.langgraph_updates.append(payload)
            elif mode == "values":
                final_state = payload
    except Exception as exc:
        await memo_service.kernel.capture_error(
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            run_id=run_id,
            parent_event_id=user_record.event.event_id,
            dedupe_key=f"error:{turn_id}",
            error_message=str(exc),
            content_json={"stage": "langgraph_run"},
        )
        raise

    # 这里额外做一次 recall，是为了把最终命中详情整理进调试 trace，便于页面观察。
    recall_result = await memo_service.recall(
        session_id=session_id,
        user_id=user_id,
        query=user_input,
        turn_id=turn_id,
        run_id=run_id,
    )
    trace.selected_memories = [
        {
            "id": memory.id,
            "memory_type": memory.memory_type,
            "content": memory.content,
            "priority": memory.priority,
        }
        for memory in recall_result.recalled_memories
    ]
    trace.selected_summaries = [
        {
            "event_id": hit.sql_id,
            "summary_text": recall_result.summary_context_text,
        }
        for hit in recall_result.summary_vector_hits
    ]
    trace.selected_conversations = [
        {
            "id": conversation.id,
            "role": conversation.role,
            "content": conversation.content,
            "raw_content": getattr(conversation, "raw_content", conversation.content),
            "summary_text": getattr(conversation, "summary_text", None),
            "event_id": getattr(conversation, "event_id", None),
        }
        for conversation in recall_result.recalled_conversations
    ]
    trace.vector_hits = [
        {
            "doc_type": hit.doc_type,
            "sql_id": hit.sql_id,
            "event_id": hit.event_id,
            "user_id": hit.user_id,
            "session_id": hit.session_id,
            "chunk_index": hit.chunk_index,
            "role": hit.role,
            "score": hit.score,
            "content_hash": hit.content_hash,
        }
        for hit in recall_result.vector_hits
    ]
    trace.summary_vector_hits = [
        {
            "doc_type": hit.doc_type,
            "sql_id": hit.sql_id,
            "event_id": hit.event_id,
            "score": hit.score,
        }
        for hit in recall_result.summary_vector_hits
    ]
    trace.raw_vector_hits = [
        {
            "doc_type": hit.doc_type,
            "sql_id": hit.sql_id,
            "event_id": hit.event_id,
            "chunk_index": hit.chunk_index,
            "score": hit.score,
        }
        for hit in recall_result.raw_vector_hits
    ]
    trace.selected_persona = recall_result.persona_context_text
    trace.selected_scenarios = [
        line.strip("- ").strip()
        for line in recall_result.scenario_context_text.splitlines()
        if line.startswith("- ")
    ]
    trace.final_model_input = final_state.get("model_input", recall_result.model_input)
    trace.assistant_output = final_state.get("assistant_output", "")
    trace.extract_enqueue_result = final_state.get("extract_job_id")
    final_state["model_routes"] = get_all_text_model_configs()
    final_state["latest_trace"] = trace_to_dict(trace)
    await memo_service.kernel.finish_turn(session_id=session_id, user_id=user_id, turn_id=turn_id)
    return final_state, trace


async def run_demo_script_stream(
    *,
    memo_service: MemoService,
    session_id: str,
    user_id: str,
    prompts: list[str],
    on_token: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """顺序跑一组测试脚本，便于在页面里做多轮回放。"""
    results: list[dict[str, Any]] = []
    for prompt in prompts:
        final_state, _ = await run_graph_turn_stream(
            memo_service=memo_service,
            session_id=session_id,
            user_id=user_id,
            user_input=prompt,
            on_token=on_token,
        )
        results.append(final_state)
    return results
