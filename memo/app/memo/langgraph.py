"""LangGraph 适配层：提供可直接挂进 StateGraph 的记忆节点函数。"""

from __future__ import annotations

from typing import Any

from app.memo.service import MemoService


async def recall_node(
    state: dict[str, Any],
    memo_service: MemoService,
    *,
    session_key_field: str = "session_id",
    user_id_field: str = "user_id",
    user_input_field: str = "user_input",
) -> dict[str, Any]:
    """在模型调用前召回相关记忆，并把注入后的输入写回 state。"""
    session_id = str(state[session_key_field])
    user_id = str(state.get(user_id_field) or session_id)
    user_input = str(state[user_input_field])
    recall_result = await memo_service.recall(
        session_id=session_id,
        user_id=user_id,
        query=user_input,
        turn_id=state.get("turn_id"),
        run_id=state.get("run_id"),
    )

    return {
        **state,
        "recalled_memories": recall_result.recalled_memories,
        "recalled_scenarios": recall_result.recalled_scenarios,
        "recalled_persona": recall_result.recalled_persona,
        "recalled_conversations": recall_result.recalled_conversations,
        "vector_hits": recall_result.vector_hits,
        "memory_context_text": recall_result.memory_context_text,
        "persona_context_text": recall_result.persona_context_text,
        "scenario_context_text": recall_result.scenario_context_text,
        "summary_context_text": recall_result.summary_context_text,
        "raw_chunk_context_text": recall_result.raw_chunk_context_text,
        "conversation_context_text": recall_result.conversation_context_text,
        "stable_context_text": recall_result.stable_context_text,
        "model_input": recall_result.model_input,
    }


async def capture_node(
    state: dict[str, Any],
    memo_service: MemoService,
    *,
    session_key_field: str = "session_id",
    user_id_field: str = "user_id",
    user_input_field: str = "user_input",
    assistant_output_field: str = "assistant_output",
) -> dict[str, Any]:
    """在模型输出后保存本轮结果；event-first 模式下只补 assistant 事件。"""
    session_id = str(state[session_key_field])
    user_id = str(state.get(user_id_field) or session_id)
    user_input = str(state[user_input_field])
    assistant_output = str(state[assistant_output_field])
    turn_id = state.get("turn_id")
    run_id = state.get("run_id")
    if turn_id:
        record = await memo_service.capture_assistant_message(
            session_id=session_id,
            user_id=user_id,
            content=assistant_output,
            turn_id=str(turn_id),
            run_id=str(run_id) if run_id else None,
        )
        conversation = record.conversation
        if conversation is None:
            raise ValueError("assistant_message 事件未投影出 conversation 记录。")
        return {**state, "captured_turn_ids": [conversation.id]}

    user_message, assistant_message = await memo_service.capture_turn(
        session_id=session_id,
        user_text=user_input,
        assistant_text=assistant_output,
        user_id=user_id,
    )
    return {
        **state,
        "captured_turn_ids": [user_message.id, assistant_message.id],
    }


async def extract_node(
    state: dict[str, Any],
    memo_service: MemoService,
    *,
    session_key_field: str = "session_id",
    user_id_field: str = "user_id",
    enqueue: bool = False,
) -> dict[str, Any]:
    """在对话持久化后触发记忆提取，支持同步和异步两条路径。"""
    session_id = str(state[session_key_field])
    user_id = str(state.get(user_id_field) or session_id)
    if enqueue:
        job_id = await memo_service.enqueue_extract_l1(session_id=session_id, user_id=user_id)
        return {**state, "extract_job_id": job_id}

    result = await memo_service.extract_l1(session_id=session_id, user_id=user_id)
    return {**state, "extract_result": result}
