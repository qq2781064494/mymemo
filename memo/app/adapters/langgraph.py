"""LangGraph 适配层：提供可直接挂进 StateGraph 的记忆节点函数。

本文件只负责把 LangGraph state 翻译成 MemoService 调用。
memo 主链仍然在 `app.memo`：
- L0 capture 在 kernel.py
- L1 提取在 extract.py
- L2 场景在 scenario.py
- L3 persona 在 persona.py
- recall 分层注入在 recall.py
"""

from __future__ import annotations

from typing import Any

from app.adapters.host_adapter import HostTurnContext
from app.adapters.host_adapter import MemoHostAdapter
from app.memo.service import MemoService
from app.ops.service import MemoOpsService


def state_from_host_context(user_input: str, host_context: HostTurnContext) -> dict[str, Any]:
    """把 HostAdapter 的 before_model 结果转成 LangGraph 初始 state。

    外部 LangGraph 项目最容易写散的地方，就是把 recall 结果一项项塞进 state。
    这里收成一个稳定函数：demo、普通 LangGraph agent、未来 notebook 示例都可以复用，
    不需要重新理解 memo 的 RecallResult 字段。
    """

    recall_result = host_context.recall_result
    return {
        "session_id": host_context.session_id,
        "user_id": host_context.user_id,
        "turn_id": host_context.turn_id,
        "run_id": host_context.run_id,
        "host_context": host_context,
        "user_input": user_input,
        "recall_route": recall_result.recall_route,
        "recall_quality": recall_result.recall_quality,
        "used_fallback": recall_result.used_fallback,
        "covered_topics": recall_result.covered_topics,
        "dropped_memory_ids": recall_result.dropped_memory_ids,
        "dropped_summary_event_ids": recall_result.dropped_summary_event_ids,
        "dropped_raw_chunk_keys": recall_result.dropped_raw_chunk_keys,
        "drop_reasons": (recall_result.recall_trace or {}).get("drop_reasons", {}),
        "recall_decision_summary": (recall_result.recall_trace or {}).get("decision_summary", {}),
        "context_budget_summary": (recall_result.recall_trace or {}).get("context_budget_summary", {}),
        "recalled_memories": recall_result.recalled_memories,
        "recalled_scenarios": recall_result.recalled_scenarios,
        "recalled_persona": recall_result.recalled_persona,
        "recalled_summaries": recall_result.recalled_summaries,
        "recalled_conversations": recall_result.recalled_conversations,
        "vector_hits": recall_result.vector_hits,
        "keyword_hits": recall_result.keyword_hits or [],
        "fused_hits": recall_result.fused_hits or [],
        "recall_trace_path": recall_result.recall_trace_path or "",
        "persona_context_text": recall_result.persona_context_text,
        "scenario_context_text": recall_result.scenario_context_text,
        "memory_context_text": recall_result.memory_context_text,
        "summary_context_text": recall_result.summary_context_text,
        "task_context_text": recall_result.task_context_text,
        "task_context_refs": recall_result.task_context_refs,
        "raw_chunk_context_text": recall_result.raw_chunk_context_text,
        "conversation_context_text": recall_result.conversation_context_text,
        "stable_context_text": recall_result.stable_context_text,
        "model_input": host_context.model_input,
    }


class LangGraphMemoAdapter:
    """可复用 LangGraph 接入层。

    这层对应 TencentDB-Agent-Memory 的“宿主 adapter”思想：外部 LangGraph 只管模型
    和业务节点，memo 负责 before_model recall、after_model capture、extract 调度。
    它刻意不创建 StateGraph，也不调用具体模型，避免把 demo agent 的行为塞进 memo 内核。
    """

    def __init__(self, memo_service: MemoService | None = None, host_adapter: MemoHostAdapter | None = None):
        self.memo_service = memo_service or MemoService()
        self.host_adapter = host_adapter or MemoHostAdapter(memo_service=self.memo_service)

    async def before_model_state(
        self,
        *,
        session_id: str,
        user_id: str,
        user_input: str,
        attachment_refs: list[dict[str, Any]] | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        event_id: str | None = None,
        dedupe_key: str | None = None,
        recall_limit: int = 5,
    ) -> dict[str, Any]:
        """模型节点前调用：capture 用户消息、recall，并返回可直接喂给 LangGraph 的 state。"""

        host_context = await self.host_adapter.before_model_call(
            session_id=session_id,
            user_id=user_id,
            user_input=user_input,
            attachment_refs=attachment_refs,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            event_id=event_id,
            dedupe_key=dedupe_key,
            recall_limit=recall_limit,
        )
        return state_from_host_context(user_input, host_context)

    def build_capture_node(self, *, assistant_output_field: str = "assistant_output"):
        """构造 LangGraph capture 节点，复用 HostAdapter.after_model_call。"""

        async def _node(state: dict[str, Any]) -> dict[str, Any]:
            host_context = state.get("host_context")
            if not isinstance(host_context, HostTurnContext):
                raise ValueError("LangGraph state 缺少 HostTurnContext，无法捕获 assistant 输出。")
            record = await self.host_adapter.after_model_call(
                context=host_context,
                assistant_output=str(state.get(assistant_output_field, "")),
            )
            conversation = record.conversation
            return {
                **state,
                "captured_turn_ids": [conversation.id] if conversation is not None else [],
                "extract_job_id": getattr(record, "extract_job_id", None),
            }

        return _node

    def build_extract_node(self, *, enqueue: bool = True):
        """构造 LangGraph extract 节点；默认入队，避免模型响应被提取链阻塞。"""

        async def _node(state: dict[str, Any]) -> dict[str, Any]:
            return await extract_node(state, self.memo_service, enqueue=enqueue)

        return _node

    def build_tools(self, *, user_id: str, session_id: str | None = None) -> list[Any]:
        """构造可挂到 LangGraph / LangChain agent 的 memo 查询与下钻工具。"""

        return build_memo_langgraph_tools(self.memo_service, user_id=user_id, session_id=session_id)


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
    user_id = str(state[user_id_field])
    user_input = str(state[user_input_field])
    # 这个节点只负责 recall，不负责 capture 用户消息；
    # event-first 宿主接入时，用户输入通常已经在 HostAdapter.before_model_call 里落库。
    recall_result = await memo_service.recall(
        session_id=session_id,
        user_id=user_id,
        query=user_input,
        turn_id=state.get("turn_id"),
        run_id=state.get("run_id"),
    )

    # 返回值直接展开成 LangGraph state，目的是让后续模型节点和调试节点
    # 不用再解析 RecallResult 对象，拿字段就能展示或继续路由。
    return {
        **state,
        "recall_route": recall_result.recall_route,
        "recall_quality": recall_result.recall_quality,
        "used_fallback": recall_result.used_fallback,
        "covered_topics": recall_result.covered_topics,
        "dropped_memory_ids": recall_result.dropped_memory_ids,
        "dropped_summary_event_ids": recall_result.dropped_summary_event_ids,
        "dropped_raw_chunk_keys": recall_result.dropped_raw_chunk_keys,
        "drop_reasons": (recall_result.recall_trace or {}).get("drop_reasons", {}),
        "recall_decision_summary": (recall_result.recall_trace or {}).get("decision_summary", {}),
        "context_budget_summary": (recall_result.recall_trace or {}).get("context_budget_summary", {}),
        "recalled_memories": recall_result.recalled_memories,
        "recalled_scenarios": recall_result.recalled_scenarios,
        "recalled_persona": recall_result.recalled_persona,
        "recalled_summaries": recall_result.recalled_summaries,
        "recalled_conversations": recall_result.recalled_conversations,
        "vector_hits": recall_result.vector_hits,
        "keyword_hits": recall_result.keyword_hits or [],
        "fused_hits": recall_result.fused_hits or [],
        "recall_trace_path": recall_result.recall_trace_path or "",
        "memory_context_text": recall_result.memory_context_text,
        "persona_context_text": recall_result.persona_context_text,
        "scenario_context_text": recall_result.scenario_context_text,
        "summary_context_text": recall_result.summary_context_text,
        "task_context_text": recall_result.task_context_text,
        "task_context_refs": recall_result.task_context_refs,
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
    user_id = str(state[user_id_field])
    assistant_output = str(state[assistant_output_field])
    turn_id = str(state["turn_id"])
    run_id = state.get("run_id")
    # 这里不再重复 capture user_message，因为 event-first 路径假设
    # 用户输入已经在 recall 前持久化；当前节点只负责补齐 assistant 侧。
    record = await memo_service.capture_assistant_message(
        session_id=session_id,
        user_id=user_id,
        content=assistant_output,
        turn_id=turn_id,
        run_id=str(run_id) if run_id else None,
    )
    conversation = record.conversation
    if conversation is None:
        # assistant_message 理论上一定会投影出 conversation；没有时说明主链约束被破坏了。
        raise ValueError("assistant_message 事件未投影出 conversation 记录。")
    return {
        **state,
        "captured_turn_ids": [conversation.id],
        "extract_job_id": getattr(record, "extract_job_id", None),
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
    user_id = str(state[user_id_field])
    if enqueue:
        # 生产路径通常更适合异步入队，避免把模型主响应阻塞在 L1 提取上。
        job_id = await memo_service.enqueue_extract_l1(session_id=session_id, user_id=user_id)
        return {**state, "extract_job_id": job_id}

    # 开发/测试路径可直接同步提取，方便在单次 graph 运行里立刻观察 L1 结果。
    result = await memo_service.extract_l1(session_id=session_id, user_id=user_id)
    return {**state, "extract_result": result}


def build_memo_langgraph_tools(
    memo_service: MemoService,
    *,
    user_id: str,
    session_id: str | None = None,
) -> list[Any]:
    """把 memo 查询能力包装成 LangGraph / LangChain 可挂载工具。

    这层只做“工具外壳”，不改变 memo 的职责边界：
    - memo 负责提供上下文查询结果；
    - 外部 LangGraph agent 负责决定是否调用工具、如何把结果喂回模型；
    - user_id/session_id 由宿主闭包绑定，避免模型自己传错用户身份。
    """

    # 延迟导入，保证不使用 LangGraph tool 的普通库调用方不会被工具依赖影响。
    from langchain_core.tools import StructuredTool

    # LangGraph 工具属于外部 agent/观察台能力，真实 MemoService 走 ops facade；
    # 如果测试或外部宿主传入自带工具方法的 service，则尊重它的实现，方便适配旧宿主。
    ops_service: Any = memo_service if hasattr(memo_service, "memory_search") else MemoOpsService(memo_service=memo_service)

    async def memo_memory_search(query: str, limit: int = 5) -> dict[str, Any]:
        """查询 L1 长期记忆，用于补充偏好、目标、约束和长期事实。"""

        return await ops_service.memory_search(
            user_id=user_id,
            session_id=session_id,
            query=query,
            limit=limit,
        )

    async def memo_conversation_search(query: str, limit: int = 8) -> dict[str, Any]:
        """查询 L0 原始对话证据，用于核对用户原话、附件引用和历史上下文。"""

        return await ops_service.conversation_search(
            user_id=user_id,
            session_id=session_id,
            query=query,
            limit=limit,
        )

    async def memo_trace_search(limit: int = 3) -> dict[str, Any]:
        """查询最近 recall trace，用于解释本轮为什么命中了这些记忆。"""

        resolved_session_id = session_id or ""
        return await ops_service.trace_search(
            user_id=user_id,
            session_id=resolved_session_id,
            limit=limit,
        )

    async def memo_drill_down_memory(memory_id: int) -> dict[str, Any]:
        """按 memory_id 精确回表，拿到 L1 的原始 event / 附件证据链。"""

        return await ops_service.drill_down_memory(user_id=user_id, memory_id=memory_id)

    async def memo_drill_down_scenario(scenario_id: int) -> dict[str, Any]:
        """按 scenario_id 精确回表，拿到 L2 背后的 L1 memories。"""

        return await ops_service.drill_down_scenario(user_id=user_id, scenario_id=scenario_id)

    async def memo_scenario_timeline(scenario_id: int | None = None, limit: int = 20) -> dict[str, Any]:
        """读取 L2 场景操作时间线，解释 create/update/merge/rollback 历史。"""

        return await ops_service.scenario_timeline(
            user_id=user_id,
            session_id=session_id,
            scenario_id=scenario_id,
            limit=limit,
        )

    async def memo_drill_down_persona(persona_id: int | None = None) -> dict[str, Any]:
        """按 persona_id 精确回表；不传时读取当前 active persona。"""

        return await ops_service.drill_down_persona(user_id=user_id, persona_id=persona_id)

    async def memo_drill_down_event(event_id: int | str) -> dict[str, Any]:
        """按 event id 精确回表，拿到 L0 原始事件和关联附件。"""

        return await ops_service.drill_down_event(user_id=user_id, event_id=event_id)

    async def memo_drill_down_attachment(attachment_id: int | str) -> dict[str, Any]:
        """按 attachment id 精确回表，拿到附件真源和来源事件。"""

        return await ops_service.drill_down_attachment(user_id=user_id, attachment_id=attachment_id)

    async def memo_drill_down_task_node(node_id: str, preview_chars: int = 6000) -> dict[str, Any]:
        """按短期上下文 node_id 下钻 refs 文件预览。"""

        resolved_session_id = session_id or ""
        return await ops_service.drill_down_task_node(
            user_id=user_id,
            session_id=resolved_session_id,
            node_id=node_id,
            preview_chars=preview_chars,
        )

    return [
        StructuredTool.from_function(
            coroutine=memo_memory_search,
            name="memo_memory_search",
            description="按当前用户上下文查询 L1 长期记忆。输入 query，返回 memory_id、content、scene_hint 和 source_refs。",
        ),
        StructuredTool.from_function(
            coroutine=memo_conversation_search,
            name="memo_conversation_search",
            description="按当前用户上下文查询 L0 原始对话证据。输入 query，返回 conversation_id、event_id、content 和 attachment_refs。",
        ),
        StructuredTool.from_function(
            coroutine=memo_trace_search,
            name="memo_trace_search",
            description="查询当前 session 最近 recall trace，用于解释模型本轮依据了哪些记忆和证据。",
        ),
        StructuredTool.from_function(
            coroutine=memo_drill_down_memory,
            name="memo_drill_down_memory",
            description="按 memory_id 下钻 L1 记忆，返回该记忆、source_events、source_attachments 和下一步可下钻 id。",
        ),
        StructuredTool.from_function(
            coroutine=memo_drill_down_scenario,
            name="memo_drill_down_scenario",
            description="按 scenario_id 下钻 L2 场景，返回该场景及支撑它的 source_memories。",
        ),
        StructuredTool.from_function(
            coroutine=memo_scenario_timeline,
            name="memo_scenario_timeline",
            description="读取 L2 场景操作时间线，返回 create/update/merge/rollback 记录、系统纠偏原因和 source_memory_ids。",
        ),
        StructuredTool.from_function(
            coroutine=memo_drill_down_persona,
            name="memo_drill_down_persona",
            description="按 persona_id 下钻 L3 画像；不传 persona_id 时返回当前 active persona 及 source_scenarios。",
        ),
        StructuredTool.from_function(
            coroutine=memo_drill_down_event,
            name="memo_drill_down_event",
            description="按 event_id 下钻 L0 原始事件，返回事件正文、摘要、content_json 和附件列表。",
        ),
        StructuredTool.from_function(
            coroutine=memo_drill_down_attachment,
            name="memo_drill_down_attachment",
            description="按 attachment_id 下钻附件真源，返回文件路径、哈希、类型和来源事件。",
        ),
        StructuredTool.from_function(
            coroutine=memo_drill_down_task_node,
            name="memo_drill_down_task_node",
            description="按短期上下文 node_id 下钻 refs/*.md，返回工具日志/网页/代码输出的预览和 ref 路径。",
        ),
    ]
