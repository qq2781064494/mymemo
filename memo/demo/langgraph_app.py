"""Demo LangGraph 主链：负责真实对话、流式输出和本轮追踪。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from langgraph.config import get_stream_writer
from langgraph.graph import END
from langgraph.graph import START
from langgraph.graph import StateGraph

from app.adapters.langgraph import build_memo_langgraph_tools
from app.adapters.host_adapter import HostTurnContext
from app.adapters.host_adapter import MemoHostAdapter
from app.core.config import get_settings
from app.integrations.llm import get_all_text_model_configs
from app.integrations.llm import get_text_model_client
from app.integrations.llm import get_text_model_config
from app.integrations.llm_output import NormalizedToolCall
from app.integrations.llm_output import normalize_chat_completion
from app.integrations.llm_output import normalize_stream_chunk
from app.memo.prompting import build_memory_tools_guide
from app.memo.service import MemoService
from demo.state import DemoGraphState
from demo.state import DemoTrace
from demo.state import build_demo_turn_keys
from demo.state import trace_from_recall_result
from demo.state import trace_to_dict


AGENT_SYSTEM_PROMPT = "\n".join(
    [
        "你是一个带长期记忆观察能力的中文助手。",
        "请直接根据提供的记忆上下文回答，不要假装看过未提供的信息。",
        "回答风格保持清晰、简洁。",
        "",
        # memo tool 是宿主 agent 的自主下钻能力，放在 system prompt；
        # memo.recall() 只返回上下文，不再把工具说明混进记忆文本。
        build_memory_tools_guide(),
    ]
)

# Demo agent 的工具轮数和超时不属于记忆语义，放到 .env 方便本地调试不同模型网关。
_SETTINGS = get_settings()
MEMO_TOOL_MAX_ROUNDS = max(0, int(getattr(_SETTINGS, "AGENT_TOOL_MAX_ROUNDS", 2)))
AGENT_FINAL_RESPONSE_TIMEOUT_SECONDS = max(1.0, float(getattr(_SETTINGS, "AGENT_FINAL_RESPONSE_TIMEOUT_SECONDS", 45.0)))
AGENT_STREAM_IDLE_TIMEOUT_SECONDS = max(1.0, float(getattr(_SETTINGS, "AGENT_STREAM_IDLE_TIMEOUT_SECONDS", 20.0)))


def _memo_tool_schemas(*, allowed_names: set[str] | None = None) -> list[dict[str, Any]]:
    """构造 OpenAI-compatible tools schema。

    这里不直接依赖 LangChain 的序列化细节，避免不同 langchain-core 版本变动
    影响 demo。真正执行工具时仍复用 app.adapters.langgraph 里包装好的 StructuredTool。
    """

    schemas = [
        {
            "type": "function",
            "function": {
                "name": "memo_memory_search",
                "description": "查询当前用户的 L1 长期记忆，用于补充长期偏好、目标、约束和事实。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "要查询的记忆关键词或问题。"},
                        "limit": {"type": "integer", "description": "最多返回多少条。", "default": 5},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "memo_conversation_search",
                "description": "查询当前用户的 L0 原始对话证据，用于核对原话、附件引用和历史上下文。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "要查询的原始对话关键词或问题。"},
                        "limit": {"type": "integer", "description": "最多返回多少条。", "default": 8},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "memo_trace_search",
                "description": "查询最近 recall trace，用于解释本轮记忆召回过程。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "description": "最多返回多少份 trace。", "default": 3},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "memo_drill_down_memory",
                "description": "按 memory_id 精确下钻 L1 记忆，回到原始 event 和附件证据。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "memory_id": {"type": "integer", "description": "memory_search 或 recall 命中的 memory_id。"},
                    },
                    "required": ["memory_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "memo_drill_down_scenario",
                "description": "按 scenario_id 精确下钻 L2 场景，查看支撑该场景的 L1 memories。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "scenario_id": {"type": "integer", "description": "recall 命中的 scenario_id。"},
                    },
                    "required": ["scenario_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "memo_drill_down_persona",
                "description": "按 persona_id 精确下钻 L3 画像；不传 persona_id 时读取当前 active persona。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "persona_id": {"type": "integer", "description": "recall 命中的 persona_id，可不传。"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "memo_drill_down_event",
                "description": "按 event_id 精确下钻 L0 原始事件，查看正文、摘要、附件引用和事件元信息。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "event_id": {"type": "string", "description": "事件 SQL id 字符串或业务 event_id。"},
                    },
                    "required": ["event_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "memo_drill_down_attachment",
                "description": "按 attachment_id 精确下钻附件真源，查看文件路径、哈希、类型和来源事件。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "attachment_id": {"type": "string", "description": "附件 SQL id 字符串或业务 attachment_id。"},
                    },
                    "required": ["attachment_id"],
                },
            },
        },
    ]
    if allowed_names is None:
        return schemas
    return [item for item in schemas if item["function"]["name"] in allowed_names]


async def _fallback_non_stream_answer(
    *,
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """当某些模型流式接口没有吐出 content 时，用非流式接口再取一次最终回答。

    normalizer 故意只读取标准可展示 content，不读取 reasoning_content，避免把模型的
    内部推理字段当成用户可见回答保存进 memo。
    """

    try:
        async with asyncio.timeout(AGENT_FINAL_RESPONSE_TIMEOUT_SECONDS):
            completion = await client.chat.completions.create(
                model=model,
                temperature=0,
                stream=False,
                messages=messages,
            )
    except TimeoutError:
        return "", ["fallback_non_stream_timeout"]
    normalized = normalize_chat_completion(completion, fallback_used=True)
    return normalized.content, normalized.warnings


def _assistant_tool_call_message(tool_calls: list[NormalizedToolCall]) -> dict[str, Any]:
    """构造可回传给 OpenAI-compatible 接口的 assistant tool_calls 消息。"""

    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": item.id,
                "type": "function",
                "function": {"name": item.name, "arguments": item.raw_arguments},
            }
            for item in tool_calls
        ],
    }


def _tool_result_message(tool_call_id: str, tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
    """把 memo 工具返回值压成 tool 消息，让模型基于证据生成最终回答。"""

    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": tool_name,
        "content": json.dumps(result, ensure_ascii=False, default=str),
    }


def _preview_agent_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """生成页面可读的最终消息队列摘要。

    真正发给模型的是完整 messages；页面只需要解释“回答依据从哪里来”，所以
    保留 role、tool_calls、tool result 和短文本预览，避免调试面板被 system prompt
    或大段上下文刷屏。
    """

    preview: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        item: dict[str, Any] = {"index": index, "role": message.get("role")}
        if message.get("name"):
            item["name"] = message.get("name")
        if message.get("tool_call_id"):
            item["tool_call_id"] = message.get("tool_call_id")
        if message.get("tool_calls"):
            item["tool_calls"] = message.get("tool_calls")
        content = message.get("content")
        if content is not None:
            text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)
            item["content_preview"] = text[:2000]
            item["content_chars"] = len(text)
        preview.append(item)
    return preview


def _build_host_capture_node(host_adapter: MemoHostAdapter):
    """构造 assistant capture 节点，复用 HostAdapter 的 after_model_call 生命周期。"""

    async def _node(state: DemoGraphState) -> dict[str, Any]:
        host_context = state.get("host_context")
        if not isinstance(host_context, HostTurnContext):
            raise ValueError("DemoGraphState 缺少 HostTurnContext，无法通过 HostAdapter 捕获助手输出。")
        record = await host_adapter.after_model_call(
            context=host_context,
            assistant_output=str(state.get("assistant_output", "")),
            request_id=state.get("request_id"),
            event_id=state.get("assistant_event_id"),
            dedupe_key=state.get("assistant_dedupe_key"),
        )
        conversation = record.conversation
        return {
            **state,
            "captured_turn_ids": [conversation.id] if conversation is not None else [],
            "extract_job_id": getattr(record, "extract_job_id", None),
        }

    return _node


async def _execute_memo_tool_calls(
    *,
    tool_calls: list[NormalizedToolCall],
    memo_service: MemoService,
    host_adapter: MemoHostAdapter,
    host_context: HostTurnContext,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """执行模型请求的 memo 工具，并把调用过程写入 HostAdapter 事件流。"""

    tools = build_memo_langgraph_tools(
        memo_service,
        user_id=host_context.user_id,
        session_id=host_context.session_id,
    )
    allowed_names = getattr(memo_service, "supported_tool_names", None)
    if allowed_names is not None:
        tools = [tool for tool in tools if tool.name in allowed_names]
    tool_by_name = {tool.name: tool for tool in tools}
    tool_messages: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []

    for tool_call in tool_calls:
        tool_name = tool_call.name
        arguments = tool_call.arguments
        tool_call_id = tool_call.id
        tool = tool_by_name.get(tool_name)
        if tool is None:
            result = {"error": f"未知 memo 工具: {tool_name}"}
        else:
            await host_adapter.on_tool_call(
                context=host_context,
                tool_name=tool_name,
                payload=arguments,
                tool_run_id=tool_call_id,
            )
            result = await tool.ainvoke(arguments)
            await host_adapter.on_tool_result(
                context=host_context,
                tool_name=tool_name,
                payload={"result": result},
                tool_run_id=tool_call_id,
            )

        tool_messages.append(_tool_result_message(tool_call_id, tool_name, result))
        tool_results.append({"tool_call_id": tool_call_id, "tool_name": tool_name, "arguments": arguments, "result": result})

    return tool_messages, tool_results


async def _run_agent_node(
    state: DemoGraphState,
    *,
    memo_service: MemoService | None = None,
    host_adapter: MemoHostAdapter | None = None,
) -> dict[str, Any]:
    """真实 LLM 节点：先允许一次工具下钻，再流式生成最终回答。"""
    writer = None
    try:
        writer = get_stream_writer()
    except Exception:
        writer = None

    client = get_text_model_client("agent_chat")
    model_config = get_text_model_config("agent_chat")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": state["model_input"]},
    ]
    tool_results: list[dict[str, Any]] = []
    llm_output_warnings: list[str] = []
    llm_output_raw_shapes: list[str] = []

    host_context = state.get("host_context")
    can_use_tools = memo_service is not None and host_adapter is not None and isinstance(host_context, HostTurnContext)
    if can_use_tools:
        # 第一段非流式调用只用于判断是否需要下钻工具；最终回答仍走下面的流式调用。
        try:
            for _ in range(MEMO_TOOL_MAX_ROUNDS):
                planning = await client.chat.completions.create(
                    model=model_config.model,
                    temperature=0,
                    stream=False,
                    tools=_memo_tool_schemas(allowed_names=getattr(memo_service, "supported_tool_names", None)),
                    tool_choice="auto",
                    messages=messages,
                )
                planning_output = normalize_chat_completion(planning)
                llm_output_warnings.extend(planning_output.warnings)
                llm_output_raw_shapes.append(planning_output.raw_shape)
                if not planning_output.tool_calls:
                    break
                messages.append(_assistant_tool_call_message(planning_output.tool_calls))
                tool_messages, round_results = await _execute_memo_tool_calls(
                    tool_calls=planning_output.tool_calls,
                    memo_service=memo_service,
                    host_adapter=host_adapter,
                    host_context=host_context,
                )
                messages.extend(tool_messages)
                tool_results.extend(round_results)
        except Exception as exc:
            # 工具规划失败时不阻断主对话；很多 OpenAI-compatible 网关对 tools 支持不完整。
            tool_results.append({"error": f"memo tool loop skipped: {exc}"})

    chunks: list[str] = []
    try:
        stream = await client.chat.completions.create(
            model=model_config.model,
            temperature=0,
            stream=True,
            messages=messages,
        )
        stream_iter = stream.__aiter__()
        while True:
            try:
                # 流式输出按“空闲超时”判断，而不是按整段回答总时长判断：
                # 只要模型持续吐 chunk，长回答就能继续展示；只有网关长时间不吐
                # 任何 chunk 时，才认为连接卡住并进入兜底。
                chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=AGENT_STREAM_IDLE_TIMEOUT_SECONDS)
            except StopAsyncIteration:
                break
            except TimeoutError:
                llm_output_warnings.append("stream_idle_timeout")
                break
            normalized_chunk = normalize_stream_chunk(chunk)
            llm_output_warnings.extend(normalized_chunk.warnings)
            llm_output_raw_shapes.append(normalized_chunk.raw_shape)
            token = normalized_chunk.content
            if not token:
                continue
            chunks.append(token)
            if writer is not None:
                writer({"event": "token", "token": token})
    except TimeoutError:
        llm_output_warnings.append("stream_start_timeout")

    assistant_output = "".join(chunks)
    fallback_used = False
    if not assistant_output.strip():
        # 有些 OpenAI-compatible 模型会在流式阶段只返回 reasoning_content 或空 delta，
        # 这会导致页面和 capture 都拿到空回答；这里补一次非流式最终回答。
        assistant_output, fallback_warnings = await _fallback_non_stream_answer(
            client=client,
            model=model_config.model,
            messages=messages,
        )
        llm_output_warnings.extend(fallback_warnings)
        fallback_used = bool(assistant_output)

    return {
        "assistant_output": assistant_output,
        "agent_stream_fallback_used": fallback_used,
        "agent_llm_output_warnings": sorted(set(llm_output_warnings)),
        "agent_llm_output_raw_shapes": sorted(set(llm_output_raw_shapes)),
        "tool_results": tool_results,
        "agent_messages": _preview_agent_messages(messages),
    }


async def agent_node(state: DemoGraphState) -> dict[str, Any]:
    """无闭包依赖的默认 agent 节点，主要供单元测试或外部简化复用。"""

    return await _run_agent_node(state)


def _build_agent_node(memo_service: MemoService, host_adapter: MemoHostAdapter):
    """构造带 memo tool loop 的 agent 节点。"""

    async def _node(state: DemoGraphState) -> dict[str, Any]:
        return await _run_agent_node(state, memo_service=memo_service, host_adapter=host_adapter)

    return _node


def build_demo_graph(memo_service: Any, host_adapter: Any):
    """构建 Demo 使用的真实 LangGraph。"""
    graph = StateGraph(DemoGraphState)
    # 记忆链路固定为：HostAdapter 在图外完成 before_model_call，图内只负责模型和落库；
    # L1 是否入队由 capture_assistant_message 内部阈值统一决定，避免每轮强制提取。
    graph.add_node("agent", _build_agent_node(memo_service, host_adapter))
    graph.add_node("capture", _build_host_capture_node(host_adapter))
    graph.add_edge(START, "agent")
    graph.add_edge("agent", "capture")
    graph.add_edge("capture", END)
    return graph.compile()


async def _run_graph_turn_stream_with_runtime(
    *,
    memo_service: Any,
    host_adapter: Any,
    session_id: str,
    user_id: str,
    user_input: str,
    attachment_refs: list[dict[str, Any]] | None = None,
    request_id: str | None = None,
    turn_id: str | None = None,
    run_id: str | None = None,
    user_event_id: str | None = None,
    user_dedupe_key: str | None = None,
    assistant_event_id: str | None = None,
    assistant_dedupe_key: str | None = None,
    error_event_id: str | None = None,
    error_dedupe_key: str | None = None,
    on_token: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], DemoTrace]:
    """使用注入的 runtime 运行 LangGraph 主链，供 MCP 代理和单元测试复用。"""
    host_context = await host_adapter.before_model_call(
        session_id=session_id,
        user_id=user_id,
        user_input=user_input,
        attachment_refs=attachment_refs,
        request_id=request_id,
        turn_id=turn_id,
        run_id=run_id,
        event_id=user_event_id,
        dedupe_key=user_dedupe_key,
    )
    compiled_graph = build_demo_graph(memo_service, host_adapter)

    # 这是传给 LangGraph 的初始状态，后续每个节点都会在这个状态上继续补字段。
    initial_state: DemoGraphState = {
        "session_id": session_id,
        "user_id": user_id,
        "turn_id": host_context.turn_id,
        "run_id": host_context.run_id,
        "host_context": host_context,
        "user_input": user_input,
        "request_id": request_id,
        "user_event_id": user_event_id,
        "user_dedupe_key": user_dedupe_key,
        "assistant_event_id": assistant_event_id,
        "assistant_dedupe_key": assistant_dedupe_key,
        "error_event_id": error_event_id,
        "error_dedupe_key": error_dedupe_key,
        "recall_route": host_context.recall_result.recall_route,
        "recall_quality": host_context.recall_result.recall_quality,
        "used_fallback": host_context.recall_result.used_fallback,
        "covered_topics": host_context.recall_result.covered_topics,
        "dropped_memory_ids": host_context.recall_result.dropped_memory_ids,
        "dropped_summary_event_ids": host_context.recall_result.dropped_summary_event_ids,
        "dropped_raw_chunk_keys": host_context.recall_result.dropped_raw_chunk_keys,
        "drop_reasons": (host_context.recall_result.recall_trace or {}).get("drop_reasons", {}),
        "recall_decision_summary": (host_context.recall_result.recall_trace or {}).get("decision_summary", {}),
        "layer_policy_summary": (host_context.recall_result.recall_trace or {}).get("layer_policy_summary", {}),
        "context_budget_summary": (host_context.recall_result.recall_trace or {}).get("context_budget_summary", {}),
        "recalled_memories": host_context.recall_result.recalled_memories,
        "recalled_scenarios": host_context.recall_result.recalled_scenarios,
        "recalled_persona": host_context.recall_result.recalled_persona,
        "recalled_summaries": host_context.recall_result.recalled_summaries,
        "recalled_conversations": host_context.recall_result.recalled_conversations,
        "vector_hits": host_context.recall_result.vector_hits,
        "keyword_hits": host_context.recall_result.keyword_hits or [],
        "fused_hits": host_context.recall_result.fused_hits or [],
        "recall_trace_path": host_context.recall_result.recall_trace_path or "",
        "persona_context_text": host_context.recall_result.persona_context_text,
        "scenario_context_text": host_context.recall_result.scenario_context_text,
        "memory_context_text": host_context.recall_result.memory_context_text,
        "summary_context_text": host_context.recall_result.summary_context_text,
        "task_context_text": host_context.recall_result.task_context_text,
        "task_context_refs": host_context.recall_result.task_context_refs,
        "raw_chunk_context_text": host_context.recall_result.raw_chunk_context_text,
        "conversation_context_text": host_context.recall_result.conversation_context_text,
        "stable_context_text": host_context.recall_result.stable_context_text,
        "model_input": host_context.model_input,
    }

    # 先用初始状态兜底，避免图执行中途没有产出 values 时 final_state 为空。
    final_state: dict[str, Any] = dict(initial_state)

    # trace 专门给页面调试面板使用，直接来自 HostAdapter 触发的第一次 recall，避免二次 recall 产生重复注入事件。
    trace = trace_from_recall_result(user_input, host_context.recall_result)

    try:
        # custom: 逐 token 流；updates: 节点级增量；values: 当前整份 state 快照。
        async for mode, payload in compiled_graph.astream(
            initial_state,
            stream_mode=["custom", "updates", "values"],
        ):
            if mode == "custom":
                # 把流式 token 透传给页面回调，驱动前端逐字显示。
                token = payload.get("token")
                if token and on_token is not None:
                    on_token(token)
            elif mode == "updates":
                # 记录每一步节点更新，方便事后查看图运行轨迹。
                trace.langgraph_updates.append(payload)
            elif mode == "values":
                # 始终保留最新完整 state，最后会拿它作为本轮执行结果。
                final_state = payload
    except Exception as exc:
        # 图执行异常时，额外落一条错误事件，方便后续按 turn/run 回溯问题。
        await host_adapter.on_error(
            session_id=session_id,
            user_id=user_id,
            turn_id=host_context.turn_id,
            run_id=host_context.run_id,
            stage="langgraph_run",
            request_id=request_id,
            event_id=error_event_id,
            dedupe_key=error_dedupe_key,
            error_message=str(exc),
            content_json={"stage": "langgraph_run"},
        )
        raise

    # 优先使用图运行产出的最终 model_input；如果没有，就退回 recall 阶段拼好的输入。
    trace.final_model_input = final_state.get("model_input", host_context.model_input)

    # 最终回答和 extract 入队结果也一起挂进 trace，方便整轮回放。
    trace.assistant_output = final_state.get("assistant_output", "")
    trace.agent_stream_fallback_used = bool(final_state.get("agent_stream_fallback_used"))
    trace.agent_llm_output_warnings = final_state.get("agent_llm_output_warnings", [])
    trace.agent_llm_output_raw_shapes = final_state.get("agent_llm_output_raw_shapes", [])
    trace.tool_results = final_state.get("tool_results", [])
    trace.final_agent_messages = final_state.get("agent_messages", [])
    trace.extract_enqueue_result = final_state.get("extract_job_id")

    # HostTurnContext 是运行时对象，不适合塞给 Streamlit JSON 面板；页面需要的内容已经在 trace 中。
    final_state.pop("host_context", None)

    # 把模型路由配置和最新 trace 挂到 final_state，供 Streamlit 页面直接读取。
    final_state["model_routes"] = get_all_text_model_configs()
    final_state["latest_trace"] = trace_to_dict(trace)

    return final_state, trace


async def run_graph_turn_stream(
    *,
    session_id: str,
    user_id: str,
    user_input: str,
    request_id: str | None = None,
    turn_id: str | None = None,
    run_id: str | None = None,
    user_event_id: str | None = None,
    user_dedupe_key: str | None = None,
    assistant_event_id: str | None = None,
    assistant_dedupe_key: str | None = None,
    error_event_id: str | None = None,
    error_dedupe_key: str | None = None,
    on_token: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], DemoTrace]:
    """通过真实 Streamable HTTP MCP 协议运行一轮 Demo 对话。"""

    # Demo 固定使用 MCP；Python 直连接入仍由 app.adapters 下的公共适配器提供，
    # 不再作为观察台的可选执行路径。HTTP Server 由独立进程提供。
    from demo.mcp_client import MCPHostAdapter, MCPMemoService, MemoMCPClient

    async with MemoMCPClient() as mcp_client:
        mcp_service = MCPMemoService(mcp_client)
        host_adapter = MCPHostAdapter(mcp_client)
        final_state, trace = await _run_graph_turn_stream_with_runtime(
            memo_service=mcp_service,
            host_adapter=host_adapter,
            session_id=session_id,
            user_id=user_id,
            user_input=user_input,
            request_id=request_id,
            turn_id=turn_id,
            run_id=run_id,
            user_event_id=user_event_id,
            user_dedupe_key=user_dedupe_key,
            assistant_event_id=assistant_event_id,
            assistant_dedupe_key=assistant_dedupe_key,
            error_event_id=error_event_id,
            error_dedupe_key=error_dedupe_key,
            attachment_refs=None,
            on_token=on_token,
        )
        trace.mcp_calls = list(mcp_client.calls)
        trace.mcp_tool_names = list(mcp_client.tool_names)
        final_state["memo_transport"] = "mcp_streamable_http"
        final_state["mcp_calls"] = trace.mcp_calls
        final_state["mcp_tool_names"] = trace.mcp_tool_names
        final_state["latest_trace"] = trace_to_dict(trace)
        return final_state, trace


async def run_demo_script_stream(
    *,
    session_id: str,
    user_id: str,
    prompts: list[str],
    on_token: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """顺序跑一组测试脚本，便于在页面里做多轮回放。"""
    results: list[dict[str, Any]] = []
    for prompt in prompts:
        turn_keys = build_demo_turn_keys(session_id)
        final_state, _ = await run_graph_turn_stream(
            session_id=session_id,
            user_id=user_id,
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
        results.append(final_state)
    return results
