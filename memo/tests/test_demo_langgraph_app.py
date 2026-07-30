"""Demo LangGraph 主链测试：确保 demo 只是 HostAdapter 的调用方。"""

import asyncio
from types import SimpleNamespace

import pytest

from app.adapters.host_adapter import HostTurnContext
from app.memo.kernel import CaptureRecord
from demo import langgraph_app
from demo.state import empty_trace


def _fake_recall_result() -> SimpleNamespace:
    """构造 Demo trace 所需的最小 recall 结果。"""

    return SimpleNamespace(
        model_input="[相关长期记忆]\n- 用户偏好中文注释。\n\n[当前用户输入]\n你好",
        recalled_memories=[],
        recalled_scenarios=[],
        recalled_persona=None,
        recalled_summaries=[],
        recalled_conversations=[],
        vector_hits=[],
        summary_vector_hits=[],
        raw_vector_hits=[],
        keyword_hits=[],
        fused_hits=[],
        recall_trace_path=None,
        recall_route="persona_query",
        recall_quality="strong",
        used_fallback=False,
        covered_topics=["中文注释"],
        dropped_memory_ids=[],
        dropped_summary_event_ids=[],
        dropped_raw_chunk_keys=[],
        recall_trace={"drop_reasons": {}, "decision_summary": {}, "context_budget_summary": {}},
        persona_context_text="[稳定用户画像]\n用户偏好中文注释。",
        scenario_context_text="",
        memory_context_text="[相关长期记忆]\n- 用户偏好中文注释。",
        summary_context_text="",
        task_context_text="",
        task_context_refs=[],
        raw_chunk_context_text="",
        conversation_context_text="",
        stable_context_text="[稳定用户画像]\n用户偏好中文注释。",
    )


class _FakeStream:
    """模拟 OpenAI-compatible 的异步流式返回。"""

    def __init__(self, tokens: list[str]):
        self._tokens = tokens

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._tokens:
            raise StopAsyncIteration
        token = self._tokens.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=token))])


class _EmptyFakeStream:
    """模拟只返回空 delta 的流式响应，用来覆盖模型兼容兜底。"""

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class _HangingFakeStream:
    """模拟网关流式连接一直不结束。"""

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(1)
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="迟到 token"))])


class _SlowButAliveFakeStream:
    """模拟持续吐 token 的长回答，不应被总时长误杀。"""

    def __init__(self):
        self._tokens = ["长", "回", "答"]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._tokens:
            raise StopAsyncIteration
        await asyncio.sleep(0.01)
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=self._tokens.pop(0)))])


def test_memo_tool_schemas_include_precise_drilldown_tools():
    """Demo OpenAI-compatible schema 应暴露精确下钻工具，让模型能按 id 回源。"""

    tool_names = {item["function"]["name"] for item in langgraph_app._memo_tool_schemas()}

    assert {
        "memo_memory_search",
        "memo_conversation_search",
        "memo_trace_search",
        "memo_drill_down_memory",
        "memo_drill_down_scenario",
        "memo_drill_down_persona",
        "memo_drill_down_event",
        "memo_drill_down_attachment",
    }.issubset(tool_names)


@pytest.mark.asyncio
async def test_demo_always_uses_streamable_http_mcp_and_keeps_model_input(monkeypatch):
    """Demo 应固定使用 MCP，并把 before_turn 的 model_input 交给同一条图。"""

    from demo import mcp_client as mcp_client_module

    class FakeMCPClient:
        def __init__(self):
            self.calls = [{"operation": "list_tools", "ok": True}]
            self.tool_names = [
                "memo_before_turn",
                "memo_after_turn",
                "memo_memory_search",
                "memo_conversation_search",
                "memo_drill_down_memory",
            ]

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def call_tool(self, name, arguments):
            self.calls.append({"operation": "call_tool", "tool_name": name, "arguments": arguments, "ok": True})
            if name == "memo_before_turn":
                return {
                    "context_key": "ctx-1",
                    "session_id": arguments["session_id"],
                    "user_id": arguments["user_id"],
                    "turn_id": "turn-1",
                    "run_id": "run-1",
                    "model_input": "[MCP memory]\nhello",
                    "recall": {},
                    "user_record": {"event_id": "evt-1", "event_sql_id": 1, "status": "done"},
                }
            if name == "memo_after_turn":
                return {
                    "event_id": "evt-2",
                    "event_sql_id": 2,
                    "event_type": "assistant_message",
                    "status": "done",
                    "conversation_id": 22,
                    "extract_job_id": "job-1",
                }
            raise AssertionError(name)

    seen_runtime_kwargs = {}

    async def fake_run_with_runtime(*, host_adapter, session_id, user_id, user_input, **kwargs):
        seen_runtime_kwargs.update(kwargs)
        context = await host_adapter.before_model_call(
            session_id=session_id,
            user_id=user_id,
            user_input=user_input,
            request_id=kwargs.get("request_id"),
            turn_id=kwargs.get("turn_id"),
            run_id=kwargs.get("run_id"),
            event_id=kwargs.get("user_event_id"),
            dedupe_key=kwargs.get("user_dedupe_key"),
        )
        record = await host_adapter.after_model_call(
            context=context,
            assistant_output="world",
            request_id=kwargs.get("request_id"),
            event_id=kwargs.get("assistant_event_id"),
            dedupe_key=kwargs.get("assistant_dedupe_key"),
        )
        trace = empty_trace(user_input)
        trace.final_model_input = context.model_input
        trace.assistant_output = "world"
        trace.extract_enqueue_result = record.extract_job_id
        return {"model_input": context.model_input, "assistant_output": "world"}, trace

    monkeypatch.setattr(mcp_client_module, "MemoMCPClient", FakeMCPClient)
    monkeypatch.setattr(langgraph_app, "_run_graph_turn_stream_with_runtime", fake_run_with_runtime)

    final_state, trace = await langgraph_app.run_graph_turn_stream(
        session_id="s1",
        user_id="u1",
        user_input="hello",
        request_id="req-1",
        turn_id="turn-1",
        run_id="run-1",
        user_event_id="evt-user-1",
        user_dedupe_key="user-1",
        assistant_event_id="evt-assistant-1",
        assistant_dedupe_key="assistant-1",
        error_event_id="evt-error-1",
        error_dedupe_key="error-1",
    )

    assert final_state["memo_transport"] == "mcp_streamable_http"
    assert final_state["model_input"] == "[MCP memory]\nhello"
    assert trace.final_model_input == "[MCP memory]\nhello"
    assert trace.extract_enqueue_result == "job-1"
    assert seen_runtime_kwargs["user_event_id"] == "evt-user-1"
    assert seen_runtime_kwargs["assistant_event_id"] == "evt-assistant-1"
    assert [item.get("tool_name") for item in trace.mcp_calls if item.get("tool_name")] == [
        "memo_before_turn",
        "memo_after_turn",
    ]


@pytest.mark.asyncio
async def test_demo_graph_runtime_uses_injected_host_adapter(monkeypatch):
    """内部图 runtime 应通过注入的 HostAdapter 做 before/after，不重复定义 capture 语义。"""

    calls: list[tuple[str, dict]] = []

    class FakeHostAdapter:
        def __init__(self, memo_service):
            self.memo_service = memo_service

        async def before_model_call(self, **kwargs):
            calls.append(("before_model_call", kwargs))
            # demo 测试里只关心 HostAdapter 接线是否正确，不重复测真实 recall 逻辑。
            return HostTurnContext(
                session_id=kwargs["session_id"],
                user_id=kwargs["user_id"],
                user_input=kwargs["user_input"],
                turn_id="turn-1",
                run_id="run-1",
                model_input="[当前用户输入]\n你好",
                recall_result=_fake_recall_result(),
                user_record=CaptureRecord(event=SimpleNamespace(id=1, event_id="evt-user"), conversation=None),
            )

        async def after_model_call(
            self,
            *,
            context,
            assistant_output,
            status="done",
            request_id=None,
            event_id=None,
            dedupe_key=None,
        ):
            calls.append(
                (
                    "after_model_call",
                    {
                        "turn_id": context.turn_id,
                        "assistant_output": assistant_output,
                        "status": status,
                        "request_id": request_id,
                        "event_id": event_id,
                        "dedupe_key": dedupe_key,
                    },
                )
            )
            return CaptureRecord(
                event=SimpleNamespace(id=2, event_id="evt-assistant"),
                conversation=SimpleNamespace(id=22),
                extract_job_id="job-extract-1",
            )

        async def on_error(self, **kwargs):
            calls.append(("on_error", kwargs))
            return CaptureRecord(event=SimpleNamespace(id=3, event_id="evt-error"), conversation=None)

    class FakeMemoService:
        async def enqueue_extract_l1(self, *, session_id, user_id):
            calls.append(("enqueue_extract_l1", {"session_id": session_id, "user_id": user_id}))
            return "job-extract-1"

    async def fake_run_agent_node(state, *, memo_service=None, host_adapter=None):
        calls.append(("agent_node", {"model_input": state["model_input"]}))
        return {
            "assistant_output": "好的，我会继续用中文注释。",
            "tool_results": [{"tool_name": "memo_memory_search", "result": {"items": []}}],
        }

    monkeypatch.setattr(langgraph_app, "_run_agent_node", fake_run_agent_node)
    monkeypatch.setattr(langgraph_app, "get_all_text_model_configs", lambda: {"agent_chat": {"model": "fake"}})

    fake_service = FakeMemoService()
    final_state, trace = await langgraph_app._run_graph_turn_stream_with_runtime(
        memo_service=fake_service,
        host_adapter=FakeHostAdapter(fake_service),
        session_id="s1",
        user_id="u1",
        user_input="你好",
        request_id="req-external",
        turn_id="turn-external",
        run_id="run-external",
        user_event_id="evt-user-external",
        user_dedupe_key="user-external",
        assistant_event_id="evt-assistant-external",
        assistant_dedupe_key="assistant-external",
    )

    # 顺序上必须是 before -> agent_node -> after；L1 是否入队由 capture 阶段的主
    # pipeline 阈值决定，demo graph 不能再无条件追加 extract 节点。
    assert calls[0][0] == "before_model_call"
    assert ("agent_node", {"model_input": "[当前用户输入]\n你好"}) in calls
    assert calls[-1][0] == "after_model_call"
    assert "host_context" not in final_state
    assert final_state["assistant_output"] == "好的，我会继续用中文注释。"
    assert final_state["tool_results"][0]["tool_name"] == "memo_memory_search"
    assert final_state["extract_job_id"] == "job-extract-1"
    assert trace.final_model_input == "[当前用户输入]\n你好"
    assert trace.assistant_output == "好的，我会继续用中文注释。"
    assert trace.tool_results[0]["tool_name"] == "memo_memory_search"
    before_kwargs = next(kwargs for name, kwargs in calls if name == "before_model_call")
    after_kwargs = next(kwargs for name, kwargs in calls if name == "after_model_call")
    assert before_kwargs["event_id"] == "evt-user-external"
    assert before_kwargs["dedupe_key"] == "user-external"
    assert after_kwargs["event_id"] == "evt-assistant-external"
    assert after_kwargs["dedupe_key"] == "assistant-external"


@pytest.mark.asyncio
async def test_run_agent_node_executes_memo_tool_loop(monkeypatch):
    """模型请求 memo tool 时，Demo agent 应执行工具并把结果作为证据继续生成。"""

    calls: list[tuple[str, dict]] = []

    class FakeCompletions:
        def __init__(self):
            self.stream_messages = None

        async def create(self, **kwargs):
            if kwargs.get("stream") is False:
                # 第一轮非流式返回 tool call，模拟模型先要求查 memo 工具再继续作答。
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                tool_calls=[
                                    SimpleNamespace(
                                        id="tool-call-1",
                                        function=SimpleNamespace(
                                            name="memo_memory_search",
                                            arguments='{"query":"中文注释","limit":1}',
                                        ),
                                    )
                                ]
                            )
                        )
                    ]
                )
            self.stream_messages = kwargs["messages"]
            return _FakeStream(["最终", "回答"])

    class FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    class FakeMemoService:
        async def memory_search(self, *, user_id, session_id, query, limit):
            calls.append(("memory_search", {"user_id": user_id, "session_id": session_id, "query": query, "limit": limit}))
            return {"tool": "memo_memory_search", "items": [{"content": "用户偏好中文注释"}]}

        async def conversation_search(self, **kwargs):
            return {"tool": "memo_conversation_search", "items": []}

        async def trace_search(self, **kwargs):
            return {"tool": "memo_trace_search", "items": []}

    class FakeHostAdapter:
        async def on_tool_call(self, **kwargs):
            calls.append(("on_tool_call", {"tool_name": kwargs["tool_name"], "payload": kwargs["payload"]}))

        async def on_tool_result(self, **kwargs):
            calls.append(("on_tool_result", {"tool_name": kwargs["tool_name"], "payload": kwargs["payload"]}))

    fake_client = FakeClient()
    monkeypatch.setattr(langgraph_app, "get_text_model_client", lambda task: fake_client)
    monkeypatch.setattr(langgraph_app, "get_text_model_config", lambda task: SimpleNamespace(model="fake-model"))

    host_context = HostTurnContext(
        session_id="s1",
        user_id="u1",
        user_input="你记得我的偏好吗？",
        turn_id="turn-1",
        run_id="run-1",
        model_input="[当前用户输入]\n你记得我的偏好吗？",
        recall_result=_fake_recall_result(),
        user_record=CaptureRecord(event=SimpleNamespace(id=1, event_id="evt-user"), conversation=None),
    )

    result = await langgraph_app._run_agent_node(
        {"model_input": host_context.model_input, "host_context": host_context},
        memo_service=FakeMemoService(),
        host_adapter=FakeHostAdapter(),
    )

    # 核心验证：tool call 被记账、工具真实执行、tool result 回填消息列表，最后模型继续流式回答。
    assert result["assistant_output"] == "最终回答"
    assert result["tool_results"][0]["tool_name"] == "memo_memory_search"
    assert calls[0] == ("on_tool_call", {"tool_name": "memo_memory_search", "payload": {"query": "中文注释", "limit": 1}})
    assert calls[1][0] == "memory_search"
    assert calls[2][0] == "on_tool_result"
    assert any(message["role"] == "tool" for message in fake_client.chat.completions.stream_messages)


@pytest.mark.asyncio
async def test_run_agent_node_falls_back_when_stream_has_no_content(monkeypatch):
    """模型流式接口没有 content 时，应非流式兜底，避免页面和 capture 保存空回答。"""

    class FakeCompletions:
        async def create(self, **kwargs):
            if kwargs.get("stream") is True:
                return _EmptyFakeStream()
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="非流式兜底回答"))])

    class FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(langgraph_app, "get_text_model_client", lambda task: FakeClient())
    monkeypatch.setattr(langgraph_app, "get_text_model_config", lambda task: SimpleNamespace(model="fake-model"))

    result = await langgraph_app._run_agent_node({"model_input": "[当前用户输入]\n你好"})

    assert result["assistant_output"] == "非流式兜底回答"
    assert result["agent_stream_fallback_used"] is True


@pytest.mark.asyncio
async def test_run_agent_node_falls_back_when_stream_times_out(monkeypatch):
    """模型流式连接卡住时，应超时转非流式，避免 Streamlit 一直等待。"""

    class FakeCompletions:
        async def create(self, **kwargs):
            if kwargs.get("stream") is True:
                return _HangingFakeStream()
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="超时后的非流式回答"))])

    class FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(langgraph_app, "AGENT_STREAM_IDLE_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(langgraph_app, "get_text_model_client", lambda task: FakeClient())
    monkeypatch.setattr(langgraph_app, "get_text_model_config", lambda task: SimpleNamespace(model="fake-model"))

    result = await langgraph_app._run_agent_node({"model_input": "[当前用户输入]\n你好"})

    assert result["assistant_output"] == "超时后的非流式回答"
    assert result["agent_stream_fallback_used"] is True
    assert "stream_idle_timeout" in result["agent_llm_output_warnings"]


@pytest.mark.asyncio
async def test_run_agent_node_does_not_timeout_while_stream_is_alive(monkeypatch):
    """只要流式连接持续吐 token，就不应该按总时长打断。"""

    class FakeCompletions:
        async def create(self, **kwargs):
            if kwargs.get("stream") is True:
                return _SlowButAliveFakeStream()
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="不应该用到兜底"))])

    class FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(langgraph_app, "AGENT_STREAM_IDLE_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(langgraph_app, "get_text_model_client", lambda task: FakeClient())
    monkeypatch.setattr(langgraph_app, "get_text_model_config", lambda task: SimpleNamespace(model="fake-model"))

    result = await langgraph_app._run_agent_node({"model_input": "[当前用户输入]\n你好"})

    assert result["assistant_output"] == "长回答"
    assert result["agent_stream_fallback_used"] is False
    assert "stream_idle_timeout" not in result["agent_llm_output_warnings"]
