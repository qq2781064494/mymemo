"""LangGraph 记忆节点测试。"""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from app.adapters.host_adapter import HostTurnContext
from app.memo.kernel import CaptureRecord
from app.adapters.langgraph import LangGraphMemoAdapter
from app.adapters.langgraph import capture_node
from app.adapters.langgraph import build_memo_langgraph_tools
from app.adapters.langgraph import extract_node
from app.adapters.langgraph import recall_node
from app.adapters.langgraph import state_from_host_context
from app.memo.types import ExtractResult
from app.memo.types import RecallResult


@dataclass
class FakeConversation:
    """测试用对话记录对象。"""

    id: int


@dataclass
class FakeMemory:
    """测试用记忆对象。"""

    content: str


class FakeMemoService:
    """测试用 memo service，避免依赖真实数据库。"""

    def __init__(self):
        self.capture_calls = []
        self.extract_calls = []
        self.enqueue_calls = []
        self.recall_calls = []
        self.tool_calls = []

    async def recall(self, session_id: str, query: str, user_id: str, limit: int = 5, turn_id: str | None = None, run_id: str | None = None):
        self.recall_calls.append((session_id, user_id, query, limit))
        # 这里返回一份尽量完整的 RecallResult 假对象，让节点测试覆盖 persona /
        # scenario / task context / trace 等多个注入分支。
        memories = [FakeMemory(content="用户偏好先做本地模块。")]
        return RecallResult(
            recall_route="persona_query",
            recall_quality="strong",
            used_fallback=False,
            covered_topics=["中文", "本地模块"],
            dropped_memory_ids=[99],
            dropped_summary_event_ids=[],
            dropped_raw_chunk_keys=[],
            ephemeral_memories=memories,
            recalled_memories=memories,
            recalled_scenarios=[],
            recalled_persona=None,
            recalled_summaries=[],
            recalled_conversations=[],
            recalled_summary_event_ids=[],
            recalled_memory_ids=[],
            recalled_scenario_ids=[],
            recalled_persona_ids=[],
            recalled_conversation_ids=[],
            vector_hits=[],
            summary_vector_hits=[],
            raw_vector_hits=[],
            memory_context_text="[相关长期记忆]\n- 用户偏好先做本地模块。",
            persona_context_text="[稳定用户画像]\n偏好简洁说明。",
            scenario_context_text="[相关场景]\n- 本地模块: 先做轻量方案。",
            summary_context_text="",
            task_context_text="[相关短期任务上下文]\n- node_id=n1 label=tool ref=/tmp/ref.md",
            task_context_refs=[{"node_id": "n1", "ref_path": "/tmp/ref.md"}],
            raw_chunk_context_text="",
            conversation_context_text="",
            stable_context_text="[稳定用户画像]\n偏好简洁说明。\n\n[相关场景]\n- 本地模块: 先做轻量方案。",
            model_input="[稳定用户画像]\n偏好简洁说明。\n\n[相关场景]\n- 本地模块: 先做轻量方案。\n\n[相关长期记忆]\n- 用户偏好先做本地模块。\n\n[当前用户输入]\n我现在应该先做什么",
            recall_trace={
                "drop_reasons": {"memories": [{"memory_id": 99, "reason": "covered_by_persona_or_scenario"}]},
                "decision_summary": {"route": "persona_query", "lane_counts": {"vector": 1, "keyword": 0, "fused": 1}},
            },
        )

    async def capture_assistant_message(self, *, session_id: str, user_id: str, content: str, turn_id: str, run_id: str | None = None):
        self.capture_calls.append((session_id, user_id, turn_id, content, run_id))
        return type("Record", (), {"conversation": FakeConversation(id=2)})()

    async def extract_l1(self, session_id: str, user_id: str):
        self.extract_calls.append((session_id, user_id))
        return ExtractResult(
            session_id=session_id,
            user_id=user_id,
            source_message_count=2,
            extracted_count=1,
            inserted_count=1,
            skipped_count=0,
            status="done",
        )

    async def enqueue_extract_l1(self, session_id: str, user_id: str):
        self.enqueue_calls.append((session_id, user_id))
        return "job-123"

    async def memory_search(self, *, user_id: str, query: str, session_id: str | None = None, limit: int = 5):
        self.tool_calls.append(("memory", user_id, session_id, query, limit))
        return {"tool": "memo_memory_search", "items": [{"content": "偏好中文注释"}]}

    async def conversation_search(self, *, user_id: str, query: str, session_id: str | None = None, limit: int = 8):
        self.tool_calls.append(("conversation", user_id, session_id, query, limit))
        return {"tool": "memo_conversation_search", "items": [{"content": "用户原话"}]}

    async def trace_search(self, *, user_id: str, session_id: str, limit: int = 3):
        self.tool_calls.append(("trace", user_id, session_id, "", limit))
        return {"tool": "memo_trace_search", "items": [{"preview": "trace"}]}

    async def drill_down_memory(self, *, user_id: str, memory_id: int):
        self.tool_calls.append(("drill_memory", user_id, None, memory_id, 0))
        return {"tool": "memo_drill_down_memory", "memory": {"memory_id": memory_id}}

    async def drill_down_scenario(self, *, user_id: str, scenario_id: int):
        self.tool_calls.append(("drill_scenario", user_id, None, scenario_id, 0))
        return {"tool": "memo_drill_down_scenario", "scenario": {"scenario_id": scenario_id}}

    async def scenario_timeline(self, *, user_id: str, scenario_id: int | None = None, session_id: str | None = None, limit: int = 20):
        self.tool_calls.append(("scenario_timeline", user_id, session_id, scenario_id, limit))
        return {"tool": "memo_scenario_timeline", "scenario_id": scenario_id}

    async def drill_down_persona(self, *, user_id: str, persona_id: int | None = None):
        self.tool_calls.append(("drill_persona", user_id, None, persona_id, 0))
        return {"tool": "memo_drill_down_persona", "persona": {"persona_id": persona_id}}

    async def drill_down_event(self, *, user_id: str, event_id: int | str):
        self.tool_calls.append(("drill_event", user_id, None, event_id, 0))
        return {"tool": "memo_drill_down_event", "event": {"event_id": event_id}}

    async def drill_down_attachment(self, *, user_id: str, attachment_id: int | str):
        self.tool_calls.append(("drill_attachment", user_id, None, attachment_id, 0))
        return {"tool": "memo_drill_down_attachment", "attachment": {"attachment_id": attachment_id}}

    async def drill_down_task_node(self, *, user_id: str, session_id: str, node_id: str, preview_chars: int = 6000):
        self.tool_calls.append(("drill_task_node", user_id, session_id, node_id, preview_chars))
        return {"tool": "memo_drill_down_task_node", "node": {"node_id": node_id}}


@pytest.mark.asyncio
async def test_recall_node_writes_memory_context_and_model_input():
    """recall 节点应把召回结果和注入后的输入写回 state。"""
    service = FakeMemoService()
    state = {"session_id": "s1", "user_id": "u1", "user_input": "我现在应该先做什么"}
    updated = await recall_node(state, service)
    # recall_node 的职责不是只回 memory 列表，而是把各层 context 和最终 model_input
    # 一并写回 state。
    assert service.recall_calls == [("s1", "u1", "我现在应该先做什么", 5)]
    assert updated["recalled_memories"]
    assert updated["recall_route"] == "persona_query"
    assert updated["recall_quality"] == "strong"
    assert updated["drop_reasons"]["memories"][0]["reason"] == "covered_by_persona_or_scenario"
    assert updated["recall_decision_summary"]["lane_counts"]["fused"] == 1
    assert "[相关长期记忆]" in updated["memory_context_text"]
    assert "[稳定用户画像]" in updated["persona_context_text"]
    assert "[相关场景]" in updated["scenario_context_text"]
    assert "node_id=n1" in updated["task_context_text"]
    assert updated["task_context_refs"][0]["node_id"] == "n1"
    assert "[当前用户输入]" in updated["model_input"]


@pytest.mark.asyncio
async def test_capture_node_writes_captured_turn_ids():
    """capture 节点应把一轮消息落库结果写回 state。"""
    service = FakeMemoService()
    state = {"session_id": "s1", "user_id": "u1", "turn_id": "turn-1", "run_id": "run-1", "user_input": "你好", "assistant_output": "你好，我来帮你"}
    updated = await capture_node(state, service)
    # capture_node 只关心 assistant 落库结果，并把 conversation id 写成后续可追踪的 turn ids。
    assert service.capture_calls == [("s1", "u1", "turn-1", "你好，我来帮你", "run-1")]
    assert updated["captured_turn_ids"] == [2]


@pytest.mark.asyncio
async def test_extract_node_returns_extract_result_in_sync_mode():
    """extract 节点同步模式应写回 ExtractResult。"""
    service = FakeMemoService()
    state = {"session_id": "s1", "user_id": "u1"}
    updated = await extract_node(state, service, enqueue=False)
    assert service.extract_calls == [("s1", "u1")]
    assert updated["extract_result"].inserted_count == 1


@pytest.mark.asyncio
async def test_extract_node_returns_job_id_in_enqueue_mode():
    """extract 节点异步模式应写回 job id。"""
    service = FakeMemoService()
    state = {"session_id": "s1", "user_id": "u1"}
    updated = await extract_node(state, service, enqueue=True)
    # enqueue 模式不应同步跑提取，只返回 job id 供外层状态机继续记录。
    assert service.enqueue_calls == [("s1", "u1")]
    assert updated["extract_job_id"] == "job-123"


@pytest.mark.asyncio
async def test_build_memo_langgraph_tools_wraps_service_methods():
    """LangGraph 工具应闭包绑定 user/session，并调用 MemoService 查询接口。"""
    service = FakeMemoService()
    tools = build_memo_langgraph_tools(service, user_id="u1", session_id="s1")
    tools_by_name = {tool.name: tool for tool in tools}

    # 这里锁住暴露给 LangGraph 的完整工具集，避免某个 drill-down 工具被无意删掉。
    assert set(tools_by_name) == {
        "memo_memory_search",
        "memo_conversation_search",
        "memo_trace_search",
        "memo_drill_down_memory",
        "memo_drill_down_scenario",
        "memo_scenario_timeline",
        "memo_drill_down_persona",
        "memo_drill_down_event",
        "memo_drill_down_attachment",
        "memo_drill_down_task_node",
    }

    memory_result = await tools_by_name["memo_memory_search"].ainvoke({"query": "中文注释", "limit": 2})
    conversation_result = await tools_by_name["memo_conversation_search"].ainvoke({"query": "原话"})
    trace_result = await tools_by_name["memo_trace_search"].ainvoke({"limit": 1})
    drill_memory_result = await tools_by_name["memo_drill_down_memory"].ainvoke({"memory_id": 1})
    scenario_timeline_result = await tools_by_name["memo_scenario_timeline"].ainvoke({"scenario_id": 3, "limit": 9})
    drill_event_result = await tools_by_name["memo_drill_down_event"].ainvoke({"event_id": "10"})
    drill_task_node_result = await tools_by_name["memo_drill_down_task_node"].ainvoke({"node_id": "node-1", "preview_chars": 100})

    # 服务调用记录证明这些工具都正确闭包绑定了 user_id/session_id。
    assert memory_result["tool"] == "memo_memory_search"
    assert conversation_result["tool"] == "memo_conversation_search"
    assert trace_result["tool"] == "memo_trace_search"
    assert drill_memory_result["tool"] == "memo_drill_down_memory"
    assert scenario_timeline_result["tool"] == "memo_scenario_timeline"
    assert drill_event_result["tool"] == "memo_drill_down_event"
    assert drill_task_node_result["tool"] == "memo_drill_down_task_node"
    assert service.tool_calls == [
        ("memory", "u1", "s1", "中文注释", 2),
        ("conversation", "u1", "s1", "原话", 8),
        ("trace", "u1", "s1", "", 1),
        ("drill_memory", "u1", None, 1, 0),
        ("scenario_timeline", "u1", "s1", 3, 9),
        ("drill_event", "u1", None, "10", 0),
        ("drill_task_node", "u1", "s1", "node-1", 100),
    ]


@pytest.mark.asyncio
async def test_langgraph_memo_adapter_builds_reusable_state_and_nodes():
    """外部 LangGraph 项目可直接复用 Adapter，不需要依赖 Streamlit demo。"""

    service = FakeMemoService()
    host_calls: list[tuple[str, dict]] = []

    class FakeHostAdapter:
        async def before_model_call(self, **kwargs):
            host_calls.append(("before_model_call", kwargs))
            recall_result = await service.recall(
                session_id=kwargs["session_id"],
                user_id=kwargs["user_id"],
                query=kwargs["user_input"],
                limit=kwargs["recall_limit"],
                turn_id=kwargs.get("turn_id") or "turn-adapter",
                run_id=kwargs.get("run_id") or "run-adapter",
            )
            return HostTurnContext(
                session_id=kwargs["session_id"],
                user_id=kwargs["user_id"],
                user_input=kwargs["user_input"],
                turn_id=kwargs.get("turn_id") or "turn-adapter",
                run_id=kwargs.get("run_id") or "run-adapter",
                model_input=recall_result.model_input,
                recall_result=recall_result,
                user_record=CaptureRecord(event=SimpleNamespace(id=1, event_id="evt-user"), conversation=None),
            )

        async def after_model_call(self, *, context, assistant_output):
            host_calls.append(("after_model_call", {"turn_id": context.turn_id, "assistant_output": assistant_output}))
            return CaptureRecord(
                event=SimpleNamespace(id=2, event_id="evt-assistant"),
                conversation=SimpleNamespace(id=88),
                extract_job_id="job-from-capture",
            )

    adapter = LangGraphMemoAdapter(memo_service=service, host_adapter=FakeHostAdapter())

    state = await adapter.before_model_state(
        session_id="s1",
        user_id="u1",
        user_input="我现在应该先做什么",
        attachment_refs=[{"attachment_id": "att-1"}],
        recall_limit=3,
    )
    assert state["turn_id"] == "turn-adapter"
    assert state["run_id"] == "run-adapter"
    assert state["model_input"].startswith("[稳定用户画像]")
    assert state["task_context_refs"][0]["node_id"] == "n1"
    assert host_calls[0][0] == "before_model_call"
    assert host_calls[0][1]["attachment_refs"] == [{"attachment_id": "att-1"}]
    assert host_calls[0][1]["recall_limit"] == 3

    rebuilt_state = state_from_host_context("我现在应该先做什么", state["host_context"])
    assert rebuilt_state["model_input"] == state["model_input"]
    assert rebuilt_state["recall_route"] == "persona_query"

    capture = adapter.build_capture_node()
    captured = await capture({**state, "assistant_output": "建议先做接入适配。"})
    assert captured["captured_turn_ids"] == [88]
    assert captured["extract_job_id"] == "job-from-capture"
    assert host_calls[-1] == ("after_model_call", {"turn_id": "turn-adapter", "assistant_output": "建议先做接入适配。"})

    extract = adapter.build_extract_node(enqueue=True)
    extracted = await extract(state)
    assert extracted["extract_job_id"] == "job-123"
    assert service.enqueue_calls == [("s1", "u1")]
