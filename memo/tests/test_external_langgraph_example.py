"""外部 LangGraph agent 示例测试：确保示例不依赖 Streamlit demo。"""

from types import SimpleNamespace

import pytest

from app.adapters.host_adapter import HostTurnContext
from app.memo.kernel import CaptureRecord
from examples.external_langgraph_agent import build_external_agent_graph
from examples.external_langgraph_agent import run_external_turn


class FakeMemoService:
    """最小服务替身，只验证外部示例的接入顺序。"""

    pass


class FakeAdapter:
    """替代 LangGraphMemoAdapter，避免测试触碰真实 MySQL / Redis。"""

    def __init__(self, memo_service=None):
        self.memo_service = memo_service
        self.calls: list[tuple[str, dict]] = []

    async def before_model_state(self, *, session_id, user_id, user_input):
        self.calls.append(("before_model_state", {"session_id": session_id, "user_id": user_id, "user_input": user_input}))
        # 用最小 recall_result / host_context 替身模拟真实 before_model_state 输出，
        # 重点验证示例图的接线顺序，而不是 memo 内部召回逻辑。
        recall_result = SimpleNamespace(
            model_input="[稳定用户画像]\n用户偏好中文注释。\n\n[当前用户输入]\n" + user_input,
            recall_route="persona_query",
            recall_quality="strong",
            used_fallback=False,
            covered_topics=[],
            dropped_memory_ids=[],
            dropped_summary_event_ids=[],
            dropped_raw_chunk_keys=[],
            recall_trace={},
        )
        host_context = HostTurnContext(
            session_id=session_id,
            user_id=user_id,
            user_input=user_input,
            turn_id="turn-example",
            run_id="run-example",
            model_input=recall_result.model_input,
            recall_result=recall_result,
            user_record=CaptureRecord(event=SimpleNamespace(id=1, event_id="evt-user"), conversation=None),
        )
        return {
            "session_id": session_id,
            "user_id": user_id,
            "user_input": user_input,
            "model_input": recall_result.model_input,
            "host_context": host_context,
        }

    def build_capture_node(self):
        async def _node(state):
            self.calls.append(("capture", {"assistant_output": state["assistant_output"]}))
            # capture 节点只回填最小结果，确保图能继续流到 extract。
            return {**state, "captured_turn_ids": [10]}

        return _node

    def build_extract_node(self, *, enqueue=True):
        async def _node(state):
            self.calls.append(("extract", {"enqueue": enqueue}))
            # extract 这里不跑真实队列，只返回一个假 job id 证明节点被执行到了。
            return {**state, "extract_job_id": "job-example"}

        return _node


@pytest.mark.asyncio
async def test_external_langgraph_example_graph_runs_without_demo_package():
    """示例图应只依赖 app.memo adapter，不需要 Streamlit demo 主链。"""

    adapter = FakeAdapter()
    initial_state = await adapter.before_model_state(
        session_id="s1",
        user_id="u1",
        user_input="你记得我的偏好吗？",
    )
    graph = build_external_agent_graph(adapter)

    final_state = await graph.ainvoke(initial_state)

    # 关键检查是图顺序：before_model_state 在图外，图内只跑 model -> capture -> extract。
    assert final_state["latest_answer_source"] == "external_langgraph_agent"
    assert "外部 LangGraph agent" in final_state["assistant_output"]
    assert final_state["captured_turn_ids"] == [10]
    assert final_state["extract_job_id"] == "job-example"
    assert [call[0] for call in adapter.calls] == ["before_model_state", "capture", "extract"]


@pytest.mark.asyncio
async def test_run_external_turn_uses_langgraph_memo_adapter(monkeypatch):
    """run_external_turn 应创建 LangGraphMemoAdapter，并返回去掉 host_context 的最终 state。"""

    created_adapters: list[FakeAdapter] = []

    def fake_adapter_factory(memo_service=None):
        adapter = FakeAdapter(memo_service=memo_service)
        created_adapters.append(adapter)
        return adapter

    monkeypatch.setattr("examples.external_langgraph_agent.LangGraphMemoAdapter", fake_adapter_factory)

    final_state = await run_external_turn(
        memo_service=FakeMemoService(),
        session_id="s1",
        user_id="u1",
        user_input="请按我的偏好回答",
    )

    # run_external_turn 对外不应泄漏 host_context 这种内部运行时对象。
    assert created_adapters
    assert final_state["extract_job_id"] == "job-example"
    assert "host_context" not in final_state
