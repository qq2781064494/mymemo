"""HostAdapter JSON gateway 示例测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.memo.kernel import CaptureRecord
from examples.host_adapter_gateway import MemoHostGateway


class FakeGatewayAdapter:
    """替代真实 MemoHostAdapter，验证 gateway 只做 JSON 路由。"""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def contract_snapshot(self):
        self.calls.append(("contract", {}))
        return {
            "contract_version": "memo-host-adapter/v1",
            "event_contracts": {"user_message": {"default_dedupe_key": "user_input:{turn_id}"}},
        }

    async def before_model_call(self, **kwargs):
        self.calls.append(("before_model_call", kwargs))
        # gateway 测试里只需要最小上下文快照，重点是确认 JSON 请求被正确转成
        # HostAdapter 生命周期调用。
        return SimpleNamespace(
            session_id=kwargs["session_id"],
            user_id=kwargs["user_id"],
            user_input=kwargs["user_input"],
            turn_id=kwargs.get("turn_id") or "turn-1",
            run_id=kwargs.get("run_id") or "run-1",
            model_input="[当前用户输入]\n" + kwargs["user_input"],
            recall_result=SimpleNamespace(
                recall_route="scenario_query",
                recall_trace_path="recall_traces/u1/s1/trace.md",
                recalled_memory_ids=[1, 2],
            ),
            user_record=CaptureRecord(
                event=SimpleNamespace(event_id="evt-user", id=10, event_type="user_message", status="done"),
                conversation=SimpleNamespace(id=11),
            ),
        )

    async def after_model_call(self, **kwargs):
        self.calls.append(("after_model_call", kwargs))
        return CaptureRecord(
            event=SimpleNamespace(event_id="evt-assistant", id=12, event_type="assistant_message", status="done"),
            conversation=SimpleNamespace(id=13),
        )

    async def on_tool_call(self, **kwargs):
        self.calls.append(("tool_call", kwargs))
        return CaptureRecord(event=SimpleNamespace(event_id="evt-tool-call", id=14, event_type="tool_call", status="done"), conversation=None)

    async def on_tool_result(self, **kwargs):
        self.calls.append(("tool_result", kwargs))
        return CaptureRecord(event=SimpleNamespace(event_id="evt-tool-result", id=15, event_type="tool_result", status="done"), conversation=None)

    async def on_error(self, **kwargs):
        self.calls.append(("error", kwargs))
        return CaptureRecord(event=SimpleNamespace(event_id="evt-error", id=16, event_type="agent_error", status="failed"), conversation=None)


@pytest.mark.asyncio
async def test_gateway_contract_and_turn_lifecycle():
    """gateway 应把非 Python JSON 调用映射到 HostAdapter before/after 生命周期。"""

    adapter = FakeGatewayAdapter()
    gateway = MemoHostGateway(adapter=adapter)

    contract = await gateway.handle({"operation": "contract"})
    before = await gateway.handle(
        {
            "operation": "before_model_call",
            "session_id": "s1",
            "user_id": "u1",
            "user_input": "你记得我的偏好吗？",
            "attachment_refs": [{"attachment_id": "att-1"}],
        }
    )
    context_key = before["result"]["context_key"]
    after = await gateway.handle(
        {
            "operation": "after_model_call",
            "context_key": context_key,
            "assistant_output": "记得。",
        }
    )

    # contract 先验证 gateway 能把静态契约直接透给非 Python 宿主。
    assert contract["result"]["contract_version"] == "memo-host-adapter/v1"
    assert before["ok"] is True
    # before_model_call 应返回 model_input、recall 信息和 user_record，供宿主继续跑模型。
    assert before["result"]["model_input"].startswith("[当前用户输入]")
    assert before["result"]["recall_route"] == "scenario_query"
    assert before["result"]["user_record"]["event_id"] == "evt-user"
    assert after["result"]["event_id"] == "evt-assistant"
    assert adapter.calls[1][0] == "before_model_call"
    assert adapter.calls[1][1]["attachment_refs"] == [{"attachment_id": "att-1"}]
    assert adapter.calls[2][0] == "after_model_call"
    assert adapter.calls[2][1]["assistant_output"] == "记得。"


@pytest.mark.asyncio
async def test_gateway_tool_and_error_operations_use_saved_context():
    """tool_call/tool_result 通过 context_key 找回同一轮 HostTurnContext。"""

    adapter = FakeGatewayAdapter()
    gateway = MemoHostGateway(adapter=adapter)
    before = await gateway.handle(
        {
            "operation": "before_model_call",
            "session_id": "s1",
            "user_id": "u1",
            "user_input": "查资料",
        }
    )
    context_key = before["result"]["context_key"]

    # tool_call / tool_result 都应该通过 context_key 复用同一轮上下文，而不是要求
    # 宿主每次都重新传全量 turn 信息。
    tool_call = await gateway.handle(
        {
            "operation": "tool_call",
            "context_key": context_key,
            "tool_name": "search",
            "tool_run_id": "tool-1",
            "payload": {"query": "memo"},
        }
    )
    tool_result = await gateway.handle(
        {
            "operation": "tool_result",
            "context_key": context_key,
            "tool_name": "search",
            "tool_run_id": "tool-1",
            "payload": {"items": ["result"]},
        }
    )
    error = await gateway.handle(
        {
            "operation": "error",
            "session_id": "s1",
            "user_id": "u1",
            "turn_id": "turn-1",
            "stage": "tool",
            "error_message": "工具超时",
        }
    )

    # error 路径单独传 session/user/turn 信息，证明即使没有 context_key 也能落错误事件。
    assert tool_call["result"]["event_type"] == "tool_call"
    assert tool_result["result"]["event_type"] == "tool_result"
    assert error["result"]["event_type"] == "agent_error"
    assert adapter.calls[-3][1]["tool_run_id"] == "tool-1"
    assert adapter.calls[-1][1]["stage"] == "tool"


@pytest.mark.asyncio
async def test_gateway_reports_missing_context_key():
    """after/tool 操作缺少 context_key 时，应返回可读错误而不是抛出到 HTTP 层。"""

    gateway = MemoHostGateway(adapter=FakeGatewayAdapter())

    response = await gateway.handle(
        {
            "operation": "after_model_call",
            "context_key": "missing",
            "assistant_output": "hello",
        }
    )

    # 对外协议层应该返回结构化错误，而不是把 KeyError/LookupError 直接抛到 HTTP 层。
    assert response["ok"] is False
    assert "context_key 不存在" in response["error"]
