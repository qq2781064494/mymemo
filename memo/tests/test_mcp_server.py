"""memo MCP Server 的工具契约、上下文生命周期和真实 HTTP 协议测试。"""

from __future__ import annotations

from dataclasses import dataclass
import asyncio
import socket
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from app.adapters.host_adapter import HostTurnContext
from app.adapters.mcp_server import MemoMCPRuntime, create_mcp_server
from app.memo.kernel import CaptureRecord


@dataclass
class _Hit:
    doc_type: str = "memory"
    sql_id: int = 1
    event_id: str | None = None
    user_id: str = "u1"
    session_id: str | None = "s1"
    chunk_index: int = 0
    role: str | None = None
    score: float = 0.9
    content_hash: str = "hash"


def _recall_result() -> SimpleNamespace:
    return SimpleNamespace(
        recall_route="fact_query",
        recall_quality="strong",
        used_fallback=False,
        covered_topics=["memo"],
        dropped_memory_ids=[],
        dropped_summary_event_ids=[],
        dropped_raw_chunk_keys=[],
        recalled_memories=[
            SimpleNamespace(
                id=1,
                session_id="s1",
                user_id="u1",
                memory_type="fact",
                content="memo",
                scene_hint=None,
                scene_reason=None,
                priority=80,
                source_refs={},
            )
        ],
        recalled_scenarios=[],
        recalled_persona=None,
        recalled_summaries=[],
        recalled_conversations=[],
        recalled_summary_event_ids=[],
        recalled_memory_ids=[1],
        recalled_scenario_ids=[],
        recalled_persona_ids=[],
        recalled_conversation_ids=[],
        vector_hits=[_Hit()],
        summary_vector_hits=[],
        raw_vector_hits=[],
        keyword_hits=[],
        fused_hits=[_Hit()],
        memory_context_text="memo",
        persona_context_text="",
        scenario_context_text="",
        summary_context_text="",
        task_context_text="",
        task_context_refs=[],
        raw_chunk_context_text="",
        conversation_context_text="",
        stable_context_text="",
        model_input="[memory] memo\n[user] hello",
        recall_trace={"decision_summary": {}},
        recall_trace_path=None,
    )


class _HostAdapter:
    def __init__(self, *, fail_after: bool = False) -> None:
        self.memo_service = SimpleNamespace()
        self.fail_after = fail_after
        self.calls: list[tuple[str, dict]] = []

    async def before_model_call(self, **kwargs):
        self.calls.append(("before", kwargs))
        return HostTurnContext(
            session_id=kwargs["session_id"],
            user_id=kwargs["user_id"],
            user_input=kwargs["user_input"],
            turn_id=kwargs.get("turn_id") or "turn-1",
            run_id=kwargs.get("run_id") or "run-1",
            model_input="[memory] memo\n[user] hello",
            recall_result=_recall_result(),
            user_record=CaptureRecord(
                event=SimpleNamespace(
                    id=1,
                    event_id=kwargs.get("event_id") or "evt-1",
                    event_type="user_message",
                    status="done",
                    request_id=kwargs.get("request_id"),
                    turn_id=kwargs.get("turn_id") or "turn-1",
                    run_id=kwargs.get("run_id") or "run-1",
                    dedupe_key=kwargs.get("dedupe_key") or "user_input:turn-1",
                    content_hash="hash-user",
                )
            ),
        )

    async def after_model_call(self, **kwargs):
        self.calls.append(("after", kwargs))
        if self.fail_after:
            raise RuntimeError("capture failed")
        return CaptureRecord(
            event=SimpleNamespace(
                id=2,
                event_id=kwargs.get("event_id") or "evt-2",
                event_type="assistant_message",
                status="done",
                request_id=kwargs.get("request_id"),
                turn_id=kwargs["context"].turn_id,
                run_id=kwargs["context"].run_id,
                dedupe_key=kwargs.get("dedupe_key") or f"assistant_final:{kwargs['context'].turn_id}",
                content_hash="hash-assistant",
            ),
            conversation=SimpleNamespace(id=22),
            extract_job_id="job-1",
        )


class _OpsService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def memory_search(self, **kwargs):
        self.calls.append(("memory_search", kwargs))
        return {"tool": "memo_memory_search", "items": []}

    async def conversation_search(self, **kwargs):
        self.calls.append(("conversation_search", kwargs))
        return {"tool": "memo_conversation_search", "items": []}

    async def drill_down_memory(self, **kwargs):
        self.calls.append(("drill_down_memory", kwargs))
        return {"tool": "memo_drill_down_memory", "found": False}


@pytest.mark.asyncio
async def test_mcp_runtime_keeps_context_until_after_turn_succeeds():
    host = _HostAdapter()
    runtime = MemoMCPRuntime(host_adapter=host, ops_service=_OpsService())

    before = await runtime.before_turn(user_id="u1", session_id="s1", message="hello")
    assert before["model_input"] == "[memory] memo\n[user] hello"
    assert before["recalled_memory_ids"] == [1]
    assert before["context_key"] in runtime.contexts

    after = await runtime.after_turn(context_key=before["context_key"], assistant_output="world")
    assert after["completed"] is True
    assert after["extract_job_id"] == "job-1"
    assert before["context_key"] not in runtime.contexts

    with pytest.raises(ValueError, match="未知或已完成"):
        await runtime.after_turn(context_key=before["context_key"], assistant_output="again")


@pytest.mark.asyncio
async def test_mcp_runtime_preserves_context_when_after_turn_fails():
    host = _HostAdapter(fail_after=True)
    runtime = MemoMCPRuntime(host_adapter=host, ops_service=_OpsService())
    before = await runtime.before_turn(user_id="u1", session_id="s1", message="hello")

    with pytest.raises(RuntimeError, match="capture failed"):
        await runtime.after_turn(context_key=before["context_key"], assistant_output="world")
    assert before["context_key"] in runtime.contexts


@pytest.mark.asyncio
async def test_mcp_runtime_passes_external_idempotency_keys():
    host = _HostAdapter()
    runtime = MemoMCPRuntime(host_adapter=host, ops_service=_OpsService())

    before = await runtime.before_turn(
        user_id="u1",
        session_id="s1",
        message="hello",
        request_id="req-user",
        turn_id="turn-external",
        run_id="run-external",
        event_id="evt-user-external",
        dedupe_key="user-custom",
    )
    after = await runtime.after_turn(
        context_key=before["context_key"],
        assistant_output="world",
        request_id="req-assistant",
        event_id="evt-assistant-external",
        dedupe_key="assistant-custom",
    )

    assert host.calls[0] == (
        "before",
        {
            "user_id": "u1",
            "session_id": "s1",
            "user_input": "hello",
            "turn_id": "turn-external",
            "run_id": "run-external",
            "request_id": "req-user",
            "event_id": "evt-user-external",
            "dedupe_key": "user-custom",
        },
    )
    assert host.calls[1][0] == "after"
    assert host.calls[1][1]["request_id"] == "req-assistant"
    assert host.calls[1][1]["event_id"] == "evt-assistant-external"
    assert host.calls[1][1]["dedupe_key"] == "assistant-custom"
    assert before["event_id"] == "evt-user-external"
    assert before["request_id"] == "req-user"
    assert before["dedupe_key"] == "user-custom"
    assert before["key_sources"] == {
        "request_id": "external_agent",
        "turn_id": "external_agent",
        "run_id": "external_agent",
        "event_id": "external_agent",
        "dedupe_key": "external_agent",
        "context_key": "memo_mcp_server",
    }
    assert after["event_id"] == "evt-assistant-external"
    assert after["request_id"] == "req-assistant"
    assert after["dedupe_key"] == "assistant-custom"
    assert after["key_sources"]["event_id"] == "external_agent"


@pytest.mark.asyncio
async def test_mcp_server_registers_only_five_v1_tools_and_maps_queries():
    ops = _OpsService()
    server = create_mcp_server(MemoMCPRuntime(host_adapter=_HostAdapter(), ops_service=ops))
    tools = await server.list_tools()

    assert {tool.name for tool in tools} == {
        "memo_before_turn",
        "memo_after_turn",
        "memo_memory_search",
        "memo_conversation_search",
        "memo_drill_down_memory",
    }
    _, structured_result = await server.call_tool(
        "memo_memory_search",
        {"user_id": "u1", "session_id": "s1", "query": "memo", "limit": 2},
    )
    assert structured_result["tool"] == "memo_memory_search"
    assert ops.calls == [("memory_search", {"user_id": "u1", "query": "memo", "session_id": "s1", "limit": 2})]


@pytest.mark.asyncio
async def test_real_streamable_http_protocol_lists_tools_and_returns_tool_error():
    """必须经过独立 HTTP 子进程和 MCP Client，不能用 server.call_tool 代替。"""

    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    project_root = Path(__file__).resolve().parents[1]
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, "-m", "app.adapters.mcp_server", "--port", str(port)],
        cwd=project_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with socket.socket() as probe:
                probe.settimeout(0.2)
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError("MCP HTTP Server 未在 10 秒内启动")

        async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert {tool.name for tool in tools.tools} == {
                    "memo_before_turn",
                    "memo_after_turn",
                    "memo_memory_search",
                    "memo_conversation_search",
                    "memo_drill_down_memory",
                }
                result = await session.call_tool(
                    "memo_after_turn",
                    {"context_key": "missing", "assistant_output": "hello"},
                )
                assert result.isError is True
                assert "未知或已完成" in "\n".join(getattr(item, "text", "") for item in result.content)
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
