"""Streamlit Demo 使用的真实 Streamable HTTP MCP 客户端代理。"""

from __future__ import annotations

from contextlib import AsyncExitStack
import json
import os
from time import perf_counter
from types import SimpleNamespace
from typing import Any

from mcp import ClientSession
try:
    from mcp.client.streamable_http import streamable_http_client
except ImportError:  # mcp 1.27 的旧命名，兼容项目的 v1 下限
    from mcp.client.streamable_http import streamablehttp_client as streamable_http_client

from app.adapters.host_adapter import HostTurnContext
from app.memo.kernel import CaptureRecord


MCP_QUERY_TOOL_NAMES = {
    "memo_memory_search",
    "memo_conversation_search",
    "memo_drill_down_memory",
}


def _content_text(result: Any) -> str:
    return "\n".join(str(getattr(item, "text", "")) for item in (getattr(result, "content", None) or []))


def _tool_payload(result: Any) -> dict[str, Any]:
    if getattr(result, "isError", False):
        raise RuntimeError(_content_text(result) or "MCP tool 调用失败")
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        return structured
    text = _content_text(result)
    if not text:
        return {}
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise TypeError("memo MCP tool 必须返回 JSON object")
    return parsed


def _namespace_list(items: Any) -> list[SimpleNamespace]:
    return [SimpleNamespace(**item) for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _recall_namespace(payload: dict[str, Any]) -> SimpleNamespace:
    data = dict(payload)
    data["recalled_memories"] = _namespace_list(data.get("recalled_memories"))
    data["recalled_scenarios"] = _namespace_list(data.get("recalled_scenarios"))
    persona = data.get("recalled_persona")
    data["recalled_persona"] = SimpleNamespace(**persona) if isinstance(persona, dict) else None
    data["recalled_summaries"] = _namespace_list(data.get("recalled_summaries"))
    data["recalled_conversations"] = _namespace_list(data.get("recalled_conversations"))
    for field in ("vector_hits", "summary_vector_hits", "raw_vector_hits", "keyword_hits", "fused_hits"):
        data[field] = _namespace_list(data.get(field))
    return SimpleNamespace(**data)


def _capture_record(payload: dict[str, Any]) -> CaptureRecord:
    event = SimpleNamespace(
        id=payload.get("event_sql_id"),
        event_id=payload.get("event_id"),
        event_type=payload.get("event_type"),
        status=payload.get("status"),
        request_id=payload.get("request_id"),
        turn_id=payload.get("turn_id"),
        run_id=payload.get("run_id"),
        dedupe_key=payload.get("dedupe_key"),
        content_hash=payload.get("content_hash"),
    )
    conversation_id = payload.get("conversation_id")
    conversation = SimpleNamespace(id=conversation_id) if conversation_id is not None else None
    return CaptureRecord(
        event=event,
        conversation=conversation,
        extract_job_id=payload.get("extract_job_id"),
    )


class MemoMCPClient:
    """管理单轮 Demo 所需的 HTTP MCP session 和调用追踪。

    Server 独立运行，地址通过 ``MEMO_MCP_URL`` 配置；默认是本机的
    ``http://127.0.0.1:8000/mcp``。
    """

    def __init__(self, url: str | None = None) -> None:
        self.url = url or os.getenv("MEMO_MCP_URL", "http://127.0.0.1:8000/mcp")
        self._stack = AsyncExitStack()
        self._session: ClientSession | None = None
        self.calls: list[dict[str, Any]] = []
        self.tool_names: list[str] = []

    async def __aenter__(self) -> "MemoMCPClient":
        started = perf_counter()
        try:
            read_stream, write_stream, _get_session_id = await self._stack.enter_async_context(
                streamable_http_client(self.url)
            )
            self._session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
            await self._session.initialize()
            tools = await self._session.list_tools()
            self.tool_names = [tool.name for tool in tools.tools]
            self.calls.append(
                {
                    "operation": "list_tools",
                    "tool_names": self.tool_names,
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                    "ok": True,
                }
            )
        except Exception as exc:
            self.calls.append(
                {
                    "operation": "initialize",
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                    "ok": False,
                    "error": str(exc),
                }
            )
            await self._stack.aclose()
            raise RuntimeError(
                f"无法连接 memo Streamable HTTP MCP Server: {self.url}。"
                "请先运行 `python -m app.adapters.mcp_server`，或设置 MEMO_MCP_URL。"
            ) from exc
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self._stack.aclose()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("MCP client 尚未连接")
        started = perf_counter()
        trace: dict[str, Any] = {"operation": "call_tool", "tool_name": name, "arguments": arguments}
        try:
            result = await self._session.call_tool(name, arguments)
            payload = _tool_payload(result)
            trace.update(
                {
                    "ok": True,
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                    "result": payload,
                }
            )
            return payload
        except Exception as exc:
            trace.update(
                {
                    "ok": False,
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                    "error": str(exc),
                }
            )
            raise
        finally:
            self.calls.append(trace)


class MCPMemoService:
    """让现有 LangGraph tool wrapper 通过 MCP 调用三个只读查询工具。"""

    def __init__(self, client: MemoMCPClient) -> None:
        self.client = client
        self.supported_tool_names = set(MCP_QUERY_TOOL_NAMES)

    async def memory_search(
        self,
        *,
        user_id: str,
        query: str,
        session_id: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        return await self.client.call_tool(
            "memo_memory_search",
            {"user_id": user_id, "query": query, "session_id": session_id, "limit": limit},
        )

    async def conversation_search(
        self,
        *,
        user_id: str,
        query: str,
        session_id: str | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        return await self.client.call_tool(
            "memo_conversation_search",
            {"user_id": user_id, "query": query, "session_id": session_id, "limit": limit},
        )

    async def drill_down_memory(self, *, user_id: str, memory_id: int) -> dict[str, Any]:
        return await self.client.call_tool(
            "memo_drill_down_memory",
            {"user_id": user_id, "memory_id": memory_id},
        )


class MCPHostAdapter:
    """以 HostAdapter 兼容接口把 Demo 生命周期转发给 MCP tools。"""

    def __init__(self, client: MemoMCPClient) -> None:
        self.client = client
        self._context_keys: dict[str, str] = {}

    async def before_model_call(self, *, session_id: str, user_id: str, user_input: str, **kwargs: Any) -> HostTurnContext:
        arguments: dict[str, Any] = {"session_id": session_id, "user_id": user_id, "message": user_input}
        for key in ("request_id", "turn_id", "run_id", "event_id", "dedupe_key"):
            if kwargs.get(key):
                arguments[key] = kwargs[key]
        payload = await self.client.call_tool("memo_before_turn", arguments)
        context = HostTurnContext(
            session_id=str(payload["session_id"]),
            user_id=str(payload["user_id"]),
            user_input=user_input,
            turn_id=str(payload["turn_id"]),
            run_id=str(payload["run_id"]),
            model_input=str(payload["model_input"]),
            recall_result=_recall_namespace(payload["recall"]),
            user_record=_capture_record(payload.get("user_record") or {}),
        )
        self._context_keys[context.turn_id] = str(payload["context_key"])
        return context

    async def after_model_call(self, *, context: HostTurnContext, assistant_output: str, **kwargs: Any) -> CaptureRecord:
        context_key = self._context_keys.get(context.turn_id)
        if not context_key:
            raise ValueError(f"缺少 turn_id={context.turn_id} 对应的 MCP context_key")
        payload = await self.client.call_tool(
            "memo_after_turn",
            {
                "context_key": context_key,
                "assistant_output": assistant_output,
                **{key: kwargs[key] for key in ("request_id", "event_id", "dedupe_key") if kwargs.get(key)},
            },
        )
        del self._context_keys[context.turn_id]
        return _capture_record(payload)

    async def on_tool_call(self, **kwargs: Any) -> CaptureRecord:
        return _capture_record({"event_type": "tool_call", "status": "skipped"})

    async def on_tool_result(self, **kwargs: Any) -> CaptureRecord:
        return _capture_record({"event_type": "tool_result", "status": "skipped"})

    async def on_error(self, **kwargs: Any) -> CaptureRecord:
        return _capture_record({"event_type": "agent_error", "status": "skipped"})
