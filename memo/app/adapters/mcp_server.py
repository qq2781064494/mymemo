"""memo 的 Streamable HTTP MCP Server。

MCP 只负责把标准协议请求翻译到现有 HostAdapter / OpsService；记忆的
capture、recall、检索和流水线语义仍由原有服务负责。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import logging
import os
from typing import Any
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

from app.adapters.host_adapter import HostTurnContext, MemoHostAdapter
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.ops.service import MemoOpsService


LOGGER = logging.getLogger(__name__)


def _capture_record_to_dict(record: Any) -> dict[str, Any]:
    event = getattr(record, "event", None)
    conversation = getattr(record, "conversation", None)
    return {
        "event_id": getattr(event, "event_id", None),
        "event_sql_id": getattr(event, "id", None),
        "event_type": getattr(event, "event_type", None),
        "status": getattr(event, "status", None),
        "request_id": getattr(event, "request_id", None),
        "turn_id": getattr(event, "turn_id", None),
        "run_id": getattr(event, "run_id", None),
        "dedupe_key": getattr(event, "dedupe_key", None),
        "content_hash": getattr(event, "content_hash", None),
        "conversation_id": getattr(conversation, "id", None),
        "extract_job_id": getattr(record, "extract_job_id", None),
    }


def _key_source(provided_value: str | None, resolved_value: str | None) -> str:
    """标注业务 key 的来源，避免回显值被误解为 MCP 强制生成。"""

    if provided_value:
        return "external_agent"
    if resolved_value:
        return "memo_compatibility_default"
    return "not_provided"


def _model_to_dict(value: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    return {field: getattr(value, field, None) for field in fields}


def _hit_to_dict(hit: Any) -> dict[str, Any]:
    if is_dataclass(hit):
        return asdict(hit)
    return _model_to_dict(
        hit,
        ("doc_type", "sql_id", "event_id", "user_id", "session_id", "chunk_index", "role", "score", "content_hash"),
    )


def _recall_to_dict(result: Any) -> dict[str, Any]:
    memories = [
        _model_to_dict(
            item,
            ("id", "session_id", "user_id", "memory_type", "content", "scene_hint", "scene_reason", "priority", "source_refs"),
        )
        for item in result.recalled_memories
    ]
    scenarios = [
        _model_to_dict(
            item,
            ("id", "user_id", "session_id", "title", "summary", "source_memory_ids", "scenario_type", "heat", "evidence_count", "status"),
        )
        for item in result.recalled_scenarios
    ]
    persona = None
    if result.recalled_persona is not None:
        persona = _model_to_dict(
            result.recalled_persona,
            ("id", "user_id", "version", "content", "source_scenario_ids", "status"),
        )
    summaries = []
    for item in result.recalled_summaries:
        content_json = getattr(item, "content_json", None)
        summaries.append(
            {
                **_model_to_dict(item, ("id", "event_id", "summary_text")),
                "attachment_refs": content_json.get("attachment_refs", []) if isinstance(content_json, dict) else [],
            }
        )
    conversations = []
    for item in result.recalled_conversations:
        content_json = getattr(item, "content_json", None)
        conversations.append(
            {
                **_model_to_dict(item, ("id", "event_id", "session_id", "user_id", "turn_id", "role", "content")),
                "raw_content": getattr(item, "raw_content", getattr(item, "content", "")),
                "summary_text": getattr(item, "summary_text", None),
                "attachment_refs": content_json.get("attachment_refs", []) if isinstance(content_json, dict) else [],
            }
        )

    return {
        "recall_route": result.recall_route,
        "recall_quality": result.recall_quality,
        "used_fallback": result.used_fallback,
        "covered_topics": result.covered_topics,
        "dropped_memory_ids": result.dropped_memory_ids,
        "dropped_summary_event_ids": result.dropped_summary_event_ids,
        "dropped_raw_chunk_keys": result.dropped_raw_chunk_keys,
        "recalled_memories": memories,
        "recalled_scenarios": scenarios,
        "recalled_persona": persona,
        "recalled_summaries": summaries,
        "recalled_conversations": conversations,
        "recalled_summary_event_ids": result.recalled_summary_event_ids,
        "recalled_memory_ids": result.recalled_memory_ids,
        "recalled_scenario_ids": result.recalled_scenario_ids,
        "recalled_persona_ids": result.recalled_persona_ids,
        "recalled_conversation_ids": result.recalled_conversation_ids,
        "vector_hits": [_hit_to_dict(item) for item in result.vector_hits],
        "summary_vector_hits": [_hit_to_dict(item) for item in result.summary_vector_hits],
        "raw_vector_hits": [_hit_to_dict(item) for item in result.raw_vector_hits],
        "keyword_hits": [_hit_to_dict(item) for item in (result.keyword_hits or [])],
        "fused_hits": [_hit_to_dict(item) for item in (result.fused_hits or [])],
        "memory_context_text": result.memory_context_text,
        "persona_context_text": result.persona_context_text,
        "scenario_context_text": result.scenario_context_text,
        "summary_context_text": result.summary_context_text,
        "task_context_text": result.task_context_text,
        "task_context_refs": result.task_context_refs,
        "raw_chunk_context_text": result.raw_chunk_context_text,
        "conversation_context_text": result.conversation_context_text,
        "stable_context_text": result.stable_context_text,
        "model_input": result.model_input,
        "recall_trace": result.recall_trace or {},
        "recall_trace_path": result.recall_trace_path,
    }


class MemoMCPRuntime:
    """持有 MCP 进程内的 turn 上下文和现有 memo facade。"""

    def __init__(
        self,
        *,
        host_adapter: MemoHostAdapter | None = None,
        ops_service: MemoOpsService | None = None,
    ) -> None:
        self.host_adapter = host_adapter or MemoHostAdapter()
        self.ops_service = ops_service or MemoOpsService(memo_service=self.host_adapter.memo_service)
        self.contexts: dict[str, HostTurnContext] = {}

    async def before_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        message: str,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        event_id: str | None = None,
        dedupe_key: str | None = None,
    ) -> dict[str, Any]:
        context = await self.host_adapter.before_model_call(
            user_id=user_id,
            session_id=session_id,
            user_input=message,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            event_id=event_id,
            dedupe_key=dedupe_key,
        )
        context_key = f"ctx-{uuid4().hex}"
        self.contexts[context_key] = context
        recall = _recall_to_dict(context.recall_result)
        user_record = _capture_record_to_dict(context.user_record)
        return {
            "context_key": context_key,
            "user_id": context.user_id,
            "session_id": context.session_id,
            "turn_id": context.turn_id,
            "run_id": context.run_id,
            "event_id": user_record.get("event_id"),
            "request_id": user_record.get("request_id"),
            "dedupe_key": user_record.get("dedupe_key"),
            "key_sources": {
                "request_id": _key_source(request_id, user_record.get("request_id")),
                "turn_id": _key_source(turn_id, context.turn_id),
                "run_id": _key_source(run_id, context.run_id),
                "event_id": _key_source(event_id, user_record.get("event_id")),
                "dedupe_key": _key_source(dedupe_key, user_record.get("dedupe_key")),
                "context_key": "memo_mcp_server",
            },
            "model_input": context.model_input,
            "recalled_memory_ids": recall["recalled_memory_ids"],
            "recalled_scenario_ids": recall["recalled_scenario_ids"],
            "recalled_persona_ids": recall["recalled_persona_ids"],
            "recall_trace_path": recall["recall_trace_path"],
            "recall": recall,
            "user_record": user_record,
        }

    async def after_turn(
        self,
        *,
        context_key: str,
        assistant_output: str,
        request_id: str | None = None,
        event_id: str | None = None,
        dedupe_key: str | None = None,
    ) -> dict[str, Any]:
        context = self.contexts.get(context_key)
        if context is None:
            raise ValueError(f"未知或已完成的 context_key: {context_key}")
        # 只有完整 capture + finish_turn 成功后才删除；异常时调用方可以用同一个 key 重试。
        record = await self.host_adapter.after_model_call(
            context=context,
            assistant_output=assistant_output,
            request_id=request_id,
            event_id=event_id,
            dedupe_key=dedupe_key,
        )
        del self.contexts[context_key]
        record_dict = _capture_record_to_dict(record)
        return {
            "context_key": context_key,
            "completed": True,
            **record_dict,
            "key_sources": {
                "request_id": _key_source(request_id, record_dict.get("request_id")),
                "event_id": _key_source(event_id, record_dict.get("event_id")),
                "dedupe_key": _key_source(dedupe_key, record_dict.get("dedupe_key")),
                "context_key": "memo_mcp_server",
            },
        }


def create_mcp_server(
    runtime: MemoMCPRuntime | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
    streamable_http_path: str | None = None,
) -> FastMCP:
    """创建可注入 runtime 的 Server，便于单测复用真实工具注册。"""

    active_runtime = runtime or MemoMCPRuntime()
    server = FastMCP(
        "memo",
        instructions="本机可信 Agent 的长期记忆服务。先调用 memo_before_turn，模型完成后调用 memo_after_turn。",
        log_level="INFO",
        host=host if host is not None else os.getenv("MEMO_MCP_HOST", "127.0.0.1"),
        port=port if port is not None else int(os.getenv("MEMO_MCP_PORT", "8000")),
        streamable_http_path=(
            streamable_http_path
            if streamable_http_path is not None
            else os.getenv("MEMO_MCP_PATH", "/mcp")
        ),
    )

    @server.tool(name="memo_before_turn", structured_output=True)
    async def memo_before_turn(
        user_id: str,
        session_id: str,
        message: str,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        event_id: str | None = None,
        dedupe_key: str | None = None,
    ) -> dict[str, Any]:
        """模型调用前保存用户输入、召回记忆并返回 model_input。"""

        return await active_runtime.before_turn(
            user_id=user_id,
            session_id=session_id,
            message=message,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            event_id=event_id,
            dedupe_key=dedupe_key,
        )

    @server.tool(name="memo_after_turn", structured_output=True)
    async def memo_after_turn(
        context_key: str,
        assistant_output: str,
        request_id: str | None = None,
        event_id: str | None = None,
        dedupe_key: str | None = None,
    ) -> dict[str, Any]:
        """模型完成后保存最终回答，并结束 before_turn 创建的上下文。"""

        return await active_runtime.after_turn(
            context_key=context_key,
            assistant_output=assistant_output,
            request_id=request_id,
            event_id=event_id,
            dedupe_key=dedupe_key,
        )

    @server.tool(name="memo_memory_search", structured_output=True)
    async def memo_memory_search(
        user_id: str,
        query: str,
        session_id: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """搜索当前用户的 L1 长期记忆。"""

        return await active_runtime.ops_service.memory_search(
            user_id=user_id,
            query=query,
            session_id=session_id,
            limit=limit,
        )

    @server.tool(name="memo_conversation_search", structured_output=True)
    async def memo_conversation_search(
        user_id: str,
        query: str,
        session_id: str | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        """搜索当前用户的 L0 原始对话证据。"""

        return await active_runtime.ops_service.conversation_search(
            user_id=user_id,
            query=query,
            session_id=session_id,
            limit=limit,
        )

    @server.tool(name="memo_drill_down_memory", structured_output=True)
    async def memo_drill_down_memory(user_id: str, memory_id: int) -> dict[str, Any]:
        """按 memory_id 下钻到原始事件和附件证据。"""

        return await active_runtime.ops_service.drill_down_memory(user_id=user_id, memory_id=memory_id)

    return server


def main() -> None:
    """启动 Streamable HTTP MCP Server。

    默认只监听本机，方便 Demo 和同机 Agent 使用。部署到远程环境时，
    应在反向代理后启用 HTTPS 和认证，不要直接把未鉴权服务暴露到公网。
    """

    parser = argparse.ArgumentParser(description="启动 memo Streamable HTTP MCP Server")
    parser.add_argument("--host", default=None, help="监听地址，默认 MEMO_MCP_HOST 或 127.0.0.1")
    parser.add_argument("--port", type=int, default=None, help="监听端口，默认 MEMO_MCP_PORT 或 8000")
    parser.add_argument("--path", default=None, help="MCP 路径，默认 MEMO_MCP_PATH 或 /mcp")
    args = parser.parse_args()

    configure_logging(bool(get_settings().DEBUG))
    host = args.host or os.getenv("MEMO_MCP_HOST", "127.0.0.1")
    port = args.port or int(os.getenv("MEMO_MCP_PORT", "8000"))
    path = args.path or os.getenv("MEMO_MCP_PATH", "/mcp")
    LOGGER.info("starting memo MCP server on streamable HTTP at http://%s:%s%s", host, port, path)
    create_mcp_server(host=host, port=port, streamable_http_path=path).run(
        transport="streamable-http"
    )


if __name__ == "__main__":
    main()
