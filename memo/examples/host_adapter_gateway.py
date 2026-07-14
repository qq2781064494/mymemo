"""MemoHostAdapter JSON gateway 示例。

这个文件演示“非 Python agent”如何通过一个极薄 sidecar 调用 memo：
- 外部进程只需要 POST JSON，不需要 import Python 包
- gateway 内部仍然只调用 MemoHostAdapter，不重新定义 capture / recall 语义
- 这不是生产 API 服务，只是对齐 TencentDB-Agent-Memory Gateway 思路的最小样例

运行示例：

    python examples/host_adapter_gateway.py --host 127.0.0.1 --port 8765

请求示例：

    curl -X POST http://127.0.0.1:8765/memo \
      -H 'content-type: application/json' \
      -d '{"operation":"contract"}'
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from typing import Any

from app.adapters.host_adapter import HostTurnContext
from app.adapters.host_adapter import MemoHostAdapter


def _require(payload: dict[str, Any], *fields: str) -> None:
    """校验 JSON 请求中的必填字段，错误直接返回给外部宿主。"""

    missing = [field for field in fields if payload.get(field) in (None, "")]
    if missing:
        raise ValueError(f"缺少必填字段：{', '.join(missing)}")


def _capture_record_to_dict(record: Any) -> dict[str, Any]:
    """把 CaptureRecord 压成可 JSON 序列化的小对象。"""

    event = getattr(record, "event", None)
    conversation = getattr(record, "conversation", None)
    return {
        "event_id": getattr(event, "event_id", None),
        "event_sql_id": getattr(event, "id", None),
        "event_type": getattr(event, "event_type", None),
        "status": getattr(event, "status", None),
        "conversation_id": getattr(conversation, "id", None),
    }


def _host_context_to_dict(context: HostTurnContext, *, context_key: str) -> dict[str, Any]:
    """把 HostTurnContext 转成外部 agent 可用的 JSON。

    注意：recall_result 对象本身不直接跨进程传递；gateway 只返回模型调用需要的
    model_input 和白盒调试常用字段。后续 after/tool/error 用 context_key 找回内存对象。
    """

    recall_result = context.recall_result
    return {
        "context_key": context_key,
        "session_id": context.session_id,
        "user_id": context.user_id,
        "turn_id": context.turn_id,
        "run_id": context.run_id,
        "model_input": context.model_input,
        "recall_route": getattr(recall_result, "recall_route", None),
        "recall_trace_path": getattr(recall_result, "recall_trace_path", None),
        "recalled_memory_ids": getattr(recall_result, "recalled_memory_ids", []),
        "user_record": _capture_record_to_dict(context.user_record),
    }


class MemoHostGateway:
    """把 JSON operation 映射到 MemoHostAdapter 生命周期方法。

    这个类刻意很薄：它只保存 turn 上下文，方便外部 agent 分两步调用：
    1. before_model_call 拿到 model_input
    2. 外部模型生成 assistant_output 后，再 after_model_call

    如果 gateway 进程重启，内存里的 context_key 会丢失；生产化 sidecar 可以把
    context 摘要写 Redis/DB。这里先保留最小示例，避免把 demo 做成第二套服务。
    """

    def __init__(self, adapter: MemoHostAdapter | None = None):
        self.adapter = adapter or MemoHostAdapter()
        self.contexts: dict[str, HostTurnContext] = {}

    @staticmethod
    def _context_key(context: HostTurnContext) -> str:
        """生成一轮模型调用的临时上下文 key。"""

        return f"{context.session_id}:{context.turn_id}:{context.run_id}"

    def _get_context(self, payload: dict[str, Any]) -> HostTurnContext:
        """根据 context_key 找回 before_model_call 产生的上下文。"""

        _require(payload, "context_key")
        context_key = str(payload["context_key"])
        context = self.contexts.get(context_key)
        if context is None:
            raise ValueError(f"context_key 不存在或已过期：{context_key}")
        return context

    async def handle(self, payload: dict[str, Any]) -> dict[str, Any]:
        """执行一个 JSON operation，并返回稳定 JSON 响应。"""

        operation = str(payload.get("operation") or "").strip()
        if not operation:
            return {"ok": False, "error": "缺少 operation。"}
        try:
            result = await self._dispatch(operation, payload)
        except Exception as exc:
            return {"ok": False, "operation": operation, "error": str(exc)}
        return {"ok": True, "operation": operation, "result": result}

    async def _dispatch(self, operation: str, payload: dict[str, Any]) -> dict[str, Any]:
        """operation 路由表；保持显式分支，方便外部宿主看懂支持范围。"""

        if operation == "contract":
            return self.adapter.contract_snapshot()
        if operation == "startup":
            return asdict(await self.adapter.startup())
        if operation == "check":
            return asdict(await self.adapter.check())
        if operation == "reload_config":
            return asdict(await self.adapter.reload_config())
        if operation == "shutdown":
            status = await self.adapter.shutdown(
                session_id=payload.get("session_id"),
                user_id=payload.get("user_id"),
                metadata=payload.get("metadata") if isinstance(payload.get("metadata"), dict) else None,
                active_flush=bool(payload.get("active_flush", False)),
                wait_for_flush=bool(payload.get("wait_for_flush", False)),
            )
            return asdict(status)
        if operation == "before_model_call":
            _require(payload, "session_id", "user_id", "user_input")
            context = await self.adapter.before_model_call(
                session_id=str(payload["session_id"]),
                user_id=str(payload["user_id"]),
                user_input=str(payload["user_input"]),
                attachment_refs=payload.get("attachment_refs") if isinstance(payload.get("attachment_refs"), list) else None,
                turn_id=str(payload["turn_id"]) if payload.get("turn_id") else None,
                run_id=str(payload["run_id"]) if payload.get("run_id") else None,
                request_id=str(payload["request_id"]) if payload.get("request_id") else None,
                recall_limit=int(payload.get("recall_limit") or 5),
            )
            context_key = self._context_key(context)
            self.contexts[context_key] = context
            return _host_context_to_dict(context, context_key=context_key)
        if operation == "after_model_call":
            _require(payload, "assistant_output")
            context = self._get_context(payload)
            record = await self.adapter.after_model_call(
                context=context,
                assistant_output=str(payload["assistant_output"]),
                status=str(payload.get("status") or "done"),
                request_id=str(payload["request_id"]) if payload.get("request_id") else None,
            )
            return _capture_record_to_dict(record)
        if operation == "tool_call":
            _require(payload, "tool_name")
            context = self._get_context(payload)
            record = await self.adapter.on_tool_call(
                context=context,
                tool_name=str(payload["tool_name"]),
                payload=payload.get("payload") if isinstance(payload.get("payload"), dict) else {},
                tool_run_id=str(payload["tool_run_id"]) if payload.get("tool_run_id") else None,
                request_id=str(payload["request_id"]) if payload.get("request_id") else None,
            )
            return _capture_record_to_dict(record)
        if operation == "tool_result":
            _require(payload, "tool_name")
            context = self._get_context(payload)
            record = await self.adapter.on_tool_result(
                context=context,
                tool_name=str(payload["tool_name"]),
                payload=payload.get("payload") if isinstance(payload.get("payload"), dict) else {},
                tool_run_id=str(payload["tool_run_id"]) if payload.get("tool_run_id") else None,
                request_id=str(payload["request_id"]) if payload.get("request_id") else None,
                status=str(payload.get("status") or "done"),
            )
            return _capture_record_to_dict(record)
        if operation == "error":
            _require(payload, "session_id", "user_id", "error_message")
            record = await self.adapter.on_error(
                session_id=str(payload["session_id"]),
                user_id=str(payload["user_id"]),
                error_message=str(payload["error_message"]),
                turn_id=str(payload["turn_id"]) if payload.get("turn_id") else None,
                run_id=str(payload["run_id"]) if payload.get("run_id") else None,
                stage=str(payload.get("stage") or "agent"),
                request_id=str(payload["request_id"]) if payload.get("request_id") else None,
                content_json=payload.get("content_json") if isinstance(payload.get("content_json"), dict) else None,
            )
            return _capture_record_to_dict(record)
        raise ValueError(f"不支持的 operation：{operation}")


class MemoGatewayRequestHandler(BaseHTTPRequestHandler):
    """标准库 HTTP handler：POST /memo 接收 JSON operation。"""

    gateway: MemoHostGateway

    def _write_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 规定的方法名
        """GET /contract 快速查看接入契约。"""

        if self.path != "/contract":
            self._write_json(404, {"ok": False, "error": "仅支持 GET /contract 或 POST /memo。"})
            return
        response = asyncio.run(self.gateway.handle({"operation": "contract"}))
        self._write_json(200 if response.get("ok") else 400, response)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 规定的方法名
        """POST /memo 执行一个 gateway operation。"""

        if self.path != "/memo":
            self._write_json(404, {"ok": False, "error": "仅支持 POST /memo。"})
            return
        try:
            length = int(self.headers.get("content-length") or 0)
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("请求体必须是 JSON object。")
        except Exception as exc:
            self._write_json(400, {"ok": False, "error": f"无法解析 JSON：{exc}"})
            return
        response = asyncio.run(self.gateway.handle(payload))
        self._write_json(200 if response.get("ok") else 400, response)


def build_server(*, host: str, port: int, gateway: MemoHostGateway | None = None) -> ThreadingHTTPServer:
    """构造 sidecar HTTP server，便于测试和命令行复用。"""

    MemoGatewayRequestHandler.gateway = gateway or MemoHostGateway()
    return ThreadingHTTPServer((host, port), MemoGatewayRequestHandler)


def main() -> None:
    """命令行启动入口。"""

    parser = argparse.ArgumentParser(description="Run a minimal memo HostAdapter JSON gateway.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = build_server(host=args.host, port=args.port)
    print(f"memo HostAdapter gateway listening on http://{args.host}:{args.port}/memo")
    print(f"contract: http://{args.host}:{args.port}/contract")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("shutting down memo HostAdapter gateway")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
