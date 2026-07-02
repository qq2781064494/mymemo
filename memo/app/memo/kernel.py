"""MemoKernel：事件优先的记忆内核，对外提供统一 capture 接口。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from app.db.models.conversation import Conversation
from app.db.models.event import MemoryEvent
from app.db.session import AsyncSessionLocal
from app.memo.sanitize import sanitize_capture_content
from app.memo.storage import create_memory_event
from app.memo.storage import project_event_to_conversation
from app.sandbox.manager import ensure_sandbox


MESSAGE_EVENT_TYPES = {"user_message": "user", "assistant_message": "assistant"}
SUMMARY_EVENT_TYPES = {"user_message", "assistant_message", "tool_result", "external_document"}


@dataclass(slots=True)
class CaptureRecord:
    """单次 capture 的返回对象。"""

    event: MemoryEvent
    conversation: Conversation | None = None


class MemoKernel:
    """负责事件写入、消息投影与最小幂等控制的核心接口。"""

    def __init__(self, session_factory=AsyncSessionLocal):
        self._session_factory = session_factory
        ensure_sandbox()

    @classmethod
    def from_settings(cls) -> "MemoKernel":
        """使用默认配置构造内核实例。"""
        return cls()

    @staticmethod
    def _new_event_id() -> str:
        """生成全局唯一事件 id。"""
        return f"evt-{uuid4().hex}"

    @staticmethod
    def _new_turn_id() -> str:
        """生成一轮对话的 turn_id。"""
        return f"turn-{uuid4().hex}"

    async def start_turn(
        self,
        *,
        session_id: str,
        user_id: str,
        turn_id: str | None = None,
    ) -> str:
        """开始一轮对话，目前主要负责分配 turn_id。"""
        del session_id, user_id
        return turn_id or self._new_turn_id()

    async def finish_turn(
        self,
        *,
        session_id: str,
        user_id: str,
        turn_id: str,
    ) -> str:
        """结束一轮对话；v1 先返回 turn_id，便于未来扩展。"""
        del session_id, user_id
        return turn_id

    async def capture_event(
        self,
        *,
        session_id: str,
        user_id: str,
        event_type: str,
        source: str,
        actor: str = "main_agent",
        status: str = "done",
        content_text: str | None = None,
        content_json: dict[str, Any] | list[Any] | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        parent_event_id: str | None = None,
        dedupe_key: str | None = None,
        error_message: str | None = None,
        event_id: str | None = None,
    ) -> CaptureRecord:
        """写入一条通用事件；若是消息事件，同时投影到 conversations。"""
        sanitized = sanitize_capture_content(content_text=content_text, content_json=content_json)
        resolved_event_id = event_id or self._new_event_id()

        async with self._session_factory() as session:
            event = await create_memory_event(
                session,
                event_id=resolved_event_id,
                request_id=request_id,
                user_id=user_id,
                session_id=session_id,
                turn_id=turn_id,
                run_id=run_id,
                parent_event_id=parent_event_id,
                event_type=event_type,
                source=source,
                actor=actor,
                status=status,
                content_text=sanitized.content_text,
                content_json=sanitized.content_json,
                summary_status="pending" if sanitized.was_clipped and event_type in SUMMARY_EVENT_TYPES else "not_needed",
                error_message=error_message,
                dedupe_key=dedupe_key,
            )

            conversation = None
            if event_type in MESSAGE_EVENT_TYPES and sanitized.content_text:
                conversation = await project_event_to_conversation(
                    session,
                    event=event,
                    role=MESSAGE_EVENT_TYPES[event_type],
                    content=sanitized.content_text,
                )

            await session.commit()
            await session.refresh(event)
            if conversation is not None:
                await session.refresh(conversation)
            return CaptureRecord(event=event, conversation=conversation)

    async def capture_user_message(
        self,
        *,
        session_id: str,
        user_id: str,
        content: str,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        dedupe_key: str | None = None,
        event_id: str | None = None,
    ) -> CaptureRecord:
        """捕获用户消息事件。"""
        return await self.capture_event(
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            dedupe_key=dedupe_key,
            event_id=event_id,
            event_type="user_message",
            source="user",
            actor="user",
            status="done",
            content_text=content,
        )

    async def capture_assistant_message(
        self,
        *,
        session_id: str,
        user_id: str,
        content: str,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        dedupe_key: str | None = None,
        event_id: str | None = None,
        status: str = "done",
    ) -> CaptureRecord:
        """捕获助手输出事件。"""
        return await self.capture_event(
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            dedupe_key=dedupe_key,
            event_id=event_id,
            event_type="assistant_message",
            source="assistant",
            actor="main_agent",
            status=status,
            content_text=content,
        )

    async def capture_tool_call(
        self,
        *,
        session_id: str,
        user_id: str,
        tool_name: str,
        payload: dict[str, Any],
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        parent_event_id: str | None = None,
        dedupe_key: str | None = None,
    ) -> CaptureRecord:
        """捕获工具调用事件。"""
        return await self.capture_event(
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            parent_event_id=parent_event_id,
            dedupe_key=dedupe_key,
            event_type="tool_call",
            source="tool",
            actor=tool_name,
            status="done",
            content_json={"tool_name": tool_name, "payload": payload},
            content_text=f"tool_call:{tool_name}",
        )

    async def capture_tool_result(
        self,
        *,
        session_id: str,
        user_id: str,
        tool_name: str,
        payload: dict[str, Any],
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        parent_event_id: str | None = None,
        dedupe_key: str | None = None,
        status: str = "done",
    ) -> CaptureRecord:
        """捕获工具返回事件。"""
        return await self.capture_event(
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            parent_event_id=parent_event_id,
            dedupe_key=dedupe_key,
            event_type="tool_result",
            source="tool",
            actor=tool_name,
            status=status,
            content_json={"tool_name": tool_name, "payload": payload},
            content_text=f"tool_result:{tool_name}",
        )

    async def capture_memory_injection(
        self,
        *,
        session_id: str,
        user_id: str,
        payload: dict[str, Any],
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        parent_event_id: str | None = None,
        dedupe_key: str | None = None,
    ) -> CaptureRecord:
        """捕获 recall 后注入给模型的记忆摘要。"""
        return await self.capture_event(
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            parent_event_id=parent_event_id,
            dedupe_key=dedupe_key,
            event_type="memory_injection",
            source="memory",
            actor="memo_kernel",
            status="done",
            content_json=payload,
            content_text=payload.get("summary") if isinstance(payload, dict) else None,
        )

    async def capture_error(
        self,
        *,
        session_id: str,
        user_id: str,
        error_message: str,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        parent_event_id: str | None = None,
        dedupe_key: str | None = None,
        actor: str = "main_agent",
        content_json: dict[str, Any] | None = None,
        status: str = "failed",
    ) -> CaptureRecord:
        """捕获 agent 或工具失败事件。"""
        return await self.capture_event(
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            parent_event_id=parent_event_id,
            dedupe_key=dedupe_key,
            event_type="agent_error",
            source="assistant",
            actor=actor,
            status=status,
            content_text=error_message,
            content_json=content_json,
            error_message=error_message,
        )
