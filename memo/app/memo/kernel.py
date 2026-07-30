"""L0 Capture 内核：事件优先地保存上下文真源。

本文件负责：
- 接收外部 agent 上报的 user/assistant/tool/error 等事件
- 生成 event_id / turn_id / dedupe_key
- 做同步脱敏和基本清洗
- 写入 memory_events 真源表
- 将聊天消息投影到 conversations 视图
- 维护附件引用和摘要状态

不负责：
- 判断什么是长期记忆
- 生成 L2 场景或 L3 persona
- 组装 recall 注入文本
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.conversation import Conversation
from app.db.models.event import MemoryEvent
from app.db.session import AsyncSessionLocal
from app.memo.sanitize import SanitizedCapture
from app.memo.sanitize import sanitize_capture_content
from app.memo.storage import create_memory_event
from app.memo.storage import project_event_to_conversation
from app.memo.storage import sync_event_attachments
from app.memo.storage import update_memory_event_content_json
from app.sandbox.manager import ensure_sandbox


MESSAGE_EVENT_TYPES = {"user_message": "user", "assistant_message": "assistant"}
SUMMARY_EVENT_TYPES = {"user_message", "assistant_message", "tool_result", "external_document"}


@dataclass(slots=True)
class CaptureRecord:
    """单次 capture 的返回对象。"""

    event: MemoryEvent
    conversation: Conversation | None = None
    extract_job_id: str | None = None


class MemoKernel:
    """负责事件写入、消息投影与最小幂等控制的核心接口。"""

    def __init__(self, session_factory=AsyncSessionLocal):
        self._session_factory = session_factory
        ensure_sandbox()

    @staticmethod
    def _new_event_id() -> str:
        """生成全局唯一事件 id。"""
        return f"evt-{uuid4().hex}"

    @staticmethod
    def _new_turn_id() -> str:
        """生成一轮对话的 turn_id。"""
        return f"turn-{uuid4().hex}"

    @staticmethod
    def _summary_status_for_event(event_type: str, sanitized: SanitizedCapture) -> str:
        """根据清洗结果判断事件是否需要后续异步摘要。

        Capture 阶段只做轻量判断，不在同步请求里调用摘要模型；这样用户消息
        可以先安全入库，长文本摘要再由 worker 慢慢补齐。
        """
        if sanitized.was_clipped and event_type in SUMMARY_EVENT_TYPES:
            return "pending"
        return "not_needed"

    async def _write_event_source(
        self,
        session: AsyncSession,
        *,
        event_id: str,
        session_id: str,
        user_id: str,
        event_type: str,
        source: str,
        actor: str,
        status: str,
        sanitized: SanitizedCapture,
        turn_id: str | None,
        run_id: str | None,
        request_id: str | None,
        parent_event_id: str | None,
        dedupe_key: str | None,
        error_message: str | None,
    ) -> MemoryEvent:
        """把外部行为写入 `memory_events` 真源表。

        幂等判断在 `create_memory_event()` 内部完成：同一个 event_id 或同一轮
        dedupe_key 重放时，会返回已有事件而不是重复插入。
        """
        return await create_memory_event(
            session,
            event_id=event_id,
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
            summary_status=self._summary_status_for_event(event_type, sanitized),
            error_message=error_message,
            dedupe_key=dedupe_key,
        )

    async def _sync_user_message_attachments(
        self,
        session: AsyncSession,
        *,
        event: MemoryEvent,
        sanitized: SanitizedCapture,
    ) -> None:
        """把用户消息里的附件引用同步成 L0 附件真源关系。

        消息正文只保存用户说的话；附件文件、哈希、路径等真源信息放在
        attachment_refs 中，并同步到附件表，避免把文件内容混进聊天文本。
        """
        if event.event_type != "user_message" or not isinstance(sanitized.content_json, dict):
            return

        attachment_refs = sanitized.content_json.get("attachment_refs") or []
        if not attachment_refs:
            return

        normalized_refs = await sync_event_attachments(
            session,
            event=event,
            attachment_refs=attachment_refs,
        )
        sanitized.content_json = {
            **sanitized.content_json,
            "attachment_refs": normalized_refs,
        }
        await update_memory_event_content_json(
            session,
            event,
            content_json=sanitized.content_json,
        )

    async def _project_chat_message(
        self,
        session: AsyncSession,
        *,
        event: MemoryEvent,
        event_type: str,
        sanitized: SanitizedCapture,
    ) -> Conversation | None:
        """把消息类 event 投影到 conversations 聊天视图。

        `memory_events` 是真源，`conversations` 只是为了聊天列表、历史会话和
        demo 展示更方便；所以这里不放任何长期记忆判断。
        """
        if event_type not in MESSAGE_EVENT_TYPES or not sanitized.content_text:
            return None

        return await project_event_to_conversation(
            session,
            event=event,
            role=MESSAGE_EVENT_TYPES[event_type],
            content=sanitized.content_text,
            content_json=sanitized.content_json,
        )

    @staticmethod
    async def _finish_capture_transaction(
        session: AsyncSession,
        *,
        event: MemoryEvent,
        conversation: Conversation | None,
    ) -> CaptureRecord:
        """统一提交并刷新 capture 结果，保证真源和消息视图一起落库。"""
        await session.commit()
        await session.refresh(event)
        if conversation is not None:
            await session.refresh(conversation)
        return CaptureRecord(event=event, conversation=conversation)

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
        """写入一条 L0 原始事件，并按需投影到聊天视图。

        执行步骤：
        1. 对正文和 JSON 做同步脱敏与长文本标记。
        2. 确定 event_id，保证外部可用同一个 id 做幂等重放。
        3. 写入 `memory_events`，这是 memo 的文本事实真源。
        4. 若用户消息带附件，把裸引用升级成正式 attachment/event_attachment 关系。
        5. 若事件属于 user/assistant 消息，再投影一份到 `conversations` 展示视图。
        6. 同一事务提交 event 和 conversation，避免真源与视图不一致。

        注意：这里不判断“是否值得长期记忆”。L1/L2/L3 语义都交给后续流水线。
        """
        # 先对文本 / JSON 做统一清洗，包含脱敏、长文本标记和结构标准化。
        sanitized = sanitize_capture_content(content_text=content_text, content_json=content_json)
        # 允许外部显式传 event_id 做重放幂等；没传时才由内核生成新 id。
        resolved_event_id = event_id or self._new_event_id()

        async with self._session_factory() as session:
            # 第一步始终是把事件写进 L0 真源。
            # 即使后面的消息投影或附件同步有变化，事件本身也应该有独立审计记录。
            event = await self._write_event_source(
                session,
                event_id=resolved_event_id,
                user_id=user_id,
                session_id=session_id,
                event_type=event_type,
                source=source,
                actor=actor,
                status=status,
                sanitized=sanitized,
                turn_id=turn_id,
                run_id=run_id,
                request_id=request_id,
                parent_event_id=parent_event_id,
                dedupe_key=dedupe_key,
                error_message=error_message,
            )
            # 附件关系属于用户消息的结构化补充信息，必须在同一事务里和 event 对齐。
            await self._sync_user_message_attachments(session, event=event, sanitized=sanitized)
            # 只有 user/assistant 消息才会投影到 conversations；
            # 其它事件类型保留在真源里，供 recall/诊断按需下钻。
            conversation = await self._project_chat_message(
                session,
                event=event,
                event_type=event_type,
                sanitized=sanitized,
            )
            return await self._finish_capture_transaction(
                session,
                event=event,
                conversation=conversation,
            )

    async def capture_user_message(
        self,
        *,
        session_id: str,
        user_id: str,
        content: str,
        attachment_refs: list[dict[str, Any]] | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        dedupe_key: str | None = None,
        event_id: str | None = None,
    ) -> CaptureRecord:
        """捕获用户消息事件。

        用户输入一进入系统就应该先成为 L0 真源；附件只以 `attachment_refs`
        形式挂到 JSON 元信息，避免把文件正文混进聊天文本。
        """
        # 用户消息若带附件，只把附件真源引用写入结构化元信息，避免正文和附件内容混在一起。
        content_json = {"attachment_refs": attachment_refs} if attachment_refs else None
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
            content_json=content_json,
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
        """捕获助手输出事件。

        助手消息通常代表一个 turn 的输出结果；如果 status 是 `partial`，
        仍然保留为事件，方便后续审计“回答为什么不完整”。
        """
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
        event_id: str | None = None,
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
            event_id=event_id,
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
        event_id: str | None = None,
        status: str = "done",
    ) -> CaptureRecord:
        """捕获工具返回事件。"""
        # memo 内核只负责保存 tool_result 事件真源，不接管外部 agent 的
        # 短期上下文 offload 策略。若宿主希望把大 payload 写成 refs，
        # 应在 adapter 层先处理，再把引用化 payload 传进这里。
        return await self.capture_event(
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            parent_event_id=parent_event_id,
            dedupe_key=dedupe_key,
            event_id=event_id,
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
        event_id: str | None = None,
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
            event_id=event_id,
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
        event_id: str | None = None,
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
            event_id=event_id,
            event_type="agent_error",
            source="assistant",
            actor=actor,
            status=status,
            content_text=error_message,
            content_json=content_json,
            error_message=error_message,
        )
