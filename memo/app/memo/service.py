"""MemoService：给 LangChain/LangGraph 直接调用的统一业务入口。"""

from __future__ import annotations

from collections.abc import Sequence

from app.db.models.conversation import Conversation
from app.db.models.memory import Memory
from app.db.session import AsyncSessionLocal
from app.integrations.rq import get_queue
from app.memo.extract import extract_l1_memories_for_session
from app.memo.kernel import CaptureRecord
from app.memo.kernel import MemoKernel
from app.memo.pipeline import mark_capture_and_check_extract
from app.memo.persona import refresh_persona_for_user
from app.memo.recall import list_memories as list_memories_impl
from app.memo.recall import recall_memory_bundle
from app.memo.runtime import run_sync
from app.memo.scenario import build_l2_scenarios_for_user
from app.memo.storage import create_memo_task
from app.memo.storage import get_memo_task
from app.memo.storage import update_memo_task
from app.memo.types import ExtractResult
from app.memo.types import PersonaRefreshResult
from app.memo.types import RecallResult
from app.memo.types import ScenarioBuildResult
from app.sandbox.manager import ensure_sandbox


class MemoService:
    """面向外部调用者的分层记忆编排服务。"""

    def __init__(self, session_factory=AsyncSessionLocal):
        self._session_factory = session_factory
        self.kernel = MemoKernel(session_factory=session_factory)
        ensure_sandbox()

    @classmethod
    def from_settings(cls) -> "MemoService":
        """使用默认配置创建服务实例。"""
        return cls()

    @staticmethod
    def _resolve_user_id(session_id: str, user_id: str | None) -> str:
        """兼容第一版：缺少 user_id 时回退为 session_id。"""
        return user_id or session_id

    async def _enqueue_job(
        self,
        *,
        task_type: str,
        job_path: str,
        args: Sequence[object] | None = None,
        kwargs: dict[str, object] | None = None,
        payload: dict[str, object] | None = None,
    ) -> str:
        """统一创建 memo_tasks 记录并把任务送进 RQ。"""
        args = list(args or [])
        kwargs = dict(kwargs or {})
        async with self._session_factory() as session:
            task = await create_memo_task(
                session,
                task_type=task_type,
                payload=payload or {},
                status="queued",
            )

        queue = get_queue()
        try:
            job = queue.enqueue(job_path, *args, task_id=task.id, **kwargs)
        except Exception as exc:
            async with self._session_factory() as session:
                existing_task = await get_memo_task(session, task.id)
                if existing_task:
                    await update_memo_task(session, existing_task, status="failed", error_message=str(exc))
            raise

        async with self._session_factory() as session:
            existing_task = await get_memo_task(session, task.id)
            if existing_task:
                next_payload = dict(existing_task.payload or {})
                next_payload["rq_job_id"] = job.id
                await update_memo_task(session, existing_task, status="queued", payload=next_payload)
        return job.id

    async def capture(
        self,
        session_id: str,
        role: str,
        content: str,
        user_id: str | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> Conversation:
        """兼容旧接口：保存单条消息。"""
        resolved_user_id = self._resolve_user_id(session_id, user_id)
        if role == "user":
            record = await self.capture_user_message(
                session_id=session_id,
                user_id=resolved_user_id,
                content=content,
                turn_id=turn_id,
                run_id=run_id,
            )
        else:
            record = await self.capture_assistant_message(
                session_id=session_id,
                user_id=resolved_user_id,
                content=content,
                turn_id=turn_id,
                run_id=run_id,
            )
        conversation = record.conversation
        if conversation is None:
            raise ValueError("消息事件未成功投影到 conversations 兼容表。")
        return conversation

    async def capture_turn(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        user_id: str | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[Conversation, Conversation]:
        """兼容旧接口：保存一轮 user/assistant 对话。"""
        resolved_user_id = self._resolve_user_id(session_id, user_id)
        resolved_turn_id = turn_id or await self.kernel.start_turn(session_id=session_id, user_id=resolved_user_id)
        user_record = await self.capture_user_message(
            session_id=session_id,
            user_id=resolved_user_id,
            content=user_text,
            turn_id=resolved_turn_id,
            run_id=run_id,
        )
        assistant_record = await self.capture_assistant_message(
            session_id=session_id,
            user_id=resolved_user_id,
            content=assistant_text,
            turn_id=resolved_turn_id,
            run_id=run_id,
        )
        user_message = user_record.conversation
        assistant_message = assistant_record.conversation
        if user_message is None or assistant_message is None:
            raise ValueError("对话事件未成功投影到 conversations 兼容表。")
        await self.kernel.finish_turn(session_id=session_id, user_id=resolved_user_id, turn_id=resolved_turn_id)
        return user_message, assistant_message

    async def capture_user_message(
        self,
        *,
        session_id: str,
        user_id: str | None,
        content: str,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        dedupe_key: str | None = None,
    ) -> CaptureRecord:
        """事件优先接口：捕获用户消息。"""
        resolved_user_id = self._resolve_user_id(session_id, user_id)
        record = await self.kernel.capture_user_message(
            # 用户消息先同步落 event；若正文超长，后续由服务层触发摘要任务。
            session_id=session_id,
            user_id=resolved_user_id,
            content=content,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            dedupe_key=dedupe_key,
        )
        await self.enqueue_embed_event_chunks(record.event.id, session_id=session_id, user_id=resolved_user_id)
        if record.event.summary_status == "pending":
            await self.enqueue_summarize_event(record.event.id, session_id=session_id, user_id=resolved_user_id)
        return record

    async def capture_assistant_message(
        self,
        *,
        session_id: str,
        user_id: str | None,
        content: str,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        dedupe_key: str | None = None,
        status: str = "done",
    ) -> CaptureRecord:
        """事件优先接口：捕获助手消息，并在完整 turn 结束后推进提取调度。"""
        resolved_user_id = self._resolve_user_id(session_id, user_id)
        record = await self.kernel.capture_assistant_message(
            session_id=session_id,
            user_id=resolved_user_id,
            content=content,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            dedupe_key=dedupe_key,
            status=status,
        )
        async with self._session_factory() as session:
            should_extract = await mark_capture_and_check_extract(
                session,
                user_id=resolved_user_id,
                session_id=session_id,
            )
        if should_extract:
            await self.enqueue_extract_l1(session_id=session_id, user_id=resolved_user_id)
        await self.enqueue_embed_event_chunks(record.event.id, session_id=session_id, user_id=resolved_user_id)
        if record.event.summary_status == "pending":
            await self.enqueue_summarize_event(record.event.id, session_id=session_id, user_id=resolved_user_id)
        return record

    async def recall(
        self,
        session_id: str,
        query: str,
        user_id: str | None = None,
        limit: int = 5,
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> RecallResult:
        """执行分层 recall，返回短期记忆和稳定 persona/context。"""
        resolved_user_id = self._resolve_user_id(session_id, user_id)
        async with self._session_factory() as session:
            result = await recall_memory_bundle(
                session,
                session_id=session_id,
                user_id=resolved_user_id,
                query=query,
                limit=limit,
            )
        await self.kernel.capture_memory_injection(
            session_id=session_id,
            user_id=resolved_user_id,
            turn_id=turn_id,
            run_id=run_id,
            dedupe_key=f"memory_injection:{turn_id or query[:64]}",
            payload={
                "summary": "本轮 recall 已完成，已生成模型注入上下文。",
                "query": query,
                "memory_ids": result.recalled_memory_ids,
                "scenario_ids": result.recalled_scenario_ids,
                "persona_ids": result.recalled_persona_ids,
                "conversation_ids": result.recalled_conversation_ids,
                "stable_context_text": result.stable_context_text,
                "memory_context_text": result.memory_context_text,
                "summary_context_text": result.summary_context_text,
                "raw_chunk_context_text": result.raw_chunk_context_text,
                "conversation_context_text": result.conversation_context_text,
            },
        )
        return result

    async def list_memories(self, session_id: str, limit: int = 20) -> list[Memory]:
        """列出某个 session 已保存的记忆。"""
        async with self._session_factory() as session:
            return await list_memories_impl(session, session_id=session_id, limit=limit)

    async def extract_l1(
        self,
        session_id: str,
        user_id: str | None = None,
        message_limit: int = 10,
    ) -> ExtractResult:
        """同步直调 L1 提取逻辑，适合开发和本地图节点调用。"""
        resolved_user_id = self._resolve_user_id(session_id, user_id)
        async with self._session_factory() as session:
            return await extract_l1_memories_for_session(
                session,
                session_id=session_id,
                user_id=resolved_user_id,
                message_limit=message_limit,
            )

    async def build_l2(
        self,
        user_id: str,
        session_id: str | None = None,
    ) -> ScenarioBuildResult:
        """同步直调 L2 场景聚合。"""
        async with self._session_factory() as session:
            return await build_l2_scenarios_for_user(session, user_id=user_id, session_id=session_id)

    async def refresh_persona(self, user_id: str) -> PersonaRefreshResult:
        """同步直调 persona 刷新。"""
        async with self._session_factory() as session:
            return await refresh_persona_for_user(session, user_id=user_id)

    async def enqueue_extract_l1(self, session_id: str, user_id: str | None = None) -> str:
        """把 L1 提取任务送进 RQ 队列，并在 MySQL 里记录任务状态。"""
        resolved_user_id = self._resolve_user_id(session_id, user_id)
        return await self._enqueue_job(
            task_type="extract_l1",
            job_path="app.workers.tasks.extract_l1_task",
            args=[session_id, resolved_user_id],
            payload={"session_id": session_id, "user_id": resolved_user_id},
        )

    async def enqueue_build_l2(self, user_id: str, session_id: str | None = None) -> str:
        """把 L2 场景聚合任务送进队列。"""
        return await self._enqueue_job(
            task_type="build_l2",
            job_path="app.workers.tasks.build_l2_task",
            args=[user_id],
            kwargs={"session_id": session_id},
            payload={"user_id": user_id, "session_id": session_id},
        )

    async def enqueue_refresh_persona(self, user_id: str) -> str:
        """把 persona 刷新任务送进队列。"""
        return await self._enqueue_job(
            task_type="refresh_persona",
            job_path="app.workers.tasks.refresh_persona_task",
            args=[user_id],
            payload={"user_id": user_id},
        )

    async def enqueue_embed_conversation(self, conversation_id: int, *, session_id: str | None = None, user_id: str | None = None) -> str:
        """把 conversation 向量化任务送进队列。"""
        return await self._enqueue_job(
            task_type="embed_conversation",
            job_path="app.workers.tasks.embed_conversation_task",
            args=[conversation_id],
            payload={"conversation_id": conversation_id, "session_id": session_id, "user_id": user_id},
        )

    async def enqueue_embed_event_chunks(self, event_id: int, *, session_id: str | None = None, user_id: str | None = None) -> str:
        """把事件原文 chunk 向量化任务送进队列。"""
        return await self._enqueue_job(
            task_type="embed_event_chunks",
            job_path="app.workers.tasks.embed_event_chunks_task",
            args=[event_id],
            payload={"event_id": event_id, "session_id": session_id, "user_id": user_id},
        )

    async def enqueue_embed_event_summary(self, event_id: int, *, session_id: str | None = None, user_id: str | None = None) -> str:
        """把事件摘要向量化任务送进队列。"""
        return await self._enqueue_job(
            task_type="embed_event_summary",
            job_path="app.workers.tasks.embed_event_summary_task",
            args=[event_id],
            payload={"event_id": event_id, "session_id": session_id, "user_id": user_id},
        )

    async def enqueue_embed_memory(self, memory_id: int, *, session_id: str | None = None, user_id: str | None = None) -> str:
        """把 memory 向量化任务送进队列。"""
        return await self._enqueue_job(
            task_type="embed_memory",
            job_path="app.workers.tasks.embed_memory_task",
            args=[memory_id],
            payload={"memory_id": memory_id, "session_id": session_id, "user_id": user_id},
        )

    async def enqueue_embed_scenario(self, scenario_id: int, *, session_id: str | None = None, user_id: str | None = None) -> str:
        """把 scenario 向量化任务送进队列。"""
        return await self._enqueue_job(
            task_type="embed_scenario",
            job_path="app.workers.tasks.embed_scenario_task",
            args=[scenario_id],
            payload={"scenario_id": scenario_id, "session_id": session_id, "user_id": user_id},
        )

    async def enqueue_embed_persona(self, persona_id: int, *, user_id: str | None = None) -> str:
        """把 persona 向量化任务送进队列。"""
        return await self._enqueue_job(
            task_type="embed_persona",
            job_path="app.workers.tasks.embed_persona_task",
            args=[persona_id],
            payload={"persona_id": persona_id, "user_id": user_id},
        )

    async def enqueue_reindex_vectors(self, doc_type: str = "all") -> str:
        """把全量或分类型向量重建任务送进队列。"""
        return await self._enqueue_job(
            task_type="reindex_vectors",
            job_path="app.workers.tasks.reindex_vectors_task",
            args=[doc_type],
            payload={"doc_type": doc_type},
        )

    async def enqueue_summarize_event(self, event_id: int, *, session_id: str | None = None, user_id: str | None = None) -> str:
        """把超长事件摘要任务送进队列。"""
        return await self._enqueue_job(
            task_type="summarize_event",
            job_path="app.workers.tasks.summarize_event_task",
            args=[event_id],
            payload={"event_id": event_id, "session_id": session_id, "user_id": user_id},
        )

    async def extract(self, session_id: str, message_limit: int = 10) -> ExtractResult:
        """兼容旧接口：extract 默认等价于 L1 提取。"""
        return await self.extract_l1(session_id=session_id, user_id=session_id, message_limit=message_limit)

    async def enqueue_extract(self, session_id: str) -> str:
        """兼容旧接口：enqueue_extract 默认等价于 enqueue_extract_l1。"""
        return await self.enqueue_extract_l1(session_id=session_id, user_id=session_id)

    def capture_sync(
        self,
        session_id: str,
        role: str,
        content: str,
        user_id: str | None = None,
    ) -> Conversation:
        """同步包装：保存单条消息。"""
        return run_sync(self.capture(session_id=session_id, role=role, content=content, user_id=user_id))

    def capture_turn_sync(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        user_id: str | None = None,
    ) -> tuple[Conversation, Conversation]:
        """同步包装：保存一轮 user/assistant 消息。"""
        return run_sync(
            self.capture_turn(
                session_id=session_id,
                user_text=user_text,
                assistant_text=assistant_text,
                user_id=user_id,
            )
        )

    def recall_sync(
        self,
        session_id: str,
        query: str,
        user_id: str | None = None,
        limit: int = 5,
    ) -> RecallResult:
        """同步包装：召回分层记忆。"""
        return run_sync(self.recall(session_id=session_id, query=query, user_id=user_id, limit=limit))

    def extract_l1_sync(self, session_id: str, user_id: str | None = None, message_limit: int = 10) -> ExtractResult:
        """同步包装：执行一次 L1 提取。"""
        return run_sync(self.extract_l1(session_id=session_id, user_id=user_id, message_limit=message_limit))

    def build_l2_sync(self, user_id: str, session_id: str | None = None) -> ScenarioBuildResult:
        """同步包装：执行一次 L2 场景聚合。"""
        return run_sync(self.build_l2(user_id=user_id, session_id=session_id))

    def refresh_persona_sync(self, user_id: str) -> PersonaRefreshResult:
        """同步包装：执行一次 persona 刷新。"""
        return run_sync(self.refresh_persona(user_id=user_id))

    def enqueue_extract_l1_sync(self, session_id: str, user_id: str | None = None) -> str:
        """同步包装：把 L1 提取任务入队。"""
        return run_sync(self.enqueue_extract_l1(session_id=session_id, user_id=user_id))

    def enqueue_build_l2_sync(self, user_id: str, session_id: str | None = None) -> str:
        """同步包装：把 L2 场景聚合任务入队。"""
        return run_sync(self.enqueue_build_l2(user_id=user_id, session_id=session_id))

    def enqueue_refresh_persona_sync(self, user_id: str) -> str:
        """同步包装：把 persona 刷新任务入队。"""
        return run_sync(self.enqueue_refresh_persona(user_id=user_id))

    def enqueue_reindex_vectors_sync(self, doc_type: str = "all") -> str:
        """同步包装：把向量重建任务入队。"""
        return run_sync(self.enqueue_reindex_vectors(doc_type=doc_type))

    def extract_sync(self, session_id: str, message_limit: int = 10) -> ExtractResult:
        """兼容旧接口：同步执行一次 L1 提取。"""
        return run_sync(self.extract(session_id=session_id, message_limit=message_limit))

    def enqueue_extract_sync(self, session_id: str) -> str:
        """兼容旧接口：同步把 L1 提取任务入队。"""
        return run_sync(self.enqueue_extract(session_id=session_id))
