"""MemoService：外部调用 memo 的统一 facade。

本文件只做主链编排：
- 调用 MemoKernel 写入 L0 事件真源
- 调用 extract/scenario/persona 推进 L1/L2/L3
- 调用 recall 生成模型上下文
- 调用 worker queue 创建后台任务

不在这里实现：
- prompt 拼装
- LLM response 解析
- SQL 细节查询
- Milvus 检索细节

如果某个能力只是 CLI、诊断、清理、宿主适配，应放到 app.ops 或 app.adapters。
"""

from __future__ import annotations

from collections.abc import Sequence

from app.db.session import AsyncSessionLocal
from app.integrations.rq import get_queue
from app.memo.external_ingest import ingest_candidates as ingest_candidates_impl
from app.memo.external_ingest import ingest_memories as ingest_memories_impl
from app.memo.extract import extract_l1_memories_for_session
from app.memo.kernel import CaptureRecord
from app.memo.kernel import MemoKernel
from app.memo.pipeline import mark_capture_and_check_extract
from app.memo.persona import refresh_persona_for_user
from app.memo.recall import recall_memory_bundle
from app.memo.scenario import build_l2_scenarios_for_user
from app.memo.storage import create_memo_task
from app.memo.storage import get_memo_task
from app.memo.storage import update_memo_task
from app.memo.types import ExternalExtractCandidate
from app.memo.types import ExternalMemoryPayload
from app.memo.types import ExtractResult
from app.memo.types import PersonaRefreshResult
from app.memo.types import RecallResult
from app.memo.types import ScenarioBuildResult
from app.sandbox.manager import ensure_sandbox


class MemoService:
    """面向外部调用者的分层记忆编排服务。

    这个类是外部 agent 最推荐接入的入口，负责把主链能力串成稳定 API：
    1. capture：把用户/助手/工具等上下文先写成 L0 event 真源。
    2. recall：在模型调用前生成分层上下文和可下钻 trace。
    3. extract/build/persona：同步或入队推进 L1/L2/L3。
    4. ingest：接收外部已经提取好的候选，但仍走 memo 的过滤和去重。

    这里不直接写具体规则，避免 facade 慢慢膨胀成第二个业务中心。
    """

    def __init__(self, session_factory=AsyncSessionLocal):
        self._session_factory = session_factory
        self.kernel = MemoKernel(session_factory=session_factory)
        ensure_sandbox()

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
            # 先写数据库任务记录，再尝试入队。
            # 这样即使 worker 还没消费，页面和诊断工具也已经能看到这次调度请求。
            task = await create_memo_task(
                session,
                task_type=task_type,
                payload=payload or {},
                status="queued",
            )

        queue = get_queue()
        try:
            # 把 SQL 里的 task.id 作为 RQ 任务参数传下去，worker 之后就能反查并更新同一条记录。
            job = queue.enqueue(job_path, *args, task_id=task.id, **kwargs)
        except Exception as exc:
            async with self._session_factory() as session:
                existing_task = await get_memo_task(session, task.id)
                if existing_task:
                    # 如果入队阶段就失败，必须把刚创建的 queued 任务改成 failed，
                    # 避免数据库里残留“看起来在排队、实际上没有任何 RQ job”的假状态。
                    await update_memo_task(session, existing_task, status="failed", error_message=str(exc))
            raise

        async with self._session_factory() as session:
            existing_task = await get_memo_task(session, task.id)
            if existing_task:
                next_payload = dict(existing_task.payload or {})
                # 成功入队后把 RQ job id 回写到 payload，后续 CLI / Demo / recover
                # 都可以顺着这层映射追踪到真实队列任务。
                next_payload["rq_job_id"] = job.id
                await update_memo_task(session, existing_task, status="queued", payload=next_payload)
        return job.id

    async def capture_user_message(
        self,
        *,
        session_id: str,
        user_id: str,
        content: str,
        attachment_refs: list[dict[str, object]] | None = None,
        turn_id: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        dedupe_key: str | None = None,
        event_id: str | None = None,
    ) -> CaptureRecord:
        """事件优先接口：捕获用户消息。"""
        record = await self.kernel.capture_user_message(
            # 用户消息先同步落 event；若正文超长，后续由服务层触发摘要任务。
            session_id=session_id,
            user_id=user_id,
            content=content,
            attachment_refs=attachment_refs,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            dedupe_key=dedupe_key,
            event_id=event_id,
        )
        await self.enqueue_embed_event_chunks(record.event.id, session_id=session_id, user_id=user_id)
        if record.event.summary_status == "pending":
            await self.enqueue_summarize_event(record.event.id, session_id=session_id, user_id=user_id)
        return record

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
        """事件优先接口：捕获助手消息，并在完整 turn 结束后推进提取调度。"""
        record = await self.kernel.capture_assistant_message(
            session_id=session_id,
            user_id=user_id,
            content=content,
            turn_id=turn_id,
            run_id=run_id,
            request_id=request_id,
            dedupe_key=dedupe_key,
            event_id=event_id,
            status=status,
        )
        async with self._session_factory() as session:
            should_extract = await mark_capture_and_check_extract(
                session,
                user_id=user_id,
                session_id=session_id,
                # 主链只关心“本轮是否可以进入 L1 提取调度”；
                # 工具日志、短期上下文等外部 agent 细节放在 adapters/ops 层处理。
                allow_extract=True,
            )
        if should_extract:
            # 只有 assistant 消息落完、并且 pipeline 判断本轮 turn 已完整时，
            # 才把 L1 提取送进后台，避免把半轮上下文过早沉淀成长期记忆。
            record.extract_job_id = await self.enqueue_extract_l1(session_id=session_id, user_id=user_id)
        # 事件原文向量和长文本摘要是 recall 的派生副本，和主链提取并行推进即可。
        await self.enqueue_embed_event_chunks(record.event.id, session_id=session_id, user_id=user_id)
        if record.event.summary_status == "pending":
            # 只有超长事件才会进入摘要链路，普通短消息不需要额外摘要任务。
            await self.enqueue_summarize_event(record.event.id, session_id=session_id, user_id=user_id)
        return record

    async def recall(
        self,
        session_id: str,
        query: str,
        user_id: str,
        limit: int = 5,
        turn_id: str | None = None,
        run_id: str | None = None,
    ) -> RecallResult:
        """执行分层 recall，返回短期记忆和稳定 persona/context。"""
        async with self._session_factory() as session:
            result = await recall_memory_bundle(
                session,
                session_id=session_id,
                user_id=user_id,
                query=query,
                limit=limit,
                exclude_turn_id=turn_id,
            )
        # recall 完成后补写一条 memory_injection 事件，目的是把“给模型注入了什么上下文”
        # 也记录进 L0 真源，方便诊断命中质量和复盘模型为什么会这么回答。
        await self.kernel.capture_memory_injection(
            session_id=session_id,
            user_id=user_id,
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
                "recall_route": result.recall_route,
                "recall_quality": result.recall_quality,
                "used_fallback": result.used_fallback,
                "covered_topics": result.covered_topics,
                "stable_context_text": result.stable_context_text,
                "memory_context_text": result.memory_context_text,
                "summary_context_text": result.summary_context_text,
                "task_context_text": result.task_context_text,
                "task_context_refs": result.task_context_refs,
                "raw_chunk_context_text": result.raw_chunk_context_text,
                "conversation_context_text": result.conversation_context_text,
            },
        )
        return result

    async def extract_l1(
        self,
        session_id: str,
        user_id: str,
        message_limit: int = 10,
    ) -> ExtractResult:
        """同步直调 L1 提取逻辑，适合开发和本地图节点调用。"""
        async with self._session_factory() as session:
            return await extract_l1_memories_for_session(
                session,
                session_id=session_id,
                user_id=user_id,
                message_limit=message_limit,
            )

    async def ingest_candidates(
        self,
        *,
        user_id: str,
        session_id: str,
        candidates: list[ExternalExtractCandidate],
        source: str = "external_extractor",
    ) -> ExtractResult:
        """接收外部候选项，并按 memo 自己的规则映射成长期记忆。"""
        async with self._session_factory() as session:
            # service 只负责暴露稳定入口，真正的外部导入规则放在 external_ingest 里统一维护。
            return await ingest_candidates_impl(
                session,
                user_id=user_id,
                session_id=session_id,
                candidates=candidates,
                source=source,
            )

    async def ingest_memories(
        self,
        *,
        user_id: str,
        session_id: str,
        memories: list[ExternalMemoryPayload],
        source: str = "external_extractor",
    ) -> ExtractResult:
        """接收外部直接提供的 memory 列表，并按 memo 规则继续过滤与去重。"""
        async with self._session_factory() as session:
            return await ingest_memories_impl(
                session,
                user_id=user_id,
                session_id=session_id,
                memories=memories,
                source=source,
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

    async def enqueue_extract_l1(self, session_id: str, user_id: str) -> str:
        """把 L1 提取任务送进 RQ 队列，并在 MySQL 里记录任务状态。"""
        return await self._enqueue_job(
            task_type="extract_l1",
            job_path="app.workers.tasks.extract_l1_task",
            args=[session_id, user_id],
            payload={"session_id": session_id, "user_id": user_id},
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

    async def enqueue_reindex_vectors(
        self,
        doc_type: str = "all",
        *,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """把向量重建任务送进队列。

        这里重建的是 Milvus 检索副本，不会改写 MySQL 真源。为了避免
        Demo 误触全库重建，调用方应优先传入 user_id/session_id。
        """
        return await self._enqueue_job(
            task_type="reindex_vectors",
            job_path="app.workers.tasks.reindex_vectors_task",
            args=[doc_type],
            kwargs={"user_id": user_id, "session_id": session_id},
            payload={"doc_type": doc_type, "user_id": user_id, "session_id": session_id},
        )

    async def enqueue_summarize_event(self, event_id: int, *, session_id: str | None = None, user_id: str | None = None) -> str:
        """把超长事件摘要任务送进队列。"""
        return await self._enqueue_job(
            task_type="summarize_event",
            job_path="app.workers.tasks.summarize_event_task",
            args=[event_id],
            payload={"event_id": event_id, "session_id": session_id, "user_id": user_id},
        )
