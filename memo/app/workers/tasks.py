"""RQ worker 任务定义：负责提取、聚合、persona 刷新与向量写入。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from collections.abc import Callable
from typing import Any

from sqlalchemy import select

from app.db.models.conversation import Conversation
from app.db.models.event import MemoryEvent
from app.db.models.memory import Memory
from app.db.models.persona import Persona
from app.db.models.scenario import Scenario
from app.db.session import AsyncSessionLocal
from app.integrations.rq import get_queue
from app.memo.extract import extract_l1_memories_for_session
from app.memo.long_text_summary import summarize_event_by_id
from app.memo.pipeline import mark_l2_completed
from app.memo.pipeline import mark_persona_completed
from app.memo.pipeline import should_schedule_l2
from app.memo.pipeline import should_schedule_persona
from app.memo.persona import refresh_persona_for_user
from app.memo.scenario import build_l2_scenarios_for_user
from app.memo.storage import create_memo_task
from app.memo.storage import get_conversation_by_id
from app.memo.storage import get_memory_event_by_id
from app.memo.storage import get_memory_by_id
from app.memo.storage import get_memo_task
from app.memo.storage import get_or_create_pipeline_state
from app.memo.storage import get_persona_by_id
from app.memo.storage import get_scenario_by_id
from app.memo.storage import update_conversation_embedding_status
from app.memo.storage import update_memory_embedding_status
from app.memo.storage import update_memo_task
from app.memo.storage import update_persona_embedding_status
from app.memo.storage import update_scenario_embedding_status
from app.memo.vector_index import build_vector_document_for_event_summary
from app.memo.vector_index import build_vector_document_for_memory
from app.memo.vector_index import build_vector_document_for_persona
from app.memo.vector_index import build_vector_document_for_scenario
from app.memo.vector_index import build_vector_documents_for_event
from app.memo.vector_index import build_vector_documents_for_conversation
from app.memo.vector_index import upsert_documents


async def _create_follow_up_task(task_type: str, payload: dict[str, Any]) -> tuple[int, str]:
    """在 worker 内部统一创建 memo_tasks 记录并立即入队。"""
    async with AsyncSessionLocal() as session:
        task = await create_memo_task(session, task_type=task_type, payload=payload, status="queued")
    queue = get_queue()
    if task_type == "build_l2":
        job_path = "app.workers.tasks.build_l2_task"
        args = [payload["user_id"]]
        kwargs = {"session_id": payload.get("session_id")}
    elif task_type == "refresh_persona":
        job_path = "app.workers.tasks.refresh_persona_task"
        args = [payload["user_id"]]
        kwargs = {}
    elif task_type == "embed_conversation":
        job_path = "app.workers.tasks.embed_conversation_task"
        args = [payload["conversation_id"]]
        kwargs = {}
    elif task_type == "embed_event_chunks":
        job_path = "app.workers.tasks.embed_event_chunks_task"
        args = [payload["event_id"]]
        kwargs = {}
    elif task_type == "embed_event_summary":
        job_path = "app.workers.tasks.embed_event_summary_task"
        args = [payload["event_id"]]
        kwargs = {}
    elif task_type == "embed_memory":
        job_path = "app.workers.tasks.embed_memory_task"
        args = [payload["memory_id"]]
        kwargs = {}
    elif task_type == "summarize_event":
        job_path = "app.workers.tasks.summarize_event_task"
        args = [payload["event_id"]]
        kwargs = {}
    elif task_type == "embed_scenario":
        job_path = "app.workers.tasks.embed_scenario_task"
        args = [payload["scenario_id"]]
        kwargs = {}
    elif task_type == "embed_persona":
        job_path = "app.workers.tasks.embed_persona_task"
        args = [payload["persona_id"]]
        kwargs = {}
    else:
        raise ValueError(f"Unsupported follow-up task type: {task_type}")

    job = queue.enqueue(job_path, *args, task_id=task.id, **kwargs)
    async with AsyncSessionLocal() as session:
        existing_task = await get_memo_task(session, task.id)
        if existing_task:
            next_payload = dict(existing_task.payload or {})
            next_payload["rq_job_id"] = job.id
            await update_memo_task(session, existing_task, status="queued", payload=next_payload)
    return task.id, job.id


async def _run_with_task_status(
    task_id: int | None,
    payload: dict[str, Any],
    func: Callable[[], Awaitable[dict[str, Any]]],
) -> dict[str, Any]:
    """统一处理 memo_tasks 的 running/done/failed 状态切换。"""
    task = None
    async with AsyncSessionLocal() as session:
        if task_id is not None:
            task = await get_memo_task(session, task_id)
            if task:
                current_payload = dict(task.payload or {})
                current_payload.update(payload)
                await update_memo_task(session, task, status="running", payload=current_payload)

    try:
        result = await func()
    except Exception as exc:
        async with AsyncSessionLocal() as session:
            if task_id is not None:
                task = await get_memo_task(session, task_id)
                if task:
                    await update_memo_task(session, task, status="failed", error_message=str(exc))
        raise

    async with AsyncSessionLocal() as session:
        if task_id is not None:
            task = await get_memo_task(session, task_id)
            if task:
                next_payload = dict(task.payload or {})
                next_payload.update(payload)
                next_payload.update(result)
                await update_memo_task(session, task, status="done", payload=next_payload)
    return result


async def _run_extract_l1_task(session_id: str, user_id: str, task_id: int | None = None) -> dict[str, Any]:
    """真正执行 L1 提取，并在成功后触发 memory 向量化与下游 L2。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id)
            result = await extract_l1_memories_for_session(session, session_id=session_id, user_id=user_id)
            embed_job_ids: list[str] = []
            for memory_id in result.inserted_memory_ids or []:
                _, job_id = await _create_follow_up_task(
                    "embed_memory",
                    {"memory_id": memory_id, "session_id": session_id, "user_id": user_id},
                )
                embed_job_ids.append(job_id)

            follow_up_job_id = None
            if result.inserted_count > 0:
                should_enqueue_l2 = await should_schedule_l2(
                    session,
                    user_id=user_id,
                    session_id=session_id,
                    last_l2_at=state.last_l2_at,
                )
                if should_enqueue_l2:
                    _, follow_up_job_id = await _create_follow_up_task(
                        "build_l2",
                        {"user_id": user_id, "session_id": session_id},
                    )
            return {
                "session_id": session_id,
                "user_id": user_id,
                "status": result.status,
                "extracted_count": result.extracted_count,
                "inserted_count": result.inserted_count,
                "inserted_memory_ids": result.inserted_memory_ids or [],
                "embed_memory_job_ids": embed_job_ids,
                "follow_up_build_l2_job_id": follow_up_job_id,
            }

    return await _run_with_task_status(task_id, {"session_id": session_id, "user_id": user_id}, _logic)


async def _run_build_l2_task(
    user_id: str,
    session_id: str | None = None,
    task_id: int | None = None,
) -> dict[str, Any]:
    """真正执行 L2 聚合，并在成功后触发 scenario 向量化与 persona。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            state = await get_or_create_pipeline_state(session, user_id=user_id, session_id=session_id or user_id)
            result = await build_l2_scenarios_for_user(session, user_id=user_id, session_id=session_id)
            await mark_l2_completed(session, user_id=user_id, session_id=session_id or user_id)

            embed_job_ids: list[str] = []
            for scenario_id in (result.built_scenario_ids or []) + (result.updated_scenario_ids or []):
                _, job_id = await _create_follow_up_task(
                    "embed_scenario",
                    {"scenario_id": scenario_id, "session_id": session_id, "user_id": user_id},
                )
                embed_job_ids.append(job_id)

            follow_up_job_id = None
            if result.built_count > 0 or result.updated_count > 0:
                should_enqueue = await should_schedule_persona(session, user_id=user_id, last_persona_at=state.last_persona_at)
                if should_enqueue:
                    _, follow_up_job_id = await _create_follow_up_task("refresh_persona", {"user_id": user_id})

            return {
                "user_id": user_id,
                "session_id": session_id,
                "status": result.status,
                "built_count": result.built_count,
                "updated_count": result.updated_count,
                "built_scenario_ids": result.built_scenario_ids or [],
                "updated_scenario_ids": result.updated_scenario_ids or [],
                "embed_scenario_job_ids": embed_job_ids,
                "follow_up_persona_job_id": follow_up_job_id,
            }

    return await _run_with_task_status(task_id, {"user_id": user_id, "session_id": session_id}, _logic)


async def _run_refresh_persona_task(user_id: str, task_id: int | None = None) -> dict[str, Any]:
    """真正执行 persona 刷新，并在新版本生成后触发 persona 向量化。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            result = await refresh_persona_for_user(session, user_id=user_id)
            await mark_persona_completed(session, user_id=user_id, session_id=user_id)

            follow_up_job_id = None
            if result.persona_id is not None and result.status == "done":
                _, follow_up_job_id = await _create_follow_up_task(
                    "embed_persona",
                    {"persona_id": result.persona_id, "user_id": user_id},
                )
            return {
                "user_id": user_id,
                "status": result.status,
                "version": result.version,
                "persona_id": result.persona_id,
                "source_scenario_count": result.source_scenario_count,
                "follow_up_persona_embed_job_id": follow_up_job_id,
            }

    return await _run_with_task_status(task_id, {"user_id": user_id}, _logic)


async def _run_embed_conversation_task(conversation_id: int, task_id: int | None = None) -> dict[str, Any]:
    """把单条 conversation 写入 Milvus，并更新 SQL embedding_status。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            conversation = await get_conversation_by_id(session, conversation_id)
            if conversation is None:
                return {"conversation_id": conversation_id, "status": "missing"}
            await upsert_documents(build_vector_documents_for_conversation(conversation, embedding_model="pending"))
            await update_conversation_embedding_status(session, conversation, "done")
            return {"conversation_id": conversation_id, "status": "done"}

    try:
        return await _run_with_task_status(task_id, {"conversation_id": conversation_id}, _logic)
    except Exception:
        async with AsyncSessionLocal() as session:
            conversation = await get_conversation_by_id(session, conversation_id)
            if conversation:
                await update_conversation_embedding_status(session, conversation, "failed")
        raise


async def _run_embed_event_chunks_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """把事件真源切成原文 chunk 后写入 Milvus。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            event = await get_memory_event_by_id(session, event_id)
            if event is None:
                return {"event_id": event_id, "status": "missing"}
            documents = build_vector_documents_for_event(event, embedding_model="pending")
            await upsert_documents(documents)
            return {"event_id": event_id, "status": "done", "doc_count": len(documents)}

    return await _run_with_task_status(task_id, {"event_id": event_id}, _logic)


async def _run_embed_event_summary_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """把事件摘要写入 Milvus，作为长文本主召回通道。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            event = await get_memory_event_by_id(session, event_id)
            if event is None:
                return {"event_id": event_id, "status": "missing"}
            document = build_vector_document_for_event_summary(event, embedding_model="pending")
            if document is None:
                return {"event_id": event_id, "status": "missing_summary"}
            await upsert_documents([document])
            return {"event_id": event_id, "status": "done", "doc_type": "conversation_summary"}

    return await _run_with_task_status(task_id, {"event_id": event_id}, _logic)


async def _run_embed_memory_task(memory_id: int, task_id: int | None = None) -> dict[str, Any]:
    """把单条 memory 写入 Milvus，并更新 SQL embedding_status。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            memory = await get_memory_by_id(session, memory_id)
            if memory is None:
                return {"memory_id": memory_id, "status": "missing"}
            await upsert_documents([build_vector_document_for_memory(memory, embedding_model="pending")])
            await update_memory_embedding_status(session, memory, "done")
            return {"memory_id": memory_id, "status": "done"}

    try:
        return await _run_with_task_status(task_id, {"memory_id": memory_id}, _logic)
    except Exception:
        async with AsyncSessionLocal() as session:
            memory = await get_memory_by_id(session, memory_id)
            if memory:
                await update_memory_embedding_status(session, memory, "failed")
        raise


async def _run_summarize_event_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """用长文本摘要模型为超长事件生成语义摘要。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            result = await summarize_event_by_id(session, event_id=event_id)
        follow_up_summary_job_id = None
        if result.get("status") == "done":
            _, follow_up_summary_job_id = await _create_follow_up_task(
                "embed_event_summary",
                {"event_id": event_id},
            )
        return {"event_id": event_id, **result, "follow_up_summary_embed_job_id": follow_up_summary_job_id}

    return await _run_with_task_status(task_id, {"event_id": event_id}, _logic)


async def _run_embed_scenario_task(scenario_id: int, task_id: int | None = None) -> dict[str, Any]:
    """把单条 scenario 写入 Milvus，并更新 SQL embedding_status。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            scenario = await get_scenario_by_id(session, scenario_id)
            if scenario is None:
                return {"scenario_id": scenario_id, "status": "missing"}
            await upsert_documents([build_vector_document_for_scenario(scenario, embedding_model="pending")])
            await update_scenario_embedding_status(session, scenario, "done")
            return {"scenario_id": scenario_id, "status": "done"}

    try:
        return await _run_with_task_status(task_id, {"scenario_id": scenario_id}, _logic)
    except Exception:
        async with AsyncSessionLocal() as session:
            scenario = await get_scenario_by_id(session, scenario_id)
            if scenario:
                await update_scenario_embedding_status(session, scenario, "failed")
        raise


async def _run_embed_persona_task(persona_id: int, task_id: int | None = None) -> dict[str, Any]:
    """把单条 persona 写入 Milvus，并更新 SQL embedding_status。"""

    async def _logic() -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            persona = await get_persona_by_id(session, persona_id)
            if persona is None:
                return {"persona_id": persona_id, "status": "missing"}
            await upsert_documents([build_vector_document_for_persona(persona, embedding_model="pending")])
            await update_persona_embedding_status(session, persona, "done")
            return {"persona_id": persona_id, "status": "done"}

    try:
        return await _run_with_task_status(task_id, {"persona_id": persona_id}, _logic)
    except Exception:
        async with AsyncSessionLocal() as session:
            persona = await get_persona_by_id(session, persona_id)
            if persona:
                await update_persona_embedding_status(session, persona, "failed")
        raise


def extract_l1_task(session_id: str, user_id: str, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：同步包装异步 L1 提取任务。"""
    return asyncio.run(_run_extract_l1_task(session_id=session_id, user_id=user_id, task_id=task_id))


def build_l2_task(user_id: str, session_id: str | None = None, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：同步包装异步 L2 聚合任务。"""
    return asyncio.run(_run_build_l2_task(user_id=user_id, session_id=session_id, task_id=task_id))


def refresh_persona_task(user_id: str, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：同步包装异步 persona 刷新任务。"""
    return asyncio.run(_run_refresh_persona_task(user_id=user_id, task_id=task_id))


def embed_conversation_task(conversation_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：写入单条 conversation 向量。"""
    return asyncio.run(_run_embed_conversation_task(conversation_id=conversation_id, task_id=task_id))


def embed_event_chunks_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：写入单条事件的原文 chunk 向量。"""
    return asyncio.run(_run_embed_event_chunks_task(event_id=event_id, task_id=task_id))


def embed_event_summary_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：写入单条事件的摘要向量。"""
    return asyncio.run(_run_embed_event_summary_task(event_id=event_id, task_id=task_id))


def embed_memory_task(memory_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：写入单条 memory 向量。"""
    return asyncio.run(_run_embed_memory_task(memory_id=memory_id, task_id=task_id))


def summarize_event_task(event_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：为单条超长事件生成摘要。"""
    return asyncio.run(_run_summarize_event_task(event_id=event_id, task_id=task_id))


def embed_scenario_task(scenario_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：写入单条 scenario 向量。"""
    return asyncio.run(_run_embed_scenario_task(scenario_id=scenario_id, task_id=task_id))


def embed_persona_task(persona_id: int, task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：写入单条 persona 向量。"""
    return asyncio.run(_run_embed_persona_task(persona_id=persona_id, task_id=task_id))


def extract_memories_task(session_id: str, task_id: int | None = None) -> dict[str, Any]:
    """兼容旧任务名：默认 user_id 回退为 session_id。"""
    return extract_l1_task(session_id=session_id, user_id=session_id, task_id=task_id)


async def _run_reindex_vectors_task(doc_type: str = "all", task_id: int | None = None) -> dict[str, Any]:
    """按类型扫描 SQL 真数据，并补建对应向量索引。"""

    async def _logic() -> dict[str, Any]:
        reindexed = {
            "conversation_chunk": 0,
            "conversation_summary": 0,
            "memory": 0,
            "scenario": 0,
            "persona": 0,
        }
        async with AsyncSessionLocal() as session:
            if doc_type in {"conversation"}:
                rows = (await session.execute(select(Conversation))).scalars().all()
                for row in rows:
                    await _run_embed_conversation_task(row.id)
                    reindexed["conversation_chunk"] += 1
            if doc_type in {"all", "event_chunk", "conversation_chunk", "event_summary", "conversation_summary"}:
                event_rows = (await session.execute(select(MemoryEvent))).scalars().all()
                for row in event_rows:
                    if doc_type in {"all", "event_chunk", "conversation_chunk"}:
                        await _run_embed_event_chunks_task(row.id)
                        reindexed["conversation_chunk"] += 1
                    if doc_type in {"all", "event_summary", "conversation_summary"} and row.summary_text:
                        await _run_embed_event_summary_task(row.id)
                        reindexed["conversation_summary"] += 1
            if doc_type in {"all", "memory"}:
                rows = (await session.execute(select(Memory))).scalars().all()
                for row in rows:
                    await _run_embed_memory_task(row.id)
                    reindexed["memory"] += 1
            if doc_type in {"all", "scenario"}:
                rows = (await session.execute(select(Scenario))).scalars().all()
                for row in rows:
                    await _run_embed_scenario_task(row.id)
                    reindexed["scenario"] += 1
            if doc_type in {"all", "persona"}:
                rows = (await session.execute(select(Persona).where(Persona.status == "active"))).scalars().all()
                for row in rows:
                    await _run_embed_persona_task(row.id)
                    reindexed["persona"] += 1
        return {"status": "done", "doc_type": doc_type, "reindexed": reindexed}

    return await _run_with_task_status(task_id, {"doc_type": doc_type}, _logic)


def reindex_vectors_task(doc_type: str = "all", task_id: int | None = None) -> dict[str, Any]:
    """RQ 入口函数：按类型重建向量索引。"""
    return asyncio.run(_run_reindex_vectors_task(doc_type=doc_type, task_id=task_id))
