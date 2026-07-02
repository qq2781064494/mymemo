"""向量索引服务：负责切块、向量化、Milvus 写入检索与 SQL 回表映射。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.db.models.conversation import Conversation
from app.db.models.event import MemoryEvent
from app.db.models.memory import Memory
from app.db.models.persona import Persona
from app.db.models.scenario import Scenario
from app.integrations.embedding import get_embedding_client
from app.integrations.milvus import get_milvus_index
from app.memo.types import EmbeddingResult
from app.memo.types import VectorDocument
from app.memo.types import VectorSearchHit


MAX_EVENT_CHUNK_CHARS = 500


@dataclass(slots=True)
class EventChunk:
    """单条事件拆分后的原文向量单元。"""

    sql_id: int
    event_id: str
    user_id: str
    session_id: str
    role: str
    chunk_index: int
    content: str
    created_at: datetime


def _content_hash(content: str) -> str:
    """对正文做稳定哈希，便于 Milvus metadata 与 SQL 真文内容对齐。"""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _event_role_label(event: MemoryEvent) -> str:
    """把事件类型映射成更稳定的角色标签，便于 recall 展示。"""
    if event.event_type == "user_message":
        return "user"
    if event.event_type == "assistant_message":
        return "assistant"
    return event.source or event.actor or "event"


def chunk_event_content(event: MemoryEvent) -> list[EventChunk]:
    """按事件真源切块，长文本后续主要靠摘要召回，原文块只做证据补充。"""
    content = (event.content_text or "").strip()
    if not content:
        return []
    role = _event_role_label(event)
    if len(content) <= MAX_EVENT_CHUNK_CHARS:
        return [
            EventChunk(
                sql_id=event.id,
                event_id=event.event_id,
                user_id=event.user_id,
                session_id=event.session_id,
                role=role,
                chunk_index=0,
                content=content,
                created_at=event.created_at,
            )
        ]
    chunks: list[EventChunk] = []
    for index, start in enumerate(range(0, len(content), MAX_EVENT_CHUNK_CHARS)):
        chunks.append(
            EventChunk(
                sql_id=event.id,
                event_id=event.event_id,
                user_id=event.user_id,
                session_id=event.session_id,
                role=role,
                chunk_index=index,
                content=content[start : start + MAX_EVENT_CHUNK_CHARS],
                created_at=event.created_at,
            )
        )
    return chunks


async def embed_text(text: str) -> EmbeddingResult:
    """调用 embedding 服务生成单条文本向量。"""
    import httpx

    config = get_embedding_client()
    headers = {"Authorization": f"Bearer {config.api_key}"}
    async with httpx.AsyncClient(timeout=config.timeout_seconds) as client:
        response = await client.post(
            f"{config.base_url.rstrip('/')}/embeddings",
            headers=headers,
            json={"model": config.model, "input": text},
        )
        response.raise_for_status()
        payload = response.json()
    data = payload.get("data") or []
    if not data:
        raise ValueError("embedding 接口返回结果中缺少 data 字段。")
    return EmbeddingResult(vector=data[0]["embedding"], model=payload.get("model") or config.model)


async def embed_texts(texts: list[str]) -> tuple[list[list[float]], str]:
    """批量向量化文本。"""
    vectors: list[list[float]] = []
    model_name = ""
    for text in texts:
        result = await embed_text(text)
        vectors.append(result.vector)
        model_name = result.model
    return vectors, model_name


def build_vector_document_for_memory(memory: Memory, embedding_model: str) -> VectorDocument:
    """把一条 L1 记忆转换成可写入向量库的文档对象。"""
    return VectorDocument(
        doc_id=f"memory:{memory.id}",
        doc_type="memory",
        sql_id=memory.id,
        event_id=None,
        user_id=memory.user_id,
        session_id=memory.session_id,
        content=memory.content,
        chunk_index=0,
        role=None,
        created_at=memory.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        content_hash=_content_hash(memory.content),
        embedding_model=embedding_model,
    )


def build_vector_document_for_scenario(scenario: Scenario, embedding_model: str) -> VectorDocument:
    """把一条 L2 场景转换成可写入向量库的文档对象。"""
    return VectorDocument(
        doc_id=f"scenario:{scenario.id}",
        doc_type="scenario",
        sql_id=scenario.id,
        event_id=None,
        user_id=scenario.user_id,
        session_id=scenario.session_id,
        content=f"{scenario.title}\n{scenario.summary}",
        chunk_index=0,
        role=None,
        created_at=scenario.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        content_hash=_content_hash(f"{scenario.title}\n{scenario.summary}"),
        embedding_model=embedding_model,
    )


def build_vector_document_for_persona(persona: Persona, embedding_model: str) -> VectorDocument:
    """把当前生效的 persona 转换成可写入向量库的文档对象。"""
    return VectorDocument(
        doc_id=f"persona:{persona.id}",
        doc_type="persona",
        sql_id=persona.id,
        event_id=None,
        user_id=persona.user_id,
        session_id=None,
        content=persona.content,
        chunk_index=0,
        role=None,
        created_at=persona.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        content_hash=_content_hash(persona.content),
        embedding_model=embedding_model,
    )


def build_vector_documents_for_event(event: MemoryEvent, embedding_model: str) -> list[VectorDocument]:
    """把事件真源按原文 chunk 切分后映射成多条向量文档。"""
    documents: list[VectorDocument] = []
    for chunk in chunk_event_content(event):
        documents.append(
            VectorDocument(
                doc_id=f"event_chunk:{event.id}:{chunk.chunk_index}",
                doc_type="conversation_chunk",
                sql_id=event.id,
                event_id=event.event_id,
                user_id=event.user_id,
                session_id=event.session_id,
                content=chunk.content,
                chunk_index=chunk.chunk_index,
                role=chunk.role,
                created_at=event.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                content_hash=_content_hash(chunk.content),
                embedding_model=embedding_model,
            )
        )
    return documents


def build_vector_document_for_event_summary(event: MemoryEvent, embedding_model: str) -> VectorDocument | None:
    """把事件摘要映射成摘要向量文档；这一路是长文本 recall 的主入口。"""
    summary_text = (event.summary_text or "").strip()
    if not summary_text:
        return None
    return VectorDocument(
        doc_id=f"event_summary:{event.id}",
        doc_type="conversation_summary",
        sql_id=event.id,
        event_id=event.event_id,
        user_id=event.user_id,
        session_id=event.session_id,
        content=summary_text,
        chunk_index=0,
        role=_event_role_label(event),
        created_at=event.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        content_hash=_content_hash(summary_text),
        embedding_model=embedding_model,
    )


def build_vector_documents_for_conversation(conversation: Conversation, embedding_model: str) -> list[VectorDocument]:
    """兼容旧接口：仍允许按 conversation 视图补建原文 chunk 索引。"""
    content = conversation.content.strip()
    if not content:
        return []
    documents: list[VectorDocument] = []
    for index, start in enumerate(range(0, len(content), MAX_EVENT_CHUNK_CHARS)):
        chunk = content[start : start + MAX_EVENT_CHUNK_CHARS]
        documents.append(
            VectorDocument(
                doc_id=f"conversation:{conversation.id}:{index}",
                doc_type="conversation_chunk",
                sql_id=conversation.id,
                event_id=conversation.event_id,
                user_id=conversation.user_id,
                session_id=conversation.session_id,
                content=chunk,
                chunk_index=index,
                role=conversation.role,
                created_at=conversation.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                content_hash=_content_hash(chunk),
                embedding_model=embedding_model,
            )
        )
    return documents


async def upsert_documents(documents: list[VectorDocument]) -> None:
    """对一批向量文档做 embedding 后写入 Milvus。"""
    if not documents:
        return
    vectors, embedding_model = await embed_texts([document.content for document in documents])
    normalized_documents = [
        VectorDocument(
            doc_id=document.doc_id,
            doc_type=document.doc_type,
            sql_id=document.sql_id,
            event_id=document.event_id,
            user_id=document.user_id,
            session_id=document.session_id,
            content=document.content,
            chunk_index=document.chunk_index,
            role=document.role,
            created_at=document.created_at,
            content_hash=document.content_hash,
            embedding_model=embedding_model,
            is_active=document.is_active,
        )
        for document in documents
    ]
    get_milvus_index().upsert_documents(normalized_documents, vectors)


async def search_vectors(
    query: str,
    *,
    user_id: str,
    session_id: str | None,
    limit_by_type: dict[str, int] | None = None,
    top_k: int = 12,
) -> list[VectorSearchHit]:
    """把查询向量化后在 Milvus 检索。"""
    embedding = await embed_text(query)
    return get_milvus_index().search(
        embedding.vector,
        doc_types=["persona", "scenario", "memory", "conversation_summary", "conversation_chunk"],
        user_id=user_id,
        session_id=session_id,
        limit_by_type=limit_by_type,
        top_k=top_k,
    )


async def search_similar_documents(
    content: str,
    *,
    doc_type: str,
    user_id: str,
    session_id: str | None = None,
    top_k: int = 5,
) -> list[VectorSearchHit]:
    """用于向量判重的局部搜索。"""
    embedding = await embed_text(content)
    return get_milvus_index().search(
        embedding.vector,
        doc_types=[doc_type],
        user_id=user_id,
        session_id=session_id,
        limit_by_type={doc_type: top_k},
        top_k=top_k,
    )
