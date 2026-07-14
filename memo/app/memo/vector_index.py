"""向量索引服务：负责切块、向量化、Milvus 写入检索与 SQL 回表映射。

这里所有写入 Milvus 的对象都只是“派生表示”或“检索副本”：
- `conversation_chunk` 来自事件真源切块
- `conversation_summary` 来自长文本摘要
- `memory/scenario/persona` 来自语义层对象

真正的事实真源仍然在 MySQL：
- 文本事件真源：`memory_events`
- 文件附件真源：sandbox 中的真实文件
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

from app.db.models.event import MemoryEvent
from app.db.models.event_chunk import EventChunk
from app.db.models.memory import Memory
from app.db.models.persona import Persona
from app.db.models.scenario import Scenario
from app.integrations.embedding import get_embedding_client
from app.integrations.milvus import get_milvus_index
from app.memo.types import EmbeddingResult
from app.memo.types import VectorDocument
from app.memo.types import VectorSearchHit


MAX_EVENT_CHUNK_CHARS = 500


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


def chunk_text_content(
    content: str,
    *,
    chunk_size: int = MAX_EVENT_CHUNK_CHARS,
) -> list[dict[str, Any]]:
    """把一段文本按固定窗口切成稳定 chunk 数据。"""
    normalized = content.strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        # 短文本保持单块，避免无意义切分导致 recall 时命中粒度过碎。
        return [
            {
                "chunk_index": 0,
                "content": normalized,
                "content_hash": _content_hash(normalized),
                "source_span": {"start": 0, "end": len(normalized)},
            }
        ]
    chunks: list[dict[str, Any]] = []
    for index, start in enumerate(range(0, len(normalized), chunk_size)):
        chunk_text = normalized[start : start + chunk_size]
        # source_span 记录每个派生块对应原文的字符区间，后续回表解释更容易定位。
        chunks.append(
            {
                "chunk_index": index,
                "content": chunk_text,
                "content_hash": _content_hash(chunk_text),
                "source_span": {"start": start, "end": start + len(chunk_text)},
            }
        )
    return chunks


def build_raw_event_chunks(event: MemoryEvent) -> list[dict[str, Any]]:
    """从事件真源生成 raw chunk 派生表示。"""
    content = (event.content_text or "").strip()
    if not content:
        return []
    return chunk_text_content(content, chunk_size=MAX_EVENT_CHUNK_CHARS)


def build_summary_event_chunks(event: MemoryEvent) -> list[dict[str, Any]]:
    """从事件摘要生成 summary chunk 派生表示。"""
    summary_text = (event.summary_text or "").strip()
    if not summary_text:
        return []
    return chunk_text_content(summary_text, chunk_size=MAX_EVENT_CHUNK_CHARS)


async def embed_text(text: str) -> EmbeddingResult:
    """调用 embedding 服务生成单条文本向量。"""
    import httpx

    config = get_embedding_client()
    headers = {"Authorization": f"Bearer {config.api_key}"}
    async with httpx.AsyncClient(timeout=config.timeout_seconds) as client:
        # 这里直接走 OpenAI-compatible `/embeddings` 接口，
        # 保持和 provider 无关的最小协议，避免上层调用关心具体供应商差异。
        response = await client.post(
            f"{config.base_url.rstrip('/')}/embeddings",
            headers=headers,
            json={"model": config.model, "input": text},
        )
        response.raise_for_status()
        payload = response.json()
    data = payload.get("data") or []
    if not data:
        # embedding 缺 data 时不能静默返回空向量，否则后续写 Milvus 会留下难排查的坏数据。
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
    content = memory.content
    if getattr(memory, "scene_hint", None):
        # scene_hint 一并写入向量文本，能让后续搜索更容易命中同主题长期记忆簇。
        content = f"[scene_hint] {memory.scene_hint}\n{content}"
    return VectorDocument(
        doc_id=f"memory:{memory.id}",
        doc_type="memory",
        sql_id=memory.id,
        event_id=None,
        user_id=memory.user_id,
        session_id=memory.session_id,
        content=content,
        chunk_index=0,
        role=None,
        created_at=memory.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        content_hash=_content_hash(content),
        embedding_model=embedding_model,
    )


def build_vector_document_for_scenario(scenario: Scenario, embedding_model: str) -> VectorDocument:
    """把一条 L2 场景转换成可写入向量库的文档对象。"""
    content = (
        f"[scenario_type] {getattr(scenario, 'scenario_type', 'general') or 'general'}\n"
        f"[heat] {getattr(scenario, 'heat', 1) or 1}\n"
        f"[evidence_count] {getattr(scenario, 'evidence_count', 0) or 0}\n"
        f"{scenario.title}\n{scenario.summary}"
    )
    return VectorDocument(
        doc_id=f"scenario:{scenario.id}",
        doc_type="scenario",
        sql_id=scenario.id,
        event_id=None,
        user_id=scenario.user_id,
        session_id=scenario.session_id,
        content=content,
        chunk_index=0,
        role=None,
        created_at=scenario.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        content_hash=_content_hash(content),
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


def build_vector_documents_for_event(
    event: MemoryEvent,
    embedding_model: str,
    *,
    chunk_rows: list[EventChunk] | None = None,
) -> list[VectorDocument]:
    """把事件 raw chunk 派生块映射成多条向量文档。"""
    documents: list[VectorDocument] = []
    rows = chunk_rows
    if rows is None:
        # 没有持久化 chunk 行时允许现算，方便测试和重建流程复用同一套映射逻辑。
        synthesized = build_raw_event_chunks(event)
        rows = [
            EventChunk(
                event_id=event.id,
                chunk_index=int(chunk["chunk_index"]),
                chunk_type="raw",
                content=str(chunk["content"]),
                content_hash=str(chunk["content_hash"]),
                source_span=chunk.get("source_span"),
            )
            for chunk in synthesized
        ]
    for chunk in rows:
        # sql_id 指向事件主键，content 则是该事件的一段派生文本；两者需要同时保留。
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
                role=_event_role_label(event),
                created_at=event.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                content_hash=chunk.content_hash,
                embedding_model=embedding_model,
            )
        )
    return documents


def build_vector_documents_for_event_summary(
    event: MemoryEvent,
    embedding_model: str,
    *,
    chunk_rows: list[EventChunk] | None = None,
) -> list[VectorDocument]:
    """把事件 summary chunk 映射成摘要向量文档。"""
    rows = chunk_rows
    if rows is None:
        # 摘要块和原文块分开建 doc_type，避免 recall 混淆“压缩语义”和“原始证据片段”。
        synthesized = build_summary_event_chunks(event)
        rows = [
            EventChunk(
                event_id=event.id,
                chunk_index=int(chunk["chunk_index"]),
                chunk_type="summary",
                content=str(chunk["content"]),
                content_hash=str(chunk["content_hash"]),
                source_span=chunk.get("source_span"),
            )
            for chunk in synthesized
        ]
    if not rows:
        return []
    documents: list[VectorDocument] = []
    for chunk in rows:
        documents.append(
            VectorDocument(
                doc_id=f"event_summary:{event.id}:{chunk.chunk_index}",
                doc_type="conversation_summary",
                sql_id=event.id,
                event_id=event.event_id,
                user_id=event.user_id,
                session_id=event.session_id,
                content=chunk.content,
                chunk_index=chunk.chunk_index,
                role=_event_role_label(event),
                created_at=event.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                content_hash=chunk.content_hash,
                embedding_model=embedding_model,
            )
        )
    return documents


def build_vector_document_for_event_summary(event: MemoryEvent, embedding_model: str) -> VectorDocument | None:
    """兼容旧测试/旧调用：如果只有一个摘要块，仍允许取单文档。"""
    summary_chunks = build_summary_event_chunks(event)
    if not summary_chunks:
        return None
    row = summary_chunks[0]
    return VectorDocument(
        doc_id=f"event_summary:{event.id}:{row['chunk_index']}",
        doc_type="conversation_summary",
        sql_id=event.id,
        event_id=event.event_id,
        user_id=event.user_id,
        session_id=event.session_id,
        content=row["content"],
        chunk_index=row["chunk_index"],
        role=_event_role_label(event),
        created_at=event.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        content_hash=row["content_hash"],
        embedding_model=embedding_model,
    )


def _upsert_keyword_documents(documents: list[VectorDocument]) -> None:
    """延迟导入 BM25 索引，避免 app.memo 包初始化时形成循环依赖。"""
    from app.integrations.keyword_index import upsert_documents as keyword_upsert_documents

    keyword_upsert_documents(documents)


async def upsert_documents(documents: list[VectorDocument]) -> None:
    """对一批向量文档做 embedding 后写入 Milvus。"""
    if not documents:
        # 空批次直接返回，避免产生无意义的 embedding 请求。
        return
    # 先统一做 embedding，再批量 upsert，避免每条文档各自写索引导致吞吐和一致性都变差。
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
    # embedding_model 以后端真实返回值为准回写到 metadata，
    # 这样诊断时能知道文档到底是用哪个模型编码的。
    get_milvus_index().upsert_documents(normalized_documents, vectors)
    # BM25 是独立关键词检索副本，复用同一批文档元数据，便于 reindex 一次同步两条 lane。
    _upsert_keyword_documents(normalized_documents)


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
    # 这里只负责召回候选，不负责最终上下文拼装；层级裁剪仍留给 recall.py。
    # recall 主搜索总是跨 persona/scenario/memory/summary/raw chunk 多层一起查，
    # 再由 recall.py 负责按路由、预算和证据需求做后续裁剪。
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
    # 判重和 recall 的目标不同：这里追求“是否已有近义副本”，不是“给模型组上下文”。
    # 判重只在单一 doc_type 内比较，避免 persona 和 scenario 这类不同层语义互相污染。
    return get_milvus_index().search(
        embedding.vector,
        doc_types=[doc_type],
        user_id=user_id,
        session_id=session_id,
        limit_by_type={doc_type: top_k},
        top_k=top_k,
    )
