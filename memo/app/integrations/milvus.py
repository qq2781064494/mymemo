"""Milvus 集成层：负责 collection 初始化、向量写入、检索与删除。"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from typing import Any

from app.core.config import get_settings
from app.memo.types import VectorDocument
from app.memo.types import VectorSearchHit

try:
    from pymilvus import Collection
    from pymilvus import CollectionSchema
    from pymilvus import DataType
    from pymilvus import FieldSchema
    from pymilvus import MilvusClient
    from pymilvus import connections
    from pymilvus.utility import has_collection
except Exception:  # pragma: no cover - 允许本地未安装 pymilvus 时以明确错误降级
    Collection = CollectionSchema = DataType = FieldSchema = MilvusClient = None
    connections = None
    has_collection = None


class InMemoryMilvusStore:
    """测试和本地无 Milvus 环境下的轻量回退实现。"""

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}

    def upsert(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            self._rows[row["doc_id"]] = row

    def delete(self, doc_ids: list[str]) -> None:
        for doc_id in doc_ids:
            self._rows.pop(doc_id, None)

    def search(
        self,
        vector: list[float],
        *,
        doc_types: list[str] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        limit: int = 10,
    ) -> list[VectorSearchHit]:
        # 回退实现不做真实向量相似度，只按过滤条件返回最近写入对象。
        hits: list[VectorSearchHit] = []
        for row in reversed(list(self._rows.values())):
            if doc_types and row["doc_type"] not in doc_types:
                continue
            if user_id and row["user_id"] != user_id:
                continue
            if session_id and row["session_id"] != session_id:
                continue
            hits.append(
                VectorSearchHit(
                    doc_type=row["doc_type"],
                    sql_id=row["sql_id"],
                    event_id=row.get("event_id") or None,
                    user_id=row["user_id"],
                    session_id=row["session_id"],
                    chunk_index=row["chunk_index"],
                    role=row["role"],
                    score=float(row.get("score", 0.0)),
                    content_hash=row["content_hash"],
                )
            )
            if len(hits) >= limit:
                break
        return hits

    def list_documents(
        self,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        doc_types: list[str] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """调试面板用：列出最近写入的向量文档元信息。"""
        rows: list[dict[str, Any]] = []
        for row in reversed(list(self._rows.values())):
            if user_id and row["user_id"] != user_id:
                continue
            if session_id and row["session_id"] != session_id:
                continue
            if doc_types and row["doc_type"] not in doc_types:
                continue
            rows.append(dict(row))
            if len(rows) >= limit:
                break
        return rows


class MemoMilvusIndex:
    """对单 collection 的 Milvus 读写封装。"""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._collection_name = self._settings.MILVUS_COLLECTION_NAME
        self._fallback_store = InMemoryMilvusStore()
        self._milvus_available = MilvusClient is not None and connections is not None

    def _ensure_collection(self, dim: int) -> None:
        """按需要初始化统一 collection。"""
        if not self._milvus_available:
            return
        connections.connect(alias="default", host=self._settings.MILVUS_HOST, port=self._settings.MILVUS_PORT)
        if has_collection(self._collection_name):
            # collection 已存在时只复用，不重复建 schema/index，
            # 避免每次 upsert 都做昂贵初始化。
            return
        fields = [
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=255, is_primary=True, auto_id=False),
            FieldSchema(name="doc_type", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="sql_id", dtype=DataType.INT64),
            FieldSchema(name="event_id", dtype=DataType.VARCHAR, max_length=128, is_nullable=True),
            FieldSchema(name="user_id", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="session_id", dtype=DataType.VARCHAR, max_length=128, is_nullable=True),
            FieldSchema(name="chunk_index", dtype=DataType.INT64),
            FieldSchema(name="role", dtype=DataType.VARCHAR, max_length=32, is_nullable=True),
            FieldSchema(name="created_at", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="content_hash", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="embedding_model", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="is_active", dtype=DataType.BOOL),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
        ]
        schema = CollectionSchema(fields=fields, description="memo vector documents")
        collection = Collection(name=self._collection_name, schema=schema, consistency_level=self._settings.MILVUS_CONSISTENCY_LEVEL)
        collection.create_index(
            field_name="vector",
            index_params={"index_type": self._settings.MILVUS_INDEX_TYPE, "metric_type": self._settings.MILVUS_METRIC_TYPE},
        )
        # 建完索引后立即 load，确保后续 upsert/search 能在同一进程里直接使用。
        collection.load()

    def _get_collection(self) -> Collection | None:
        if not self._milvus_available:
            return None
        connections.connect(alias="default", host=self._settings.MILVUS_HOST, port=self._settings.MILVUS_PORT)
        collection = Collection(self._collection_name)
        collection.load()
        return collection

    def upsert_documents(self, documents: list[VectorDocument], vectors: list[list[float]]) -> None:
        """写入或覆盖一批向量文档。"""
        if not documents or not vectors:
            return
        dim = len(vectors[0])
        rows = []
        for document, vector in zip(documents, vectors, strict=True):
            rows.append(
                {
                    "doc_id": document.doc_id,
                    "doc_type": document.doc_type,
                    "sql_id": document.sql_id,
                    "event_id": document.event_id or "",
                    "user_id": document.user_id,
                    "session_id": document.session_id or "",
                    "chunk_index": document.chunk_index,
                    "role": document.role or "",
                    "created_at": document.created_at,
                    "content_hash": document.content_hash,
                    "embedding_model": document.embedding_model,
                    "is_active": document.is_active,
                    "vector": vector,
                }
            )
        if not self._milvus_available:
            # 本地无 Milvus 时退回内存实现，保证开发/测试环境仍能走通召回主链。
            self._fallback_store.upsert(rows)
            return
        self._ensure_collection(dim)
        client = MilvusClient(uri=self._settings.milvus_uri)
        client.upsert(collection_name=self._collection_name, data=rows)

    def delete_documents(self, doc_ids: list[str]) -> None:
        """按 doc_id 删除旧索引。"""
        if not doc_ids:
            return
        if not self._milvus_available:
            self._fallback_store.delete(doc_ids)
            return
        client = MilvusClient(uri=self._settings.milvus_uri)
        ids = ",".join(f'"{doc_id}"' for doc_id in doc_ids)
        client.delete(collection_name=self._collection_name, filter=f"doc_id in [{ids}]")

    def search(
        self,
        vector: list[float],
        *,
        doc_types: list[str] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        limit_by_type: dict[str, int] | None = None,
        top_k: int = 12,
    ) -> list[VectorSearchHit]:
        """按类型与用户范围执行一次向量检索。"""
        if not vector:
            return []
        if not self._milvus_available:
            # fallback store 不做真实向量相似度，只提供“有过滤条件的最近写入结果”，
            # 主要服务测试和无 Milvus 的本地环境。
            raw_hits = self._fallback_store.search(
                vector,
                doc_types=doc_types,
                user_id=user_id,
                session_id=session_id,
                limit=top_k,
            )
            return _limit_hits_by_type(raw_hits, limit_by_type)
        client = MilvusClient(uri=self._settings.milvus_uri)
        filters = []
        if doc_types:
            type_expr = ",".join(f'"{doc_type}"' for doc_type in doc_types)
            filters.append(f"doc_type in [{type_expr}]")
        if user_id:
            filters.append(f'user_id == "{user_id}"')
        if session_id:
            filters.append(f'session_id == "{session_id}"')
        # filter_expr 只负责用户/会话/类型裁剪；真正的相似度排序仍由 Milvus ANN 搜索给出。
        filter_expr = " and ".join(filters) if filters else ""
        results = client.search(
            collection_name=self._collection_name,
            data=[vector],
            anns_field="vector",
            limit=top_k,
            filter=filter_expr or None,
            output_fields=["doc_type", "sql_id", "event_id", "user_id", "session_id", "chunk_index", "role", "content_hash"],
        )
        hits: list[VectorSearchHit] = []
        for item in results[0]:
            entity = item["entity"]
            hits.append(
                VectorSearchHit(
                    doc_type=entity["doc_type"],
                    sql_id=int(entity["sql_id"]),
                    event_id=entity.get("event_id") or None,
                    user_id=entity["user_id"],
                    session_id=entity.get("session_id") or None,
                    chunk_index=int(entity.get("chunk_index") or 0),
                    role=entity.get("role") or None,
                    score=float(item["distance"]),
                    content_hash=entity.get("content_hash") or "",
                )
            )
        return _limit_hits_by_type(hits, limit_by_type)

    def list_documents(
        self,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        doc_types: list[str] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """调试面板用：读取 collection 中的向量文档元信息。"""
        if not self._milvus_available:
            return self._fallback_store.list_documents(
                user_id=user_id,
                session_id=session_id,
                doc_types=doc_types,
                limit=limit,
            )
        client = MilvusClient(uri=self._settings.milvus_uri)
        filters = []
        if user_id:
            filters.append(f'user_id == "{user_id}"')
        if session_id:
            filters.append(f'session_id == "{session_id}"')
        if doc_types:
            type_expr = ",".join(f'"{doc_type}"' for doc_type in doc_types)
            filters.append(f"doc_type in [{type_expr}]")
        filter_expr = " and ".join(filters) if filters else ""
        try:
            rows = client.query(
                collection_name=self._collection_name,
                filter=filter_expr or None,
                output_fields=[
                    "doc_id",
                    "doc_type",
                    "sql_id",
                    "event_id",
                    "user_id",
                    "session_id",
                    "chunk_index",
                    "role",
                    "created_at",
                    "content_hash",
                    "embedding_model",
                    "is_active",
                ],
                limit=limit,
            )
        except Exception:
            return []
        return list(rows or [])

    def ping(self) -> bool:
        """探测 Milvus 是否可连。"""
        if not self._milvus_available:
            return False
        try:
            connections.connect(alias="default", host=self._settings.MILVUS_HOST, port=self._settings.MILVUS_PORT)
            return True
        except Exception:
            return False


def _limit_hits_by_type(
    hits: list[VectorSearchHit],
    limit_by_type: dict[str, int] | None,
) -> list[VectorSearchHit]:
    """按 doc_type 单独限额，避免单类结果淹没其他层。"""
    if not limit_by_type:
        return hits
    grouped: dict[str, list[VectorSearchHit]] = defaultdict(list)
    for hit in hits:
        if len(grouped[hit.doc_type]) >= limit_by_type.get(hit.doc_type, 0):
            continue
        grouped[hit.doc_type].append(hit)
    ordered: list[VectorSearchHit] = []
    # 输出顺序固定为 persona -> scenario -> memory -> summary -> raw，
    # 这样 recall 主链和诊断输出都能保持稳定层优先的阅读顺序。
    for doc_type in ("persona", "scenario", "memory", "conversation_summary", "conversation_chunk"):
        ordered.extend(grouped.get(doc_type, []))
    return ordered


@lru_cache(maxsize=1)
def get_milvus_index() -> MemoMilvusIndex:
    """返回单例 Milvus 索引封装。"""
    return MemoMilvusIndex()
