"""本地 BM25 关键词索引测试。"""

from __future__ import annotations

from app.integrations.keyword_index import KeywordIndex
from app.memo import vector_index as vector_index_module
from app.memo.types import VectorDocument


def _doc(
    doc_id: str,
    *,
    doc_type: str = "memory",
    sql_id: int = 1,
    event_id: str | None = None,
    user_id: str = "u1",
    session_id: str | None = "s1",
    content: str = "用户偏好中文协作和简洁解释。",
) -> VectorDocument:
    return VectorDocument(
        doc_id=doc_id,
        doc_type=doc_type,
        sql_id=sql_id,
        event_id=event_id,
        user_id=user_id,
        session_id=session_id,
        content=content,
        chunk_index=0,
        role="user" if doc_type == "conversation_chunk" else None,
        created_at="2026-07-09 00:00:00",
        content_hash=f"hash-{doc_id}",
        embedding_model="bm25",
    )


def test_keyword_index_searches_chinese_memory(tmp_path):
    """upsert 后应能按中文 query 命中 memory。"""
    index = KeywordIndex(tmp_path / "bm25.sqlite3")
    index.upsert_documents([_doc("memory:1", sql_id=1)])

    hits = index.search("中文协作", user_id="u1", session_id="s1", limit_by_type={"memory": 3})

    assert [hit.sql_id for hit in hits] == [1]
    assert hits[0].doc_type == "memory"


def test_keyword_index_searches_conversation_chunk_and_scope(tmp_path):
    """L0 原话 chunk 应支持中文检索，并受 user/session scope 限制。"""
    index = KeywordIndex(tmp_path / "bm25.sqlite3")
    index.upsert_documents(
        [
            _doc("event_chunk:1:0", doc_type="conversation_chunk", sql_id=10, event_id="evt-10", content="请找出我最早说自己是谁的那句话。"),
            _doc("event_chunk:2:0", doc_type="conversation_chunk", sql_id=11, event_id="evt-11", user_id="u2", content="请找出我是谁。"),
        ]
    )

    hits = index.search("最早说自己是谁", user_id="u1", session_id="s1", limit_by_type={"conversation_chunk": 5})

    assert len(hits) == 1
    assert hits[0].event_id == "evt-10"


def test_keyword_index_upsert_replaces_existing_doc(tmp_path):
    """同一 doc_id 重复 upsert 不应产生重复命中。"""
    index = KeywordIndex(tmp_path / "bm25.sqlite3")
    index.upsert_documents([_doc("memory:1", sql_id=1, content="旧内容")])
    index.upsert_documents([_doc("memory:1", sql_id=1, content="新的中文偏好")])

    hits = index.search("中文偏好", user_id="u1", session_id="s1", limit_by_type={"memory": 5})

    assert len(hits) == 1
    assert hits[0].sql_id == 1


def test_keyword_index_limit_by_type_and_delete_scope(tmp_path):
    """limit_by_type 和 delete_by_scope 应按类型与范围生效。"""
    index = KeywordIndex(tmp_path / "bm25.sqlite3")
    index.upsert_documents(
        [
            _doc("memory:1", sql_id=1, content="中文偏好一"),
            _doc("memory:2", sql_id=2, content="中文偏好二"),
            _doc("scenario:3", doc_type="scenario", sql_id=3, content="中文协作场景"),
        ]
    )

    hits = index.search("中文", user_id="u1", session_id="s1", limit_by_type={"memory": 1, "scenario": 1})
    assert [hit.doc_type for hit in hits] == ["scenario", "memory"]
    assert sum(1 for hit in hits if hit.doc_type == "memory") == 1

    deleted = index.delete_by_scope(user_id="u1", session_id="s1", doc_types=["memory"])
    assert deleted["count"] == 2
    assert index.search("中文", user_id="u1", session_id="s1", limit_by_type={"memory": 5}) == []


async def _fake_embed_texts(texts):
    return [[1.0, 0.0] for _ in texts], "fake-embedding"


def test_vector_upsert_also_updates_keyword_index(monkeypatch):
    """统一 upsert 入口应同时写 Milvus 和 BM25。"""
    milvus_docs = []
    keyword_docs = []

    class FakeMilvusIndex:
        def upsert_documents(self, documents, vectors):
            milvus_docs.extend(documents)

    monkeypatch.setattr(vector_index_module, "embed_texts", _fake_embed_texts)
    monkeypatch.setattr(vector_index_module, "get_milvus_index", lambda: FakeMilvusIndex())
    monkeypatch.setattr(vector_index_module, "_upsert_keyword_documents", lambda documents: keyword_docs.extend(documents))

    import asyncio

    asyncio.run(vector_index_module.upsert_documents([_doc("memory:9", sql_id=9)]))

    assert [doc.doc_id for doc in milvus_docs] == ["memory:9"]
    assert [doc.doc_id for doc in keyword_docs] == ["memory:9"]
    assert keyword_docs[0].embedding_model == "fake-embedding"
