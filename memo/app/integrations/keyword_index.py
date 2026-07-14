"""本地 BM25 关键词索引：为 recall keyword lane 提供独立检索副本。

这个模块只维护可重建的检索副本，真源仍然是 MySQL。它故意不引入
额外服务或第三方搜索依赖，用 SQLite 持久化文档元数据和倒排词频。
"""

from __future__ import annotations

from collections import Counter
from collections import defaultdict
from functools import lru_cache
import math
from pathlib import Path
import re
import sqlite3
from typing import Any

from app.core.config import get_settings
from app.memo.types import VectorDocument
from app.memo.types import VectorSearchHit


BM25_K1 = 1.5
BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    """轻量 tokenizer：英文/数字按词，中文保留 unigram + bigram。"""
    tokens: list[str] = []
    normalized = (text or "").lower()
    for piece in re.findall(r"[A-Za-z0-9_]{2,}|[\u4e00-\u9fff]+", normalized):
        if re.fullmatch(r"[A-Za-z0-9_]+", piece):
            tokens.append(piece)
            continue
        chars = list(piece)
        tokens.extend(chars)
        tokens.extend(["".join(chars[index : index + 2]) for index in range(len(chars) - 1)])
    return [token for token in tokens if token.strip()]


class KeywordIndex:
    """SQLite-backed BM25 index for memo keyword recall."""

    def __init__(self, path: str | Path | None = None) -> None:
        settings = get_settings()
        self.path = Path(path or settings.bm25_index_path)

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.path))
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        self._ensure_schema(connection)
        return connection

    def _ensure_schema(self, connection: sqlite3.Connection) -> None:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                doc_type TEXT NOT NULL,
                sql_id INTEGER NOT NULL,
                event_id TEXT,
                user_id TEXT NOT NULL,
                session_id TEXT,
                chunk_index INTEGER NOT NULL,
                role TEXT,
                content_hash TEXT NOT NULL,
                content TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                created_at TEXT,
                embedding_model TEXT,
                is_active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS terms (
                term TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                term_count INTEGER NOT NULL,
                PRIMARY KEY (term, doc_id),
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS ix_keyword_terms_term ON terms(term);
            CREATE INDEX IF NOT EXISTS ix_keyword_documents_scope ON documents(user_id, session_id, doc_type);
            """
        )

    def upsert_documents(self, documents: list[VectorDocument]) -> None:
        """写入或覆盖一批文档的 BM25 索引。"""
        if not documents:
            return
        with self._connect() as connection:
            doc_ids = [document.doc_id for document in documents]
            connection.executemany("DELETE FROM terms WHERE doc_id = ?", [(doc_id,) for doc_id in doc_ids])
            connection.executemany("DELETE FROM documents WHERE doc_id = ?", [(doc_id,) for doc_id in doc_ids])
            for document in documents:
                tokens = tokenize(document.content)
                counts = Counter(tokens)
                connection.execute(
                    """
                    INSERT INTO documents (
                        doc_id, doc_type, sql_id, event_id, user_id, session_id,
                        chunk_index, role, content_hash, content, token_count,
                        created_at, embedding_model, is_active
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document.doc_id,
                        document.doc_type,
                        int(document.sql_id),
                        document.event_id,
                        document.user_id,
                        document.session_id,
                        int(document.chunk_index),
                        document.role,
                        document.content_hash,
                        document.content,
                        max(1, len(tokens)),
                        document.created_at,
                        document.embedding_model,
                        1 if document.is_active else 0,
                    ),
                )
                connection.executemany(
                    "INSERT INTO terms (term, doc_id, term_count) VALUES (?, ?, ?)",
                    [(term, document.doc_id, count) for term, count in counts.items()],
                )

    def delete_by_scope(
        self,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        doc_types: list[str] | None = None,
    ) -> dict[str, Any]:
        """删除指定范围的关键词索引副本。"""
        if not self.path.exists():
            return {"count": 0, "doc_ids": [], "truncated": False}
        where: list[str] = []
        params: list[Any] = []
        if user_id:
            where.append("user_id = ?")
            params.append(user_id)
        if session_id:
            where.append("session_id = ?")
            params.append(session_id)
        if doc_types:
            where.append(f"doc_type IN ({','.join('?' for _ in doc_types)})")
            params.extend(doc_types)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        with self._connect() as connection:
            rows = connection.execute(f"SELECT doc_id FROM documents {clause}", params).fetchall()
            doc_ids = [str(row["doc_id"]) for row in rows]
            if doc_ids:
                connection.executemany("DELETE FROM terms WHERE doc_id = ?", [(doc_id,) for doc_id in doc_ids])
                connection.executemany("DELETE FROM documents WHERE doc_id = ?", [(doc_id,) for doc_id in doc_ids])
        return {"count": len(doc_ids), "doc_ids": doc_ids[:100], "truncated": len(doc_ids) > 100}

    def list_documents(
        self,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        doc_types: list[str] | None = None,
        limit: int = 10000,
    ) -> list[dict[str, Any]]:
        """列出指定范围的 BM25 文档元数据，供 dry-run/诊断使用。"""
        if not self.path.exists():
            return []
        where: list[str] = []
        params: list[Any] = []
        if user_id:
            where.append("user_id = ?")
            params.append(user_id)
        if session_id:
            where.append("session_id = ?")
            params.append(session_id)
        if doc_types:
            where.append(f"doc_type IN ({','.join('?' for _ in doc_types)})")
            params.extend(doc_types)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT doc_id, doc_type, sql_id, user_id, session_id FROM documents {clause} LIMIT ?",
                [*params, limit],
            ).fetchall()
        return [dict(row) for row in rows]

    def search(
        self,
        query: str,
        *,
        user_id: str,
        session_id: str | None = None,
        limit_by_type: dict[str, int] | None = None,
        top_k: int = 50,
    ) -> list[VectorSearchHit]:
        """按 BM25 检索，返回与 recall 统一的 VectorSearchHit。"""
        if not self.path.exists():
            return []
        query_terms = tokenize(query)
        if not query_terms:
            return []
        term_counts = Counter(query_terms)
        unique_terms = list(term_counts)
        with self._connect() as connection:
            total_docs = int(connection.execute("SELECT COUNT(*) FROM documents WHERE is_active = 1").fetchone()[0] or 0)
            if total_docs <= 0:
                return []
            avg_len = float(connection.execute("SELECT AVG(token_count) FROM documents WHERE is_active = 1").fetchone()[0] or 1.0)
            placeholders = ",".join("?" for _ in unique_terms)
            scope_sql = ["d.user_id = ?", "d.is_active = 1"]
            params: list[Any] = list(unique_terms) + [user_id]
            if session_id:
                scope_sql.append("(d.session_id = ? OR d.session_id IS NULL)")
                params.append(session_id)
            if limit_by_type:
                doc_types = [doc_type for doc_type, limit in limit_by_type.items() if limit > 0]
                if not doc_types:
                    return []
                scope_sql.append(f"d.doc_type IN ({','.join('?' for _ in doc_types)})")
                params.extend(doc_types)
            rows = connection.execute(
                f"""
                SELECT d.*, t.term, t.term_count
                FROM terms t
                JOIN documents d ON d.doc_id = t.doc_id
                WHERE t.term IN ({placeholders}) AND {' AND '.join(scope_sql)}
                """,
                params,
            ).fetchall()
            if not rows:
                return []
            doc_freq = {
                term: int(connection.execute("SELECT COUNT(*) FROM terms WHERE term = ?", (term,)).fetchone()[0] or 0)
                for term in unique_terms
            }

        by_doc: dict[str, dict[str, Any]] = {}
        term_freqs: dict[str, dict[str, int]] = defaultdict(dict)
        for row in rows:
            doc = by_doc.setdefault(str(row["doc_id"]), dict(row))
            term_freqs[str(row["doc_id"])][str(row["term"])] = int(row["term_count"])
            doc["token_count"] = int(row["token_count"] or 1)

        hits: list[VectorSearchHit] = []
        for doc_id, doc in by_doc.items():
            score = 0.0
            doc_len = max(1, int(doc["token_count"]))
            for term, query_count in term_counts.items():
                tf = term_freqs[doc_id].get(term, 0)
                if tf <= 0:
                    continue
                df = max(1, doc_freq.get(term, 1))
                idf = max(0.0, math.log(1 + (total_docs - df + 0.5) / (df + 0.5)))
                denominator = tf + BM25_K1 * (1 - BM25_B + BM25_B * doc_len / max(1.0, avg_len))
                score += query_count * idf * (tf * (BM25_K1 + 1)) / max(denominator, 1e-9)
            if score <= 0:
                continue
            hits.append(
                VectorSearchHit(
                    doc_type=doc["doc_type"],
                    sql_id=int(doc["sql_id"]),
                    event_id=doc["event_id"] or None,
                    user_id=doc["user_id"],
                    session_id=doc["session_id"] or None,
                    chunk_index=int(doc["chunk_index"] or 0),
                    role=doc["role"] or None,
                    score=score,
                    content_hash=doc["content_hash"] or "",
                )
            )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return _limit_hits_by_type(hits[:top_k], limit_by_type)

    def status(self) -> dict[str, Any]:
        """返回索引文件和文档数量，供运维状态页展示。"""
        if not self.path.exists():
            return {"path": str(self.path), "exists": False, "document_count": 0}
        with self._connect() as connection:
            count = int(connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] or 0)
        return {"path": str(self.path), "exists": True, "document_count": count}


def _limit_hits_by_type(hits: list[VectorSearchHit], limit_by_type: dict[str, int] | None) -> list[VectorSearchHit]:
    if not limit_by_type:
        return hits
    grouped: dict[str, list[VectorSearchHit]] = defaultdict(list)
    for hit in hits:
        if len(grouped[hit.doc_type]) >= limit_by_type.get(hit.doc_type, 0):
            continue
        grouped[hit.doc_type].append(hit)
    ordered: list[VectorSearchHit] = []
    for doc_type in ("persona", "scenario", "memory", "conversation_summary", "conversation_chunk"):
        ordered.extend(grouped.get(doc_type, []))
    return ordered


@lru_cache(maxsize=1)
def get_keyword_index() -> KeywordIndex:
    """返回进程内共享的 BM25 索引封装。"""
    return KeywordIndex()


def upsert_documents(documents: list[VectorDocument]) -> None:
    get_keyword_index().upsert_documents(documents)


def delete_by_scope(
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    doc_types: list[str] | None = None,
) -> dict[str, Any]:
    return get_keyword_index().delete_by_scope(user_id=user_id, session_id=session_id, doc_types=doc_types)


def list_documents(
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    doc_types: list[str] | None = None,
    limit: int = 10000,
) -> list[dict[str, Any]]:
    return get_keyword_index().list_documents(user_id=user_id, session_id=session_id, doc_types=doc_types, limit=limit)


def search(
    query: str,
    *,
    user_id: str,
    session_id: str | None = None,
    limit_by_type: dict[str, int] | None = None,
    top_k: int = 50,
) -> list[VectorSearchHit]:
    return get_keyword_index().search(
        query,
        user_id=user_id,
        session_id=session_id,
        limit_by_type=limit_by_type,
        top_k=top_k,
    )
