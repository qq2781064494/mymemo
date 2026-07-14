"""事件派生块模型。

这里保存的是从事件真源派生出来的文本表示：
- raw: 原始正文切块
- summary: 摘要切块
- ocr / parsed_document: 为后续多模态解析预留

它们都不是事实真源，只是稳定的 SQL 派生表示，方便：
- 回表解释
- 向量索引复用
- 长文本提取时拿辅助上下文
"""

from datetime import datetime

from sqlalchemy import JSON, DateTime, Index, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class EventChunk(Base):
    """事件的稳定派生文本块。"""

    __tablename__ = "event_chunks"
    __table_args__ = (
        UniqueConstraint("event_id", "chunk_type", "chunk_index", name="uq_event_chunks_scope"),
        Index("ix_event_chunks_event_id", "event_id"),
        Index("ix_event_chunks_chunk_type", "chunk_type"),
        Index("ix_event_chunks_content_hash", "content_hash"),
    )

    long_text_type = Text().with_variant(LONGTEXT(), "mysql")

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    # event_id + chunk_type + chunk_index 唯一确定一个派生块，便于幂等重建。
    event_id: Mapped[int] = mapped_column(nullable=False)
    chunk_index: Mapped[int] = mapped_column(nullable=False)
    # chunk_type 区分 raw/summary/ocr 等不同派生来源，避免后续检索混用语义不一致的文本。
    chunk_type: Mapped[str] = mapped_column(String(64), nullable=False)
    content: Mapped[str] = mapped_column(long_text_type, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    # source_span 记录该块对应原文哪一段，回表解释时可以定位到真源区间。
    source_span: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
    )
