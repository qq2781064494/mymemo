"""事件真源表模型：保存完整的 agent capture 事件流。"""

from datetime import datetime

from sqlalchemy import JSON, DateTime, Index, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class MemoryEvent(Base):
    """上下文记忆系统的底层事实事件。"""

    __tablename__ = "memory_events"
    __table_args__ = (
        UniqueConstraint("event_id", name="uq_memory_events_event_id"),
        Index("ix_memory_events_user_id", "user_id"),
        Index("ix_memory_events_session_id", "session_id"),
        Index("ix_memory_events_turn_id", "turn_id"),
        Index("ix_memory_events_event_type", "event_type"),
        Index("ix_memory_events_source", "source"),
        Index("ix_memory_events_created_at", "created_at"),
        Index("ix_memory_events_request_id", "request_id"),
        Index(
            "ix_memory_events_dedupe_scope",
            "session_id",
            "turn_id",
            "event_type",
            "dedupe_key",
        ),
    )

    # 长文本事件会直接保存在真源表里；在 MySQL 下显式切到 LONGTEXT，
    # 避免只取消 Python 侧裁剪后，数据库层仍因 Text 容量不足被截断。
    long_text_type = Text().with_variant(LONGTEXT(), "mysql")

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(128), nullable=False)
    request_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False)
    turn_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    run_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    parent_event_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    actor: Mapped[str] = mapped_column(String(128), nullable=False, server_default="main_agent")
    status: Mapped[str] = mapped_column(String(32), nullable=False, server_default="done")
    content_text: Mapped[str | None] = mapped_column(long_text_type, nullable=True)
    content_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    summary_text: Mapped[str | None] = mapped_column(long_text_type, nullable=True)
    summary_status: Mapped[str] = mapped_column(String(32), nullable=False, server_default="not_needed")
    summary_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    dedupe_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
