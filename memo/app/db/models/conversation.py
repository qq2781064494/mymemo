"""原始对话聊天视图模型。"""

from datetime import datetime

from sqlalchemy import JSON, DateTime, Index, String, Text, func
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class Conversation(Base):
    """存储聊天消息视图，底层真源是 memory_events 事件流。"""
    __tablename__ = "conversations"
    __table_args__ = (
        Index("ix_conversations_session_id", "session_id"),
        Index("ix_conversations_user_id", "user_id"),
        Index("ix_conversations_turn_id", "turn_id"),
        Index("ix_conversations_event_id", "event_id", unique=True),
    )

    long_text_type = Text().with_variant(LONGTEXT(), "mysql")

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    # event_id 指回底层事件真源；会话视图只是为了按聊天方式回放，不单独成为真源。
    event_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    turn_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    # content 面向聊天 UI 直接展示，因此允许长文本，但不在这里做复杂语义加工。
    content: Mapped[str] = mapped_column(long_text_type, nullable=False)
    # 聊天视图不复制附件正文，只保留与底层事件一致的结构化元信息，
    # 这样页面回放消息时仍能知道这条消息关联了哪些附件真源引用。
    content_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # embedding_status 记录这条聊天视图是否已经写入检索索引，便于追查回放层与 recall 层的一致性。
    embedding_status: Mapped[str] = mapped_column(String(32), nullable=False, server_default="pending")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
    )
