"""记忆流水线调度状态表模型。"""

from datetime import datetime

from sqlalchemy import DateTime, Index, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class MemoPipelineState(Base):
    """记录某个 user/session 的渐进式记忆流水线状态。"""

    __tablename__ = "memo_pipeline_states"
    __table_args__ = (
        UniqueConstraint("user_id", "session_id", name="uq_memo_pipeline_user_session"),
        Index("ix_memo_pipeline_states_user_id", "user_id"),
        Index("ix_memo_pipeline_states_session_id", "session_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False)
    conversation_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    pending_conversation_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    last_extract_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)
    last_l2_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)
    last_persona_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)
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
