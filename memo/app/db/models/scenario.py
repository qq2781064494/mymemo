"""场景聚合表模型。"""

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Index, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class Scenario(Base):
    """存储由多条 L1 记忆聚合得到的长期主题场景块。"""

    __tablename__ = "scenarios"
    __table_args__ = (
        Index("ix_scenarios_user_id", "user_id"),
        Index("ix_scenarios_session_id", "session_id"),
        Index("ix_scenarios_status", "status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    session_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    # summary 是场景块当前的人类可读概括，不等于一次性模型摘要，后续会持续演化。
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    # source_memory_ids 保存“这个场景由哪些 L1 证据支撑”，用于审计、回表和回滚。
    source_memory_ids: Mapped[list[int] | dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # L2 场景不是一次性摘要，而是会被后续记忆持续更新、合并和加热的场景块。
    scenario_type: Mapped[str] = mapped_column(String(64), nullable=False, server_default="general")
    # heat/evidence_count/last_touched_at 用来表示场景活跃度，而不只是静态文本内容。
    heat: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")
    evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    last_touched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, server_default="active")
    embedding_status: Mapped[str] = mapped_column(String(32), nullable=False, server_default="pending")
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
