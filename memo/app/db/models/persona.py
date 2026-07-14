"""稳定用户画像表模型。"""

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Index, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class Persona(Base):
    """存储按 user_id 聚合的稳定用户画像版本。"""

    __tablename__ = "personas"
    __table_args__ = (
        Index("ix_personas_user_id", "user_id"),
        Index("ix_personas_status", "status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    # persona 采用版本化而不是原地覆盖，方便 diff、review、rollback 和审计导出。
    version: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")
    # content 是当前稳定画像文本；它来自场景归纳，而不是直接拼接原始消息。
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # source_scenario_ids 保留画像证据链，后续可以解释“这段 persona 是由哪些场景支撑的”。
    source_scenario_ids: Mapped[list[int] | dict[str, Any] | None] = mapped_column(JSON, nullable=True)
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
