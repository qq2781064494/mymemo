"""消息事件与附件真源之间的关联表。"""

from datetime import datetime

from sqlalchemy import DateTime, Index, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class EventAttachment(Base):
    """把一条事件和一个附件对象绑定起来。"""

    __tablename__ = "event_attachments"
    __table_args__ = (
        UniqueConstraint("event_id", "attachment_id", name="uq_event_attachments_event_attachment"),
        Index("ix_event_attachments_event_id", "event_id"),
        Index("ix_event_attachments_attachment_id", "attachment_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    # 关联表只描述“关系”，不复制事件正文或附件元信息，避免双向数据漂移。
    event_id: Mapped[int] = mapped_column(nullable=False)
    attachment_id: Mapped[int] = mapped_column(nullable=False)
    # position 保留同一条消息内多个附件的原始顺序，方便 UI 回放时稳定还原。
    # 如果后续出现同一事件挂多个附件，这个顺序字段可以避免前端展示顺序抖动。
    position: Mapped[int] = mapped_column(nullable=False, server_default="0")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
    )
