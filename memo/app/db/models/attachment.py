"""附件真源模型。

这一层保存的是附件对象本身的元信息，不是消息正文的一部分：
- 文件本体仍然在 sandbox / 对象存储
- 数据库里保存回源所需的身份、路径、哈希和处理状态
- 一条消息和一个附件之间的关系，交给 event_attachments 维护
"""

from datetime import datetime

from sqlalchemy import DateTime, Index, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class Attachment(Base):
    """附件真源对象。"""

    __tablename__ = "attachments"
    __table_args__ = (
        Index("ix_attachments_attachment_id", "attachment_id", unique=True),
        Index("ix_attachments_user_id", "user_id"),
        Index("ix_attachments_session_id", "session_id"),
        Index("ix_attachments_source_event_id", "source_event_id"),
        Index("ix_attachments_content_hash", "content_hash"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    attachment_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False)
    # source_event_id 指向首次引入该附件的事件，便于回溯“这个文件最早从哪条消息进入系统”。
    source_event_id: Mapped[int | None] = mapped_column(nullable=True)
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_ext: Mapped[str | None] = mapped_column(String(64), nullable=True)
    mime_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    file_size: Mapped[int | None] = mapped_column(nullable=True)
    # storage_path 是文件真身的回源地址；数据库只保留定位信息，不直接存文件本体。
    storage_path: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # parse_status/ocr_status 分开记录，避免把“文档解析失败”和“OCR 未执行”混成一个状态。
    attachment_type: Mapped[str] = mapped_column(String(64), nullable=False, server_default="document")
    parse_status: Mapped[str] = mapped_column(String(32), nullable=False, server_default="not_started")
    ocr_status: Mapped[str] = mapped_column(String(32), nullable=False, server_default="not_started")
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
