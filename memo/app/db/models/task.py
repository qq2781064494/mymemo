"""后台任务状态表模型。"""

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class MemoTask(Base):
    """记录 extract 等后台任务的排队、执行和失败状态。"""
    __tablename__ = "memo_tasks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    # task_type 决定这条记录要映射到哪类 worker job；业务参数则放进 payload。
    task_type: Mapped[str] = mapped_column(String(32), nullable=False)
    # status 反映任务生命周期，通常会经历 queued/running/done/failed 等阶段。
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    payload: Mapped[dict[str, Any] | list[Any] | None] = mapped_column(JSON, nullable=True)
    # error_message 只存最近一次失败摘要，详细堆栈仍以 worker 日志为准。
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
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
