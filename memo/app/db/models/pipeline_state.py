"""记忆流水线调度状态表模型。"""

from datetime import datetime

from sqlalchemy import DateTime, Index, Integer, String, Text, UniqueConstraint, func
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
    # conversation_count/pending_conversation_count 用于判断本轮流水线是否还有未消费输入。
    conversation_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    pending_conversation_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    # 各层时间戳表示最近一次成功推进到哪个阶段，方便恢复任务时快速判断停滞位置。
    last_extract_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)
    last_l2_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)
    last_persona_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)
    # checkpoint 字段用于排查流水线停在哪个产物，而不只看时间戳。
    last_l1_memory_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_l2_scenario_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_persona_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # cursor 字段记录每层“处理到了哪个输入”，比只看输出 id 更接近 Tencent 的 checkpoint。
    last_l1_event_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_l1_turn_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    last_l2_memory_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_l3_scenario_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # 失败信息保留在状态表里，让 worker 恢复和 ops 诊断无需翻查外部日志也能知道最近故障点。
    last_failed_stage: Mapped[str | None] = mapped_column(String(64), nullable=True)
    last_error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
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
