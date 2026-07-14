"""L2 场景操作审计表模型。"""

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Index, Integer, JSON, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class ScenarioOperation(Base):
    """记录一次 L2 场景 create/update/merge/reject/skipped 操作。

    `scenarios` 保存的是当前状态；这张表保存“状态为什么变成这样”。
    它对齐 TencentDB-Agent-Memory 的 scene block 演化思路：场景不是黑盒摘要，
    而是有可审计的操作时间线，后续可以支撑 diff、rollback 和诊断导出。
    """

    __tablename__ = "scenario_operations"
    __table_args__ = (
        Index("ix_scenario_operations_user_id", "user_id"),
        Index("ix_scenario_operations_session_id", "session_id"),
        Index("ix_scenario_operations_target_scenario_id", "target_scenario_id"),
        Index("ix_scenario_operations_effective_action", "effective_action"),
        Index("ix_scenario_operations_created_at", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    session_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # model_action 表示模型原始建议，effective_action 表示系统经过规则裁决后的最终动作。
    model_action: Mapped[str] = mapped_column(String(32), nullable=False)
    effective_action: Mapped[str] = mapped_column(String(32), nullable=False)
    reason: Mapped[str] = mapped_column(String(128), nullable=False)
    # target/model/merge/absorbed 这些 id 共同描述了一次场景演化到底影响了哪些对象。
    target_scenario_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model_scenario_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_memory_ids: Mapped[list[int] | dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    merge_scenario_ids: Mapped[list[int] | dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    absorbed_scenario_ids: Mapped[list[int] | dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # operation_payload 留更细的上下文快照，供 diff、rollback、诊断导出进一步展开。
    operation_payload: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
    )
