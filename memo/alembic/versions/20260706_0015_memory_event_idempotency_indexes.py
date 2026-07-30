"""新增 memory_events 外部请求和 turn 内防重索引。"""

from __future__ import annotations

from alembic import op


revision = "20260706_0015"
down_revision = "20260706_0014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """为外部 Agent 重试提供 request / dedupe 两层唯一兜底。"""
    op.create_index(
        "uq_memory_events_request_scope",
        "memory_events",
        ["user_id", "session_id", "event_type", "request_id"],
        unique=True,
    )
    op.create_index(
        "uq_memory_events_dedupe_scope",
        "memory_events",
        ["user_id", "session_id", "turn_id", "event_type", "dedupe_key"],
        unique=True,
    )


def downgrade() -> None:
    """删除外部请求和 turn 内防重索引。"""
    op.drop_index("uq_memory_events_dedupe_scope", table_name="memory_events")
    op.drop_index("uq_memory_events_request_scope", table_name="memory_events")
