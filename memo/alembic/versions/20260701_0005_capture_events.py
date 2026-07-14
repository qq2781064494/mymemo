"""第五个迁移：增加事件真源表，并给 conversations 补投影关联列。"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20260701_0005"
down_revision = "20260630_0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """创建 memory_events 表，并增强 conversations 兼容视图字段。"""
    # memory_events 是新的 L0 真源表，后续 memory/scenario/persona 都应该能追溯回
    # 这里，因此索引和去重键会比旧 conversations 更完整。
    op.create_table(
        "memory_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("event_id", sa.String(length=128), nullable=False),
        sa.Column("request_id", sa.String(length=128), nullable=True),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("session_id", sa.String(length=128), nullable=False),
        sa.Column("turn_id", sa.String(length=128), nullable=True),
        sa.Column("run_id", sa.String(length=128), nullable=True),
        sa.Column("parent_event_id", sa.String(length=128), nullable=True),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("actor", sa.String(length=128), server_default="main_agent", nullable=False),
        sa.Column("status", sa.String(length=32), server_default="done", nullable=False),
        sa.Column("content_text", sa.Text(), nullable=True),
        sa.Column("content_json", sa.JSON(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("dedupe_key", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=False), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=False), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("event_id", name="uq_memory_events_event_id"),
    )
    op.create_index("ix_memory_events_user_id", "memory_events", ["user_id"], unique=False)
    op.create_index("ix_memory_events_session_id", "memory_events", ["session_id"], unique=False)
    op.create_index("ix_memory_events_turn_id", "memory_events", ["turn_id"], unique=False)
    op.create_index("ix_memory_events_event_type", "memory_events", ["event_type"], unique=False)
    op.create_index("ix_memory_events_source", "memory_events", ["source"], unique=False)
    op.create_index("ix_memory_events_created_at", "memory_events", ["created_at"], unique=False)
    op.create_index("ix_memory_events_request_id", "memory_events", ["request_id"], unique=False)
    op.create_index(
        "ix_memory_events_dedupe_scope",
        "memory_events",
        ["session_id", "turn_id", "event_type", "dedupe_key"],
        unique=False,
    )

    # conversations 暂时保留为兼容投影视图，所以补 event_id / turn_id，让旧查询
    # 也能映射回新的事件真源。
    op.add_column("conversations", sa.Column("event_id", sa.String(length=128), nullable=True))
    op.add_column("conversations", sa.Column("turn_id", sa.String(length=128), nullable=True))
    op.create_index("ix_conversations_turn_id", "conversations", ["turn_id"], unique=False)
    op.create_index("ix_conversations_event_id", "conversations", ["event_id"], unique=True)


def downgrade() -> None:
    """回滚事件真源迁移。"""
    # 先移除 conversations 上的兼容索引/列，再删 memory_events 主表，避免残留引用路径。
    op.drop_index("ix_conversations_event_id", table_name="conversations")
    op.drop_index("ix_conversations_turn_id", table_name="conversations")
    op.drop_column("conversations", "turn_id")
    op.drop_column("conversations", "event_id")

    # 复合去重索引依赖多个业务列，先删索引再删表更容易定位回滚失败点。
    op.drop_index("ix_memory_events_dedupe_scope", table_name="memory_events")
    op.drop_index("ix_memory_events_request_id", table_name="memory_events")
    op.drop_index("ix_memory_events_created_at", table_name="memory_events")
    op.drop_index("ix_memory_events_source", table_name="memory_events")
    op.drop_index("ix_memory_events_event_type", table_name="memory_events")
    op.drop_index("ix_memory_events_turn_id", table_name="memory_events")
    op.drop_index("ix_memory_events_session_id", table_name="memory_events")
    op.drop_index("ix_memory_events_user_id", table_name="memory_events")
    op.drop_table("memory_events")
