"""为 memory_events 增加 content_hash 字段。"""

from alembic import op
import sqlalchemy as sa


revision = "20260702_0009"
down_revision = "20260702_0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """给事件真源表补充稳定内容哈希，服务去重和副本一致性。"""
    # content_hash 不设唯一约束，因为不同事件允许正文相同；这里主要用于去重判断
    # 和后续多份投影的一致性比对。
    op.add_column("memory_events", sa.Column("content_hash", sa.String(length=128), nullable=True))
    op.create_index("ix_memory_events_content_hash", "memory_events", ["content_hash"], unique=False)


def downgrade() -> None:
    """回滚 content_hash 字段。"""
    # 先删索引再删字段，避免数据库残留依赖。
    op.drop_index("ix_memory_events_content_hash", table_name="memory_events")
    op.drop_column("memory_events", "content_hash")
