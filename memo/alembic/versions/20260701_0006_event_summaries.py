"""第六个迁移：给事件真源补长文本摘要字段。"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20260701_0006"
down_revision = "20260701_0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """增加事件摘要正文、状态和模型名。"""
    # 长文本摘要允许为空，因为不是每条事件都必须走总结流水线。
    op.add_column("memory_events", sa.Column("summary_text", sa.Text(), nullable=True))
    # status 单独落库，方便区分“没必要摘要”和“摘要失败/待处理”。
    op.add_column("memory_events", sa.Column("summary_status", sa.String(length=32), server_default="not_needed", nullable=False))
    op.add_column("memory_events", sa.Column("summary_model", sa.String(length=128), nullable=True))


def downgrade() -> None:
    """回滚事件摘要字段。"""
    # 先删模型名和状态，再删正文，保持和 upgrade 添加顺序相反。
    op.drop_column("memory_events", "summary_model")
    op.drop_column("memory_events", "summary_status")
    op.drop_column("memory_events", "summary_text")
