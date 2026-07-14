"""第八个迁移：给 conversations 增加 content_json，保存消息关联的附件真源引用。"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20260702_0008"
down_revision = "20260701_0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """为聊天视图补一个结构化元信息字段。"""
    # content 继续保留纯文本主视图，content_json 只存附件引用、结构化元信息，
    # 避免把 JSON 强塞进原有文本列。
    op.add_column("conversations", sa.Column("content_json", sa.JSON(), nullable=True))


def downgrade() -> None:
    """回滚 conversations 的 content_json 字段。"""
    # 这是兼容层字段，回滚时直接删除，不影响 L0 真源表结构。
    op.drop_column("conversations", "content_json")
