"""第七个迁移：把长文本真源相关字段升级到更大的文本类型。"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql


revision = "20260701_0007"
down_revision = "20260701_0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """把 event/conversation 的正文列升级为 MySQL LONGTEXT。"""
    # capture 后的原始消息、摘要都可能非常长，普通 Text 容量在真实对话/附件转写
    # 场景下不够稳妥，所以统一升级到 LONGTEXT。
    op.alter_column(
        "memory_events",
        "content_text",
        existing_type=sa.Text(),
        type_=mysql.LONGTEXT(),
        existing_nullable=True,
    )
    op.alter_column(
        "memory_events",
        "summary_text",
        existing_type=sa.Text(),
        type_=mysql.LONGTEXT(),
        existing_nullable=True,
    )
    # conversations 仍是兼容视图层，也要同步扩容，否则旧链路保存长回复时会截断。
    op.alter_column(
        "conversations",
        "content",
        existing_type=sa.Text(),
        type_=mysql.LONGTEXT(),
        existing_nullable=False,
    )


def downgrade() -> None:
    """回滚到普通 Text。"""
    # 回滚时按 conversations -> memory_events 的逆序收缩，和 upgrade 顺序对应。
    op.alter_column(
        "conversations",
        "content",
        existing_type=mysql.LONGTEXT(),
        type_=sa.Text(),
        existing_nullable=False,
    )
    op.alter_column(
        "memory_events",
        "summary_text",
        existing_type=mysql.LONGTEXT(),
        type_=sa.Text(),
        existing_nullable=True,
    )
    op.alter_column(
        "memory_events",
        "content_text",
        existing_type=mysql.LONGTEXT(),
        type_=sa.Text(),
        existing_nullable=True,
    )
