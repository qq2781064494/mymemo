"""第四个迁移：增加最轻量用户登录表。"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20260630_0004"
down_revision = "20260630_0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """创建 users 表。"""
    # 这里先只建最小登录表，不引入 profile / role / refresh token 等扩展字段，
    # 保持 demo 账号体系足够轻。
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("username", sa.String(length=128), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=False), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("username"),
    )
    # username 既有唯一约束，又单独建索引，方便登录查询直接按用户名命中。
    op.create_index("ix_users_username", "users", ["username"], unique=True)


def downgrade() -> None:
    """删除 users 表。"""
    # 先删索引再删表，保持回滚顺序清晰，也更容易定位 downgrade 失败点。
    op.drop_index("ix_users_username", table_name="users")
    op.drop_table("users")
