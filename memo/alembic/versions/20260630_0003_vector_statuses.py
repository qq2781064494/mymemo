"""第三个迁移：为可向量化实体增加 embedding_status。"""

"""vector statuses

Revision ID: 20260630_0003
Revises: 20260630_0002
Create Date: 2026-06-30 12:00:00
"""

from alembic import op
import sqlalchemy as sa


revision = "20260630_0003"
down_revision = "20260630_0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 先允许 nullable，再批量回填默认状态，最后收紧为非空，避免老数据直接因
    # 新列约束失败。
    op.add_column("conversations", sa.Column("embedding_status", sa.String(length=32), nullable=True))
    op.execute("UPDATE conversations SET embedding_status = 'pending' WHERE embedding_status IS NULL")
    op.alter_column("conversations", "embedding_status", existing_type=sa.String(length=32), nullable=False)

    # scenarios/personas 采用同样三步法，保证三类向量化实体的状态字段语义一致。
    op.add_column("scenarios", sa.Column("embedding_status", sa.String(length=32), nullable=True))
    op.execute("UPDATE scenarios SET embedding_status = 'pending' WHERE embedding_status IS NULL")
    op.alter_column("scenarios", "embedding_status", existing_type=sa.String(length=32), nullable=False)

    op.add_column("personas", sa.Column("embedding_status", sa.String(length=32), nullable=True))
    op.execute("UPDATE personas SET embedding_status = 'pending' WHERE embedding_status IS NULL")
    op.alter_column("personas", "embedding_status", existing_type=sa.String(length=32), nullable=False)


def downgrade() -> None:
    # 回滚顺序与 upgrade 相反，先删最上层 persona，再删 scenario / conversation，
    # 方便和业务分层的心智保持一致。
    op.drop_column("personas", "embedding_status")
    op.drop_column("scenarios", "embedding_status")
    op.drop_column("conversations", "embedding_status")
