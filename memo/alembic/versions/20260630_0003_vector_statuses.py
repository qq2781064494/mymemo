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
    op.add_column("conversations", sa.Column("embedding_status", sa.String(length=32), nullable=True))
    op.execute("UPDATE conversations SET embedding_status = 'pending' WHERE embedding_status IS NULL")
    op.alter_column("conversations", "embedding_status", existing_type=sa.String(length=32), nullable=False)

    op.add_column("scenarios", sa.Column("embedding_status", sa.String(length=32), nullable=True))
    op.execute("UPDATE scenarios SET embedding_status = 'pending' WHERE embedding_status IS NULL")
    op.alter_column("scenarios", "embedding_status", existing_type=sa.String(length=32), nullable=False)

    op.add_column("personas", sa.Column("embedding_status", sa.String(length=32), nullable=True))
    op.execute("UPDATE personas SET embedding_status = 'pending' WHERE embedding_status IS NULL")
    op.alter_column("personas", "embedding_status", existing_type=sa.String(length=32), nullable=False)


def downgrade() -> None:
    op.drop_column("personas", "embedding_status")
    op.drop_column("scenarios", "embedding_status")
    op.drop_column("conversations", "embedding_status")
