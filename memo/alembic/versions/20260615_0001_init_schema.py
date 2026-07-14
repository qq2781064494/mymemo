"""首个迁移：初始化 conversations、memories、memo_tasks 三张表。"""

"""init schema

Revision ID: 20260615_0001
Revises:
Create Date: 2026-06-15 00:00:00
"""

from alembic import op
import sqlalchemy as sa


revision = "20260615_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """创建第一版记忆系统所需的基础表和索引。"""
    # conversations 是最早的会话真源表，先只保留 session / role / content 这些
    # 最小字段，为后续 layered memory 演进打底。
    op.create_table(
        "conversations",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.String(length=128), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_conversations_session_id", "conversations", ["session_id"])

    # memories 从一开始就带 source_refs 与 embedding_status，说明系统初版已经把
    # 记忆真源和向量化副本视为两层不同职责。
    op.create_table(
        "memories",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.String(length=128), nullable=True),
        sa.Column("memory_type", sa.String(length=32), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("priority", sa.Integer(), server_default="50", nullable=False),
        sa.Column("source_refs", sa.JSON(), nullable=True),
        sa.Column("embedding_status", sa.String(length=32), server_default="pending", nullable=False),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_memories_session_id", "memories", ["session_id"])
    op.create_index("ix_memories_memory_type", "memories", ["memory_type"])

    # memo_tasks 是最早的异步任务账本，后续 worker / recover / lifecycle 都围绕它扩展。
    op.create_table(
        "memo_tasks",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("task_type", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
    )


def downgrade() -> None:
    """回滚首个迁移，删除初始化阶段创建的表和索引。"""
    # 按“任务表 -> 记忆表 -> 会话表”的逆序回滚，和数据依赖方向保持一致。
    op.drop_table("memo_tasks")
    op.drop_index("ix_memories_memory_type", table_name="memories")
    op.drop_index("ix_memories_session_id", table_name="memories")
    op.drop_table("memories")
    op.drop_index("ix_conversations_session_id", table_name="conversations")
    op.drop_table("conversations")
