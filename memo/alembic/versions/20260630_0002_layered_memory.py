"""第二个迁移：新增 user_id、scenarios、personas、memo_pipeline_states。"""

"""layered memory

Revision ID: 20260630_0002
Revises: 20260615_0001
Create Date: 2026-06-30 00:00:00
"""

from alembic import op
import sqlalchemy as sa


revision = "20260630_0002"
down_revision = "20260615_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """把基础记忆表升级为分层长期记忆结构。"""
    op.add_column("conversations", sa.Column("user_id", sa.String(length=128), nullable=True))
    op.execute("UPDATE conversations SET user_id = session_id WHERE user_id IS NULL")
    op.alter_column("conversations", "user_id", existing_type=sa.String(length=128), nullable=False)
    op.create_index("ix_conversations_user_id", "conversations", ["user_id"])

    op.add_column("memories", sa.Column("user_id", sa.String(length=128), nullable=True))
    op.execute("UPDATE memories SET user_id = COALESCE(session_id, 'legacy-user') WHERE user_id IS NULL")
    op.alter_column("memories", "user_id", existing_type=sa.String(length=128), nullable=False)
    op.create_index("ix_memories_user_id", "memories", ["user_id"])

    op.create_table(
        "scenarios",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("session_id", sa.String(length=128), nullable=True),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("source_memory_ids", sa.JSON(), nullable=True),
        sa.Column("status", sa.String(length=32), server_default="active", nullable=False),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_scenarios_user_id", "scenarios", ["user_id"])
    op.create_index("ix_scenarios_session_id", "scenarios", ["session_id"])
    op.create_index("ix_scenarios_status", "scenarios", ["status"])

    op.create_table(
        "personas",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("version", sa.Integer(), server_default="1", nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("source_scenario_ids", sa.JSON(), nullable=True),
        sa.Column("status", sa.String(length=32), server_default="active", nullable=False),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_personas_user_id", "personas", ["user_id"])
    op.create_index("ix_personas_status", "personas", ["status"])

    op.create_table(
        "memo_pipeline_states",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("session_id", sa.String(length=128), nullable=False),
        sa.Column("conversation_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("pending_conversation_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("last_extract_at", sa.DateTime(), nullable=True),
        sa.Column("last_l2_at", sa.DateTime(), nullable=True),
        sa.Column("last_persona_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("user_id", "session_id", name="uq_memo_pipeline_user_session"),
    )
    op.create_index("ix_memo_pipeline_states_user_id", "memo_pipeline_states", ["user_id"])
    op.create_index("ix_memo_pipeline_states_session_id", "memo_pipeline_states", ["session_id"])


def downgrade() -> None:
    """回滚分层长期记忆迁移。"""
    op.drop_index("ix_memo_pipeline_states_session_id", table_name="memo_pipeline_states")
    op.drop_index("ix_memo_pipeline_states_user_id", table_name="memo_pipeline_states")
    op.drop_table("memo_pipeline_states")

    op.drop_index("ix_personas_status", table_name="personas")
    op.drop_index("ix_personas_user_id", table_name="personas")
    op.drop_table("personas")

    op.drop_index("ix_scenarios_status", table_name="scenarios")
    op.drop_index("ix_scenarios_session_id", table_name="scenarios")
    op.drop_index("ix_scenarios_user_id", table_name="scenarios")
    op.drop_table("scenarios")

    op.drop_index("ix_memories_user_id", table_name="memories")
    op.drop_column("memories", "user_id")

    op.drop_index("ix_conversations_user_id", table_name="conversations")
    op.drop_column("conversations", "user_id")
