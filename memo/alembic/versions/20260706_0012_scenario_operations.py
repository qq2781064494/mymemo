"""新增 L2 场景操作审计表。"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20260706_0012"
down_revision = "20260706_0011"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """创建 scenario_operations，用于追踪 L2 场景演化过程。"""
    # 这张表不是场景本体，而是操作审计日志，所以既记录 model_action，也记录
    # effective_action，方便区分模型建议和系统最终落地动作。
    op.create_table(
        "scenario_operations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("session_id", sa.String(length=128), nullable=True),
        sa.Column("model_action", sa.String(length=32), nullable=False),
        sa.Column("effective_action", sa.String(length=32), nullable=False),
        sa.Column("reason", sa.String(length=128), nullable=False),
        sa.Column("target_scenario_id", sa.Integer(), nullable=True),
        sa.Column("model_scenario_id", sa.Integer(), nullable=True),
        sa.Column("source_memory_ids", sa.JSON(), nullable=True),
        sa.Column("merge_scenario_ids", sa.JSON(), nullable=True),
        sa.Column("absorbed_scenario_ids", sa.JSON(), nullable=True),
        sa.Column("operation_payload", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=False), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    # 审计查询最常见的是按用户、会话、目标场景和时间线回放，所以围绕这些列建索引。
    op.create_index("ix_scenario_operations_user_id", "scenario_operations", ["user_id"], unique=False)
    op.create_index("ix_scenario_operations_session_id", "scenario_operations", ["session_id"], unique=False)
    op.create_index("ix_scenario_operations_target_scenario_id", "scenario_operations", ["target_scenario_id"], unique=False)
    op.create_index("ix_scenario_operations_effective_action", "scenario_operations", ["effective_action"], unique=False)
    op.create_index("ix_scenario_operations_created_at", "scenario_operations", ["created_at"], unique=False)


def downgrade() -> None:
    """删除 L2 场景操作审计表。"""
    # 审计表回滚不需要保留数据迁移，直接删除索引和表即可。
    op.drop_index("ix_scenario_operations_created_at", table_name="scenario_operations")
    op.drop_index("ix_scenario_operations_effective_action", table_name="scenario_operations")
    op.drop_index("ix_scenario_operations_target_scenario_id", table_name="scenario_operations")
    op.drop_index("ix_scenario_operations_session_id", table_name="scenario_operations")
    op.drop_index("ix_scenario_operations_user_id", table_name="scenario_operations")
    op.drop_table("scenario_operations")
