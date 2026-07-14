"""新增流水线输入游标字段。"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20260706_0013"
down_revision = "20260706_0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """让 checkpoint 同时记录 L1/L2/L3 处理到的输入位置。"""
    # L1 既记录 event_id，也记录 turn_id，兼容“按事件顺序推进”和“按轮次恢复”
    # 两种恢复策略。
    op.add_column("memo_pipeline_states", sa.Column("last_l1_event_id", sa.Integer(), nullable=True))
    op.add_column("memo_pipeline_states", sa.Column("last_l1_turn_id", sa.String(length=128), nullable=True))
    # L2/L3 分别记录消费到的 memory / scenario 游标，避免恢复时整层重跑。
    op.add_column("memo_pipeline_states", sa.Column("last_l2_memory_id", sa.Integer(), nullable=True))
    op.add_column("memo_pipeline_states", sa.Column("last_l3_scenario_id", sa.Integer(), nullable=True))


def downgrade() -> None:
    """回滚流水线输入游标字段。"""
    # 按 L3 -> L2 -> L1 的逆序删除，保持字段层级关系清晰。
    op.drop_column("memo_pipeline_states", "last_l3_scenario_id")
    op.drop_column("memo_pipeline_states", "last_l2_memory_id")
    op.drop_column("memo_pipeline_states", "last_l1_turn_id")
    op.drop_column("memo_pipeline_states", "last_l1_event_id")
