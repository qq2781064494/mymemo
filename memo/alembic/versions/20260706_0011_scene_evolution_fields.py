"""新增 L1 场景提示与 L2 场景演化字段。"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20260706_0011"
down_revision = "20260702_0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """让 L1 能提前携带场景提示，并让 L2 场景块支持持续演化。"""
    # scene_hint / scene_reason 让 L1 atom 在抽取阶段就预埋“可能属于哪个场景”的
    # 线索，供后续 L2 聚合和 recall 桥接使用。
    op.add_column("memories", sa.Column("scene_hint", sa.String(length=255), nullable=True))
    op.add_column("memories", sa.Column("scene_reason", sa.Text(), nullable=True))
    op.create_index("ix_memories_scene_hint", "memories", ["scene_hint"], unique=False)

    # scenarios 补齐类型、热度、证据数和最后触达时间后，L2 才能做持续演化而不只是
    # 一次性摘要块。
    op.add_column("scenarios", sa.Column("scenario_type", sa.String(length=64), server_default="general", nullable=False))
    op.add_column("scenarios", sa.Column("heat", sa.Integer(), server_default="1", nullable=False))
    op.add_column("scenarios", sa.Column("evidence_count", sa.Integer(), server_default="0", nullable=False))
    op.add_column("scenarios", sa.Column("last_touched_at", sa.DateTime(timezone=False), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=True))
    op.create_index("ix_scenarios_scenario_type", "scenarios", ["scenario_type"], unique=False)

    # pipeline state 记录最近处理到的实体和失败点，方便恢复任务时从中间位置继续。
    op.add_column("memo_pipeline_states", sa.Column("last_l1_memory_id", sa.Integer(), nullable=True))
    op.add_column("memo_pipeline_states", sa.Column("last_l2_scenario_id", sa.Integer(), nullable=True))
    op.add_column("memo_pipeline_states", sa.Column("last_persona_id", sa.Integer(), nullable=True))
    op.add_column("memo_pipeline_states", sa.Column("last_failed_stage", sa.String(length=64), nullable=True))
    op.add_column("memo_pipeline_states", sa.Column("last_error_message", sa.Text(), nullable=True))


def downgrade() -> None:
    """回滚 L1/L2 场景演化字段。"""
    # 先移除二级场景索引和 checkpoint 字段，再删 L1 提示字段，顺序对应数据流方向。
    op.drop_index("ix_scenarios_scenario_type", table_name="scenarios")
    op.drop_column("memo_pipeline_states", "last_error_message")
    op.drop_column("memo_pipeline_states", "last_failed_stage")
    op.drop_column("memo_pipeline_states", "last_persona_id")
    op.drop_column("memo_pipeline_states", "last_l2_scenario_id")
    op.drop_column("memo_pipeline_states", "last_l1_memory_id")

    op.drop_column("scenarios", "last_touched_at")
    op.drop_column("scenarios", "evidence_count")
    op.drop_column("scenarios", "heat")
    op.drop_column("scenarios", "scenario_type")

    op.drop_index("ix_memories_scene_hint", table_name="memories")
    op.drop_column("memories", "scene_reason")
    op.drop_column("memories", "scene_hint")
