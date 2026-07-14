"""新增附件真源表、事件附件关联表和事件派生块表。"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql


revision = "20260702_0010"
down_revision = "20260702_0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """创建附件真源与事件派生块相关表。"""
    # attachments 保存文件真源元信息，后续 OCR、解析、分块都应该围绕这张表展开。
    op.create_table(
        "attachments",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("attachment_id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("session_id", sa.String(length=128), nullable=False),
        sa.Column("source_event_id", sa.Integer(), nullable=True),
        sa.Column("file_name", sa.String(length=255), nullable=False),
        sa.Column("file_ext", sa.String(length=64), nullable=True),
        sa.Column("mime_type", sa.String(length=128), nullable=True),
        sa.Column("file_size", sa.Integer(), nullable=True),
        sa.Column("storage_path", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=128), nullable=True),
        sa.Column("attachment_type", sa.String(length=64), server_default="document", nullable=False),
        sa.Column("parse_status", sa.String(length=32), server_default="not_started", nullable=False),
        sa.Column("ocr_status", sa.String(length=32), server_default="not_started", nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=False), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=False),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_attachments_attachment_id", "attachments", ["attachment_id"], unique=True)
    op.create_index("ix_attachments_user_id", "attachments", ["user_id"], unique=False)
    op.create_index("ix_attachments_session_id", "attachments", ["session_id"], unique=False)
    op.create_index("ix_attachments_source_event_id", "attachments", ["source_event_id"], unique=False)
    op.create_index("ix_attachments_content_hash", "attachments", ["content_hash"], unique=False)

    # event_attachments 单独建关联表，而不是把 attachment ids 塞进 JSON，目的是支持
    # 一条事件挂多个附件，以及后续按附件反查来源事件。
    op.create_table(
        "event_attachments",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("event_id", sa.Integer(), nullable=False),
        sa.Column("attachment_id", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), server_default="0", nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=False), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("event_id", "attachment_id", name="uq_event_attachments_event_attachment"),
    )
    op.create_index("ix_event_attachments_event_id", "event_attachments", ["event_id"], unique=False)
    op.create_index("ix_event_attachments_attachment_id", "event_attachments", ["attachment_id"], unique=False)

    # event_chunks 是事件派生表示，既承载 summary，也承载 raw chunk，chunk_type +
    # chunk_index 联合唯一，确保同一事件的同类分块可重复重建但不会重复写入。
    op.create_table(
        "event_chunks",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("event_id", sa.Integer(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("chunk_type", sa.String(length=64), nullable=False),
        sa.Column("content", mysql.LONGTEXT(), nullable=False),
        sa.Column("content_hash", sa.String(length=128), nullable=False),
        sa.Column("source_span", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=False), server_default=sa.text("CURRENT_TIMESTAMP"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("event_id", "chunk_type", "chunk_index", name="uq_event_chunks_scope"),
    )
    op.create_index("ix_event_chunks_event_id", "event_chunks", ["event_id"], unique=False)
    op.create_index("ix_event_chunks_chunk_type", "event_chunks", ["chunk_type"], unique=False)
    op.create_index("ix_event_chunks_content_hash", "event_chunks", ["content_hash"], unique=False)


def downgrade() -> None:
    """回滚附件真源与事件派生块相关表。"""
    # 按“最下游派生表 -> 关联表 -> 真源表”的顺序回滚，避免残留依赖。
    op.drop_index("ix_event_chunks_content_hash", table_name="event_chunks")
    op.drop_index("ix_event_chunks_chunk_type", table_name="event_chunks")
    op.drop_index("ix_event_chunks_event_id", table_name="event_chunks")
    op.drop_table("event_chunks")

    op.drop_index("ix_event_attachments_attachment_id", table_name="event_attachments")
    op.drop_index("ix_event_attachments_event_id", table_name="event_attachments")
    op.drop_table("event_attachments")

    op.drop_index("ix_attachments_content_hash", table_name="attachments")
    op.drop_index("ix_attachments_source_event_id", table_name="attachments")
    op.drop_index("ix_attachments_session_id", table_name="attachments")
    op.drop_index("ix_attachments_user_id", table_name="attachments")
    op.drop_index("ix_attachments_attachment_id", table_name="attachments")
    op.drop_table("attachments")
