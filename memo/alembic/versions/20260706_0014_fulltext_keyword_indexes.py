"""新增 MySQL FULLTEXT 索引，支撑正式关键词召回。"""

from __future__ import annotations

from alembic import op


revision = "20260706_0014"
down_revision = "20260706_0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """给 recall keyword lane 常用文本列增加 FULLTEXT 索引。

    这些索引让 `RECALL_KEYWORD_BACKEND=mysql_fulltext` 可以真正使用
    `MATCH (...) AGAINST (...)`，不再只是 LIKE 候选 + 本地 BM25 兜底。
    """
    # persona / scenario / memory / event_chunk 四层都建 FULLTEXT，保证 keyword lane
    # 不会只在单一层生效。
    op.create_index("ft_personas_content", "personas", ["content"], mysql_prefix="FULLTEXT")
    op.create_index("ft_scenarios_title_summary", "scenarios", ["title", "summary"], mysql_prefix="FULLTEXT")
    op.create_index("ft_memories_content_scene", "memories", ["content", "scene_hint"], mysql_prefix="FULLTEXT")
    op.create_index(
        "ft_memory_events_content_summary",
        "memory_events",
        ["content_text", "summary_text"],
        mysql_prefix="FULLTEXT",
    )
    op.create_index("ft_event_chunks_content", "event_chunks", ["content"], mysql_prefix="FULLTEXT")


def downgrade() -> None:
    """删除关键词召回 FULLTEXT 索引。"""
    # 逆序删除索引，便于和 upgrade 对照，也避免遗漏最下游 event_chunks。
    op.drop_index("ft_event_chunks_content", table_name="event_chunks")
    op.drop_index("ft_memory_events_content_summary", table_name="memory_events")
    op.drop_index("ft_memories_content_scene", table_name="memories")
    op.drop_index("ft_scenarios_title_summary", table_name="scenarios")
    op.drop_index("ft_personas_content", table_name="personas")
