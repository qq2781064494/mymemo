"""Alembic 运行入口：负责把项目模型元数据接到迁移系统。"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.core.config import get_settings
from app.db.base import Base
from app.db.models import Conversation, Memory, MemoryEvent, MemoTask, MemoPipelineState, Persona, Scenario, User  # noqa: F401

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

settings = get_settings()
config.set_main_option("sqlalchemy.url", settings.database_url_sync)

# 迁移系统必须拿到完整模型元数据，Alembic autogenerate 才能感知新增/删除的表结构。
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """离线模式：只基于 URL 生成迁移 SQL。"""
    url = config.get_main_option("sqlalchemy.url")
    # offline 模式不会真的连数据库，所以需要 literal_binds 把参数直接展开进 SQL。
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True)

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """在线模式：连接真实数据库执行迁移。"""
    # online 模式复用 alembic.ini 里的 sqlalchemy.* 配置，再由上面的 set_main_option
    # 注入当前环境解析出的数据库 URL。
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        # 把真实连接和 metadata 一起交给 Alembic，后续 upgrade/downgrade 都在同一
        # 事务上下文里执行。
        context.configure(connection=connection, target_metadata=target_metadata)

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
