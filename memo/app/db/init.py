"""数据库初始化辅助函数。"""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.db.base import Base


async def ping_database(engine: AsyncEngine) -> None:
    """执行最轻量的数据库探活查询。"""
    # 这里只做 SELECT 1，不依赖业务表，适合作为启动期和健康检查的最小探活动作。
    async with engine.connect() as connection:
        await connection.execute(text("SELECT 1"))


async def create_all(engine: AsyncEngine) -> None:
    """按 ORM 元数据一次性创建所有表。"""
    # 使用事务上下文统一执行 create_all，确保初始化阶段的连接生命周期可控。
    async with engine.begin() as connection:
        # 真正的表结构来源于 Base.metadata；这里不手写表名，避免初始化逻辑和 ORM 定义漂移。
        await connection.run_sync(Base.metadata.create_all)
