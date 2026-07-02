"""数据库初始化辅助函数。"""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.db.base import Base


async def ping_database(engine: AsyncEngine) -> None:
    """执行最轻量的数据库探活查询。"""
    async with engine.connect() as connection:
        await connection.execute(text("SELECT 1"))


async def create_all(engine: AsyncEngine) -> None:
    """按 ORM 元数据一次性创建所有表。"""
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
