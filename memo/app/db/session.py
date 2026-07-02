"""数据库 engine 与 session 工厂。"""

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import get_settings


settings = get_settings()

# Streamlit Demo 会频繁通过 `asyncio.run()` 创建新事件循环。
# 这里禁用异步连接池复用，避免把旧 loop 里的 MySQL 连接复用到新 loop，
# 从而触发 “Future attached to a different loop”。
engine = create_async_engine(
    settings.database_url_async,
    pool_pre_ping=True,
    poolclass=NullPool,
)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """按请求/调用粒度提供一个异步数据库会话。"""
    async with AsyncSessionLocal() as session:
        yield session
