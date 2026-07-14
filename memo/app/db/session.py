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
# `expire_on_commit=False` 让提交后的 ORM 对象还能继续读取字段，
# 这样 service/worker 在一次事务后做日志、trace 和返回值拼装时更稳定。


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """按请求/调用粒度提供一个异步数据库会话。"""
    async with AsyncSessionLocal() as session:
        # 这里按调用粒度新建 session，而不是复用全局 session，
        # 避免不同异步任务之间把事务状态和连接生命周期混在一起。
        # 函数只负责提供 session，不隐式 commit/rollback；提交边界由上层业务显式决定。
        yield session
