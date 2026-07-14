"""SQLAlchemy ORM 基类定义。"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """项目中所有 ORM 模型共同继承的基类。"""
    # 统一的 Declarative Base 可以把 metadata 聚合到一个地方，
    # 方便 Alembic、create_all 和测试初始化拿到同一套表定义。
    # 这里故意保持空基类，不混入业务字段，避免所有表被迫共享不必要的公共列。
    pass
