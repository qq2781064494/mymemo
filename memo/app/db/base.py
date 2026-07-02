"""SQLAlchemy ORM 基类定义。"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """项目中所有 ORM 模型共同继承的基类。"""
    pass
