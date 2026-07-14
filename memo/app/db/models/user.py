"""用户表模型：保存最轻量的账号与密码哈希。"""

from datetime import datetime

from sqlalchemy import DateTime, Index, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class User(Base):
    """本地 demo 登录用户。账号直接作为后续 user_id 使用。"""

    __tablename__ = "users"
    __table_args__ = (
        Index("ix_users_username", "username", unique=True),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    # demo 阶段直接把 username 当业务 user_id 用，避免额外引入账号映射层。
    username: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    # 这里只保存密码哈希，不保存明文；认证逻辑应始终在业务层完成校验。
    # 即使是 demo 登录，也保持最基本的口令存储边界，避免示例代码误导到生产实现。
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
    )
