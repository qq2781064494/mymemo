"""Demo 登录模块：不存在账号就注册，存在账号就校验密码。"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.db.models.user import User


PBKDF2_ITERATIONS = 120_000


@dataclass(slots=True)
class AuthResult:
    """登录或自动注册后的结果。"""

    ok: bool
    message: str
    username: str | None = None
    created: bool = False


@lru_cache(maxsize=1)
def _get_session_factory() -> sessionmaker[Session]:
    """创建 demo 登录使用的同步数据库会话。"""
    # demo 登录链路是同步执行的，这里显式使用 sync engine，避免把 Streamlit
    # 或命令行入口额外拉进 asyncio 会话管理。
    engine = create_engine(get_settings().database_url_sync, future=True)
    return sessionmaker(bind=engine, future=True)


def _hash_password(password: str, salt: bytes | None = None) -> str:
    """用 PBKDF2 生成稳定密码哈希。"""
    # 新建账号时随机生成 salt；校验密码时复用数据库里已有 salt，保证同一明文能
    # 还原出同格式哈希再做常量时间比较。
    real_salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), real_salt, PBKDF2_ITERATIONS)
    return f"{real_salt.hex()}${digest.hex()}"


def _verify_password(password: str, password_hash: str) -> bool:
    """校验用户输入密码是否与数据库哈希匹配。"""
    try:
        salt_hex, expected_hex = password_hash.split("$", maxsplit=1)
    except ValueError:
        # 历史脏数据或手工改库导致格式异常时，不抛出登录页 500，而是按认证失败处理。
        return False
    actual_hash = _hash_password(password, salt=bytes.fromhex(salt_hex))
    return hmac.compare_digest(actual_hash, f"{salt_hex}${expected_hex}")


def login_or_register(username: str, password: str) -> AuthResult:
    """登录入口：账号不存在就注册，存在就校验密码。"""
    normalized_username = username.strip()
    # 先做最轻量输入清洗，避免把纯空白账号写进 users 表。
    if not normalized_username:
        return AuthResult(ok=False, message="账号不能为空。")
    if not password.strip():
        return AuthResult(ok=False, message="密码不能为空。")

    session_factory = _get_session_factory()
    with session_factory() as db:
        user = db.execute(select(User).where(User.username == normalized_username)).scalar_one_or_none()
        if user is None:
            # demo 采用“首次输入即注册”的简化流程，目的是降低试用门槛，而不是提供
            # 完整账号体系。
            created_user = User(
                username=normalized_username,
                password_hash=_hash_password(password),
            )
            db.add(created_user)
            db.commit()
            return AuthResult(ok=True, message="账号不存在，已自动注册并登录。", username=normalized_username, created=True)

        # 已存在账号时只做密码校验，不修改任何用户资料，避免 demo 登录隐式覆盖数据。
        if not _verify_password(password, user.password_hash):
            return AuthResult(ok=False, message="密码不正确。")
        return AuthResult(ok=True, message="登录成功。", username=normalized_username, created=False)
