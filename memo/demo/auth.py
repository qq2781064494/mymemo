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
    engine = create_engine(get_settings().database_url_sync, future=True)
    return sessionmaker(bind=engine, future=True)


def _hash_password(password: str, salt: bytes | None = None) -> str:
    """用 PBKDF2 生成稳定密码哈希。"""
    real_salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), real_salt, PBKDF2_ITERATIONS)
    return f"{real_salt.hex()}${digest.hex()}"


def _verify_password(password: str, password_hash: str) -> bool:
    """校验用户输入密码是否与数据库哈希匹配。"""
    try:
        salt_hex, expected_hex = password_hash.split("$", maxsplit=1)
    except ValueError:
        return False
    actual_hash = _hash_password(password, salt=bytes.fromhex(salt_hex))
    return hmac.compare_digest(actual_hash, f"{salt_hex}${expected_hex}")


def login_or_register(username: str, password: str) -> AuthResult:
    """登录入口：账号不存在就注册，存在就校验密码。"""
    normalized_username = username.strip()
    if not normalized_username:
        return AuthResult(ok=False, message="账号不能为空。")
    if not password.strip():
        return AuthResult(ok=False, message="密码不能为空。")

    session_factory = _get_session_factory()
    with session_factory() as db:
        user = db.execute(select(User).where(User.username == normalized_username)).scalar_one_or_none()
        if user is None:
            created_user = User(
                username=normalized_username,
                password_hash=_hash_password(password),
            )
            db.add(created_user)
            db.commit()
            return AuthResult(ok=True, message="账号不存在，已自动注册并登录。", username=normalized_username, created=True)

        if not _verify_password(password, user.password_hash):
            return AuthResult(ok=False, message="密码不正确。")
        return AuthResult(ok=True, message="登录成功。", username=normalized_username, created=False)
