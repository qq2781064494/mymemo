"""demo 登录逻辑测试。"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.base import Base
from demo import auth as auth_module


def _build_test_session_factory():
    """为登录测试创建独立的内存数据库。"""
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, future=True)


def test_login_or_register_creates_missing_user(monkeypatch):
    """不存在的账号应自动注册并直接登录。"""
    session_factory = _build_test_session_factory()
    monkeypatch.setattr(auth_module, "_get_session_factory", lambda: session_factory)
    result = auth_module.login_or_register("alice", "secret123")
    assert result.ok is True
    assert result.created is True
    assert result.username == "alice"


def test_login_or_register_validates_existing_password(monkeypatch):
    """已存在账号再次登录时，应校验密码是否正确。"""
    session_factory = _build_test_session_factory()
    monkeypatch.setattr(auth_module, "_get_session_factory", lambda: session_factory)
    first = auth_module.login_or_register("bob", "secret123")
    assert first.ok is True

    wrong = auth_module.login_or_register("bob", "badpass")
    assert wrong.ok is False

    correct = auth_module.login_or_register("bob", "secret123")
    assert correct.ok is True
    assert correct.created is False
