"""连通性测试脚本：检查 MySQL、Redis、Milvus、LLM 接口、Embedding 接口是否可用。"""

from __future__ import annotations

import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx
import redis
from sqlalchemy import create_engine
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    # 允许从仓库根目录直接 `python scripts/check_services.py` 运行，而不要求先安装包。
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings


@dataclass(slots=True)
class CheckResult:
    """单项检查结果。"""

    name: str
    ok: bool
    detail: str


def check_mysql() -> CheckResult:
    """用同步数据库连接执行 SELECT 1，验证 MySQL 是否可用。"""
    settings = get_settings()
    try:
        # pool_pre_ping 能让这类一次性脚本更早暴露“连接池里拿到坏连接”的问题。
        engine = create_engine(settings.database_url_sync, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        return CheckResult("mysql", True, "SELECT 1 成功")
    except Exception as exc:
        return CheckResult("mysql", False, f"{type(exc).__name__}: {exc}")


def check_redis() -> CheckResult:
    """执行 Redis PING，验证队列基础设施是否可用。"""
    settings = get_settings()
    try:
        client = redis.Redis.from_url(settings.REDIS_URL)
        client.ping()
        return CheckResult("redis", True, "PING 成功")
    except Exception as exc:
        return CheckResult("redis", False, f"{type(exc).__name__}: {exc}")


def check_milvus() -> CheckResult:
    """通过 TCP 连接测试 Milvus 端口是否可达。"""
    settings = get_settings()
    try:
        with socket.create_connection((settings.MILVUS_HOST, settings.MILVUS_PORT), timeout=3):
            pass
        return CheckResult("milvus", True, f"TCP 可达 {settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
    except Exception as exc:
        return CheckResult("milvus", False, f"{type(exc).__name__}: {exc}")


def _check_openai_compatible_api(name: str, base_url: str, api_key: str) -> CheckResult:
    """访问兼容 OpenAI 协议的 `/models` 接口，测试服务是否存活。"""
    try:
        url = base_url.rstrip("/") + "/models"
        headers = {"Authorization": f"Bearer {api_key}"}
        # 这里只探活，不发真实推理请求；/models 足够验证网关、鉴权和基础路由是否可用。
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url, headers=headers)
        if response.status_code == 200:
            return CheckResult(name, True, "访问 /models 成功")
        return CheckResult(name, False, f"HTTP {response.status_code}: {response.text[:200]}")
    except Exception as exc:
        return CheckResult(name, False, f"{type(exc).__name__}: {exc}")


def check_llm_api() -> CheckResult:
    """测试 DeepSeek / 兼容 OpenAI 协议的 LLM 接口。"""
    settings = get_settings()
    return _check_openai_compatible_api(
        "llm_api",
        settings.llm_base_url,
        settings.llm_api_key,
    )


def check_embedding_api() -> CheckResult:
    """测试本地 embedding 接口。"""
    settings = get_settings()
    return _check_openai_compatible_api(
        "embedding_api",
        settings.EMBEDDING_BASE_URL,
        settings.EMBEDDING_API_KEY,
    )


def print_settings_summary() -> None:
    """打印当前测试目标，方便确认脚本读到的是哪套配置。"""
    settings = get_settings()
    redis_host = urlparse(settings.REDIS_URL).hostname or "未知"
    redis_port = urlparse(settings.REDIS_URL).port or "未知"
    # 先打印目标摘要，再跑检查，排障时能立刻发现是不是读错了 .env / 容器配置。
    print("当前检查目标：")
    print(f"  MySQL: {settings.database_url_sync}")
    print(f"  Redis: {redis_host}:{redis_port}")
    print(f"  Milvus: {settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
    print(f"  LLM 接口: {settings.llm_base_url}")
    print(f"  Embedding 接口: {settings.EMBEDDING_BASE_URL}")
    print()


def main() -> int:
    """按顺序执行所有连通性检查，并输出汇总结果。"""
    print_settings_summary()
    # 顺序基本按依赖从底到上：数据库/缓存/向量库先过，再测模型接口。
    checks = [
        check_mysql(),
        check_redis(),
        check_milvus(),
        check_llm_api(),
        check_embedding_api(),
    ]

    has_failure = False
    for result in checks:
        status = "成功" if result.ok else "失败"
        print(f"[{status}] {result.name}: {result.detail}")
        # 最终只要有一项失败就返回非 0，方便 CI 或运维脚本把它当健康检查命令。
        if not result.ok:
            has_failure = True

    return 1 if has_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
