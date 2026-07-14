"""彻底重置本地 memo 环境。

这个脚本用于“删库重来”的开发场景，会按当前 `.env` 读取目标资源：
- MySQL：删除并重建 `DATABASE_URL` 指向的数据库
- Redis：清空 `REDIS_URL` 指向的当前 DB
- Milvus：删除 `MILVUS_COLLECTION_NAME` 指向的 collection
- Sandbox：删除并重建 `TARGET_FILE_SANDBOX`

默认只做 dry-run；必须显式传 `--yes` 才会真正删除。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import redis
from sqlalchemy import create_engine
from sqlalchemy import text
from sqlalchemy.engine import make_url

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    # 允许直接 `python scripts/reset_all.py` 运行，而不要求先安装当前包。
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings


def _quote_mysql_identifier(name: str) -> str:
    """安全拼接 MySQL database 名称，避免把任意字符串塞进 DDL。"""

    if not name or not all(char.isalnum() or char in {"_", "-"} for char in name):
        raise ValueError(f"不安全的 MySQL database 名称: {name!r}")
    return "`" + name.replace("`", "``") + "`"


def _reset_mysql(*, dry_run: bool) -> str:
    """删除并重建当前配置指向的 MySQL database。"""

    settings = get_settings()
    url = make_url(settings.database_url_sync)
    database_name = url.database
    if not database_name:
        raise ValueError("DATABASE_URL / ALEMBIC_DATABASE_URL 没有 database 名称，拒绝执行。")

    server_url = url.set(database=None)
    quoted_database = _quote_mysql_identifier(database_name)
    if dry_run:
        return f"[dry-run] MySQL 将执行: DROP DATABASE IF EXISTS {quoted_database}; CREATE DATABASE {quoted_database};"

    engine = create_engine(server_url, pool_pre_ping=True)
    with engine.begin() as conn:
        # 开发环境重置：先 drop 再 create，后续再手动跑 `alembic upgrade head` 建表。
        conn.execute(text(f"DROP DATABASE IF EXISTS {quoted_database}"))
        conn.execute(text(f"CREATE DATABASE {quoted_database} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"))
    engine.dispose()
    return f"MySQL 已删除并重建 database: {database_name}"


def _reset_redis(*, dry_run: bool) -> str:
    """清空当前 REDIS_URL 指向的 Redis DB，包括 RQ 队列和历史 job。"""

    settings = get_settings()
    client = redis.Redis.from_url(settings.REDIS_URL)
    if dry_run:
        return f"[dry-run] Redis 将执行 FLUSHDB，当前 DB key 数: {client.dbsize()}"

    key_count = client.dbsize()
    client.flushdb()
    return f"Redis 已 FLUSHDB，删除 key 数: {key_count}"


def _reset_milvus(*, dry_run: bool) -> str:
    """删除当前配置的 Milvus collection。"""

    settings = get_settings()
    collection_name = settings.MILVUS_COLLECTION_NAME
    try:
        from pymilvus import connections
        from pymilvus import utility
    except Exception as exc:
        raise RuntimeError(
            "无法删除 Milvus：当前环境缺少 pymilvus。请先安装 `pip install pymilvus`，"
            "或执行脚本时加 `--keep-milvus` 明确跳过。"
        ) from exc

    if dry_run:
        return f"[dry-run] Milvus 将删除 collection: {collection_name}"

    connections.connect(alias="default", host=settings.MILVUS_HOST, port=str(settings.MILVUS_PORT))
    if utility.has_collection(collection_name):
        utility.drop_collection(collection_name)
        return f"Milvus 已删除 collection: {collection_name}"
    return f"Milvus collection 不存在，跳过: {collection_name}"


def _reset_sandbox(*, dry_run: bool) -> str:
    """删除并重建 TARGET_FILE_SANDBOX。

    这里删的是 memo 的运行时文件区，包括附件、trace、projection、导出包等。
    """

    settings = get_settings()
    sandbox = Path(settings.TARGET_FILE_SANDBOX).expanduser().resolve()
    if sandbox in {Path("/"), Path.home()}:
        raise ValueError(f"TARGET_FILE_SANDBOX 太危险，拒绝删除: {sandbox}")

    if dry_run:
        exists = sandbox.exists()
        return f"[dry-run] Sandbox 将删除并重建: {sandbox}，当前存在: {exists}"

    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True, exist_ok=True)
    return f"Sandbox 已删除并重建: {sandbox}"


def _build_parser() -> argparse.ArgumentParser:
    """构造命令行参数。"""

    parser = argparse.ArgumentParser(description="彻底重置本地 memo：MySQL + Redis + Milvus + Sandbox。")
    parser.add_argument("--yes", action="store_true", help="真正执行删除；不加时只 dry-run。")
    parser.add_argument("--keep-mysql", action="store_true", help="不删除 MySQL database。")
    parser.add_argument("--keep-redis", action="store_true", help="不清空 Redis DB。")
    parser.add_argument("--keep-milvus", action="store_true", help="不删除 Milvus collection。")
    parser.add_argument("--keep-sandbox", action="store_true", help="不删除 TARGET_FILE_SANDBOX。")
    return parser


def main() -> int:
    """执行重置流程。"""

    args = _build_parser().parse_args()
    dry_run = not args.yes
    settings = get_settings()

    print("memo reset_all 目标：")
    print(f"  MySQL: {settings.database_url_sync}")
    print(f"  Redis: {settings.REDIS_URL}")
    print(f"  Milvus: {settings.MILVUS_HOST}:{settings.MILVUS_PORT}/{settings.MILVUS_COLLECTION_NAME}")
    print(f"  Sandbox: {settings.TARGET_FILE_SANDBOX}")
    print()

    if dry_run:
        print("当前是 dry-run，只展示将要删除的内容。真正执行请加 --yes。")
        print()
    else:
        print("开始真正删除。请确认 worker / streamlit 已停止，避免边删边写。")
        print()

    actions: list[tuple[bool, str, callable]] = [
        (not args.keep_mysql, "MySQL", _reset_mysql),
        (not args.keep_redis, "Redis", _reset_redis),
        (not args.keep_milvus, "Milvus", _reset_milvus),
        (not args.keep_sandbox, "Sandbox", _reset_sandbox),
    ]

    for enabled, name, func in actions:
        if not enabled:
            print(f"{name}: 已按参数跳过")
            continue
        print(func(dry_run=dry_run))

    if dry_run:
        print("\n确认无误后执行：")
        print("  python scripts/reset_all.py --yes")
    else:
        print("\n重置完成。下一步通常执行：")
        print("  alembic upgrade head")
        print("  python -m app.workers.worker")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
