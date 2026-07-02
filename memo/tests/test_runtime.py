"""同步包装运行时测试。"""

import pytest

from app.memo.runtime import run_sync


def test_run_sync_executes_coroutine():
    """没有事件循环时应能正常同步执行协程。"""
    async def sample() -> int:
        return 7

    assert run_sync(sample()) == 7


@pytest.mark.asyncio
async def test_run_sync_rejects_running_loop():
    """已有事件循环时应提醒调用方使用 async 接口。"""
    async def sample() -> int:
        return 1

    coroutine = sample()
    try:
        with pytest.raises(RuntimeError):
            run_sync(coroutine)
    finally:
        coroutine.close()
