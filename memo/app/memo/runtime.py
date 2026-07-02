"""同步包装工具：把异步接口包装成同步可调用形式。"""

import asyncio
from collections.abc import Awaitable
from typing import TypeVar


T = TypeVar("T")


def run_sync(awaitable: Awaitable[T]) -> T:
    """在没有事件循环时同步执行协程；已有事件循环时直接报错。"""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    raise RuntimeError("检测到当前已经存在事件循环，请直接调用异步版 MemoService 方法，不要再使用同步包装。")
