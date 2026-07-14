"""`ormsgpack` 兼容层：在本地缺少二进制 wheel 时提供最小可运行回退。"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import Any


# 这些常量主要用于兼容 `langgraph` 的导入和位运算，回退实现里不区分具体含义。
OPT_NON_STR_KEYS = 1 << 0
OPT_PASSTHROUGH_DATACLASS = 1 << 1
OPT_PASSTHROUGH_DATETIME = 1 << 2
OPT_PASSTHROUGH_ENUM = 1 << 3
OPT_PASSTHROUGH_UUID = 1 << 4
OPT_REPLACE_SURROGATES = 1 << 5


class MsgpackEncodeError(TypeError):
    """回退层编码失败时抛出的异常类型。"""


class MsgpackDecodeError(ValueError):
    """回退层解码失败时抛出的异常类型。"""


@dataclass(slots=True)
class Ext:
    """兼容 `ormsgpack.Ext` 的最小数据结构。"""

    code: int
    data: bytes


def packb(obj: Any, *, default: Any | None = None, option: int | None = None) -> bytes:
    """使用 `pickle` 提供最小序列化能力，优先保证本地 Demo 可启动。"""
    try:
        # 回退实现追求“先能跑起来”，不尝试模拟 ormsgpack 的全部高性能/严格语义。
        return pickle.dumps(obj)
    except Exception as exc:
        if default is not None:
            try:
                # 保留 `default=` 钩子，兼容调用方把 dataclass / datetime 转成可序列化对象。
                return pickle.dumps(default(obj))
            except Exception as inner_exc:
                raise MsgpackEncodeError(str(inner_exc)) from inner_exc
        raise MsgpackEncodeError(str(exc)) from exc


def unpackb(
    data: bytes,
    *,
    ext_hook: Any | None = None,
    option: int | None = None,
) -> Any:
    """使用 `pickle` 回退解码；当前 Demo 不依赖 msgpack 扩展钩子的真实语义。"""
    try:
        # ext_hook / option 在回退层里只是占位兼容，避免依赖方 import 或调用时崩溃。
        return pickle.loads(data)
    except Exception as exc:
        raise MsgpackDecodeError(str(exc)) from exc
