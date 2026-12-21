"""Capture 前置清洗模块：负责脱敏、长文本标记与结构化元信息整理。

这里必须保持同步、轻量、可失败面小：
- API key / token / password 先脱敏
- 长文本只打 `summary_status=pending` 所需标记，不在 capture 阶段调用模型
- 附件引用只保留元信息，不把附件正文塞进消息文本
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


# 这里不再直接裁剪正文；这个阈值只用来判断是否需要走异步长文本摘要链。
MAX_CONTENT_TEXT_LENGTH = 4000
SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\b(api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?([A-Za-z0-9._-]{6,})['\"]?", re.IGNORECASE),
)


@dataclass(slots=True)
class SanitizedCapture:
    """清洗后的事件正文结果。"""

    content_text: str | None
    content_json: dict[str, Any] | None
    original_length: int
    was_clipped: bool


def _mask_secrets(text: str) -> str:
    """屏蔽常见密钥样式，避免原始敏感值进库。"""
    masked = text
    for pattern in SECRET_PATTERNS:
        masked = pattern.sub("***MASKED***", masked)
    return masked


def _build_long_text_meta(text: str) -> dict[str, Any] | None:
    """只记录长文本元信息，不再直接裁剪正文。"""
    if len(text) <= MAX_CONTENT_TEXT_LENGTH:
        return None
    return {
        "needs_summary": True,
        "original_length": len(text),
        "summary_trigger_length": MAX_CONTENT_TEXT_LENGTH,
        "preview_head": text[:200],
        "preview_tail": text[-200:],
    }


def sanitize_capture_content(
    *,
    content_text: str | None = None,
    content_json: dict[str, Any] | list[Any] | None = None,
) -> SanitizedCapture:
    """把外部传入正文统一清洗为可安全落库的文本与 JSON。"""
    # 原始长度只统计调用方传入的文本，不包含脱敏结果或结构化数据镜像。
    original_length = len(content_text) if content_text is not None else 0
    next_text = content_text
    next_json: dict[str, Any] | None

    # 统一把结构化内容整理成 dict，方便后面稳定追加元信息字段。
    if content_json is None:
        next_json = None
    elif isinstance(content_json, dict):
        next_json = dict(content_json)
    else:
        # list 之类的结构统一包成 dict，避免后续链路既要判 list 又要判 dict。
        next_json = {"items": content_json}

    if next_text is not None:
        # 优先对原始文本脱敏，避免密钥、token、密码等敏感值直接入库。
        masked = _mask_secrets(next_text)
        next_text = masked

        # 正文过长时不在这里截断，只补一份长文本元信息，交给后续链路处理。
        long_text_meta = _build_long_text_meta(masked)
        if long_text_meta:
            # capture 阶段只标记“需要摘要”，不在同步请求里做任何模型调用。
            next_json = {**(next_json or {}), "long_text_meta": long_text_meta}

    if next_text is None and next_json is not None:
        # 如果调用方只传了 JSON，就序列化出一份文本镜像，保证检索/落库路径一致。
        raw = json.dumps(next_json, ensure_ascii=False)
        masked = _mask_secrets(raw)
        next_text = masked
        long_text_meta = _build_long_text_meta(masked)
        if long_text_meta:
            next_json = {**next_json, "long_text_meta": long_text_meta}

    # was_clipped 在这里不是“正文被截断”，而是“已命中长文本标记，需要后续摘要链”。
    # 这里的 was_clipped 实际表示“已标记为长文本，需要后续摘要处理”，并非真的裁剪过正文。
    needs_summary = bool(next_json and isinstance(next_json, dict) and next_json.get("long_text_meta"))
    return SanitizedCapture(
        content_text=next_text,
        content_json=next_json,
        original_length=original_length,
        was_clipped=needs_summary,
    )
