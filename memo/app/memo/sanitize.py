"""Capture 前置清洗模块：负责脱敏、长文本标记与大对象摘要。"""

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
    next_text = content_text
    next_json: dict[str, Any] | None

    if content_json is None:
        next_json = None
    elif isinstance(content_json, dict):
        next_json = dict(content_json)
    else:
        next_json = {"items": content_json}

    if next_text is not None:
        masked = _mask_secrets(next_text)
        next_text = masked
        long_text_meta = _build_long_text_meta(masked)
        if long_text_meta:
            next_json = {**(next_json or {}), "long_text_meta": long_text_meta}

    if next_text is None and next_json is not None:
        raw = json.dumps(next_json, ensure_ascii=False)
        masked = _mask_secrets(raw)
        next_text = masked
        long_text_meta = _build_long_text_meta(masked)
        if long_text_meta:
            next_json = {**next_json, "long_text_meta": long_text_meta}

    original_length = len(next_text or "")
    needs_summary = bool(next_json and isinstance(next_json, dict) and next_json.get("long_text_meta"))
    return SanitizedCapture(
        content_text=next_text,
        content_json=next_json,
        original_length=original_length,
        was_clipped=needs_summary,
    )
