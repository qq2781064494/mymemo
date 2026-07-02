"""通用提取层的模型输出解析器。"""

from __future__ import annotations

import json
from typing import Any

from app.extraction.profiles import ExtractionProfile
from app.extraction.types import ExtractedCandidate


def strip_json_fence(raw_text: str) -> str:
    """去掉模型偶发返回的 markdown fenced 包装。"""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_extracted_candidates(raw_text: str, profile: ExtractionProfile) -> list[ExtractedCandidate]:
    """把模型输出解析成通用候选项列表。"""
    payload = json.loads(strip_json_fence(raw_text))
    if not isinstance(payload, list):
        raise ValueError("模型返回结果必须是 JSON 数组。")

    parsed: list[ExtractedCandidate] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        item_type = _pick_item_type(item, profile.type_field_aliases)
        content = item.get("content")
        priority = item.get("priority", 50)
        source_refs = item.get("source_refs") or {}
        if not item_type or not isinstance(content, str):
            continue
        if not isinstance(priority, int):
            priority = 50
        if not isinstance(source_refs, dict):
            source_refs = {}
        parsed.append(
            ExtractedCandidate(
                item_type=item_type,
                content=content.strip(),
                priority=priority,
                source_refs=source_refs,
            )
        )
    return parsed


def _pick_item_type(item: dict[str, Any], aliases: tuple[str, ...]) -> str | None:
    """兼容不同 profile 使用的类型字段命名。"""
    for alias in aliases:
        value = item.get(alias)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None
