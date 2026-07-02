"""通用提取层的输入过滤与轻量去重。"""

from __future__ import annotations

from app.extraction.profiles import ExtractionProfile
from app.extraction.types import ExtractedCandidate
from app.extraction.types import ExtractionSourceItem


def filter_source_items(items: list[ExtractionSourceItem], profile: ExtractionProfile) -> list[ExtractionSourceItem]:
    """按 profile 白名单过滤可参与提取的 source。"""
    filtered: list[ExtractionSourceItem] = []
    for item in items:
        if item.source_type not in profile.allowed_source_types:
            continue
        if profile.drop_empty_content and not item.content.strip():
            continue
        filtered.append(item)
    return filtered


def clean_candidates(
    candidates: list[ExtractedCandidate],
    profile: ExtractionProfile,
) -> list[ExtractedCandidate]:
    """做通用层最小清洗，只保留合法类型并按内容做轻量去重。"""
    filtered: list[ExtractedCandidate] = []
    seen: dict[tuple[str, str], ExtractedCandidate] = {}
    for candidate in candidates:
        content = candidate.content.strip()
        if not content:
            continue
        if candidate.item_type not in profile.allowed_item_types:
            continue
        normalized_key = (candidate.item_type, " ".join(content.split()))
        normalized_candidate = ExtractedCandidate(
            item_type=candidate.item_type,
            content=content,
            priority=max(1, min(candidate.priority, 100)),
            source_refs=candidate.source_refs,
        )
        if not profile.dedupe_within_run:
            filtered.append(normalized_candidate)
            continue
        existing = seen.get(normalized_key)
        if existing is None or normalized_candidate.priority >= existing.priority:
            seen[normalized_key] = normalized_candidate
    if profile.dedupe_within_run:
        return list(seen.values())
    return filtered
