"""记忆去重与主题裁剪工具：供 extract 和 recall 共用。"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any


TOPIC_RULES: dict[str, tuple[str, ...]] = {
    "zh_comments": ("中文注释", "中文协作", "中文交流", "中文说明"),
    "concise_explain": ("简洁", "简明", "简短", "直接", "冗长", "解释", "说明风格"),
    "mysql_redis": ("mysql", "redis", "sqlite", "数据库", "存储方案"),
    "langgraph_memory": ("langgraph", "记忆层", "长期记忆", "记忆系统"),
}

PHRASE_NORMALIZATIONS: tuple[tuple[str, str], ...] = (
    ("优先采用", "优先使用"),
    ("希望使用", "优先使用"),
    ("倾向使用", "优先使用"),
    ("保持简洁", "简洁"),
    ("解释要简洁", "解释简洁"),
    ("解释保持简洁", "解释简洁"),
    ("说明保持简洁", "解释简洁"),
    ("解释风格简洁", "解释简洁"),
    ("请优先用中文注释", "优先使用中文注释"),
    ("使用中文注释", "中文注释"),
    ("保留mysql和redis", "保留 mysql redis"),
    ("不切换到sqlite", "不切 sqlite"),
)

STOP_TERMS = {
    "用户",
    "项目",
    "当前",
    "合作",
    "偏好",
    "希望",
    "优先",
    "使用",
    "解释",
    "简洁",
    "风格",
    "保留",
    "当前项目",
}


def normalize_memory_text(content: str) -> str:
    """统一记忆文本的轻量表述，便于做近义判断。"""
    normalized = content.strip().lower()
    normalized = re.sub(r"[。！？!?,，；;：:]+$", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    for source, target in PHRASE_NORMALIZATIONS:
        normalized = normalized.replace(source, target)
    return normalized.strip()


def extract_memory_topics(content: str) -> set[str]:
    """按规则抽取主题标签，用于聚类与裁剪。"""
    normalized = normalize_memory_text(content)
    topics: set[str] = set()
    for topic, patterns in TOPIC_RULES.items():
        if any(pattern in normalized for pattern in patterns):
            topics.add(topic)
    return topics


def extract_memory_keywords(content: str) -> set[str]:
    """抽取轻量关键词集合，作为主题规则之外的相似度辅助。"""
    normalized = normalize_memory_text(content)
    raw_terms = set(re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]{2,}", normalized))
    keywords = {term for term in raw_terms if term not in STOP_TERMS}
    for topic in extract_memory_topics(content):
        keywords.add(f"topic:{topic}")
    return keywords


def is_memory_more_complete(candidate: Any, current: Any) -> bool:
    """判断哪条记忆信息覆盖更完整，用于去重保留。"""
    candidate_topics = extract_memory_topics(candidate.content)
    current_topics = extract_memory_topics(current.content)
    candidate_keywords = extract_memory_keywords(candidate.content)
    current_keywords = extract_memory_keywords(current.content)
    # 这里不只看文本长度，还同时看主题覆盖、关键词覆盖和优先级，
    # 目的是让“信息更完整的那条”留下，而不是简单保留最长句子。
    candidate_score = (
        len(candidate_topics),
        len(candidate_keywords),
        getattr(candidate, "priority", 0),
        len(normalize_memory_text(candidate.content)),
    )
    current_score = (
        len(current_topics),
        len(current_keywords),
        getattr(current, "priority", 0),
        len(normalize_memory_text(current.content)),
    )
    return candidate_score > current_score


def are_memories_similar(
    left: Any,
    right: Any,
    *,
    type_getter: Callable[[Any], str] = lambda item: item.memory_type,
    content_getter: Callable[[Any], str] = lambda item: item.content,
) -> bool:
    """按规则判断两条记忆是否属于同主题近义内容。"""
    if type_getter(left) != type_getter(right):
        # memory_type 不同直接视为不同语义层，避免 preference/fact 被混成一条。
        return False

    left_content = normalize_memory_text(content_getter(left))
    right_content = normalize_memory_text(content_getter(right))
    if not left_content or not right_content:
        return False
    if left_content == right_content:
        return True
    if left_content in right_content or right_content in left_content:
        return True

    left_topics = extract_memory_topics(left_content)
    right_topics = extract_memory_topics(right_content)
    if left_topics and right_topics:
        if left_topics == right_topics:
            return True
        if left_topics.issubset(right_topics) or right_topics.issubset(left_topics):
            return True

    left_keywords = extract_memory_keywords(left_content)
    right_keywords = extract_memory_keywords(right_content)
    if not left_keywords or not right_keywords:
        return False
    overlap = left_keywords & right_keywords
    # 关键词重叠比是最后一道兜底近义判断：
    # 既没命中完全相同文本，也没命中主题规则时，再靠词汇覆盖度判断。
    overlap_ratio = len(overlap) / max(1, min(len(left_keywords), len(right_keywords)))
    return overlap_ratio >= 0.6


def merge_source_refs(items: Iterable[Any]) -> dict[str, Any]:
    """把多条记忆来源合并成一份稳定 source_refs。"""
    merged: dict[str, Any] = {}
    list_fields: dict[str, list[Any]] = {
        "message_ids": [],
        "event_ids": [],
        "attachment_ids": [],
    }
    for item in items:
        source_refs = getattr(item, "source_refs", {}) or {}
        if not isinstance(source_refs, dict):
            continue
        for key, value in source_refs.items():
            if key in list_fields and isinstance(value, list):
                bucket = list_fields[key]
                for member in value:
                    if member not in bucket:
                        bucket.append(member)
            elif key not in merged:
                # 标量字段保留第一次出现的值，避免把 session_id/user_id 之类的稳定来源来回覆盖。
                merged[key] = value
    for key, values in list_fields.items():
        if not values:
            continue
        if key in {"message_ids", "event_ids"}:
            # event/message id 保持排序，方便后续回表和测试断言稳定。
            merged[key] = sorted(value for value in values if isinstance(value, int))
        else:
            merged[key] = values
    return merged
