"""memo L1 提取专用规则：长期过滤、标准化与同义合并。"""

from __future__ import annotations

import re
from dataclasses import replace

from app.memo.dedupe import are_memories_similar
from app.memo.dedupe import is_memory_more_complete
from app.memo.dedupe import merge_source_refs
from app.memo.dedupe import normalize_memory_text
from app.memo.types import ExtractedMemoryPayload


VALID_MEMORY_TYPES = {"preference", "fact", "constraint", "goal"}
SHORT_LIVED_PATTERNS = (
    r"这次",
    r"刚刚",
    r"当前这轮",
    r"本轮",
    r"这轮",
    r"这一步",
)
MIN_MEMORY_CONTENT_LENGTH = 8


def is_long_lived_memory(content: str) -> bool:
    """按 memo 口径过滤明显偏短期、偏口语的记忆内容。"""
    normalized = content.strip()
    if len(normalized) < MIN_MEMORY_CONTENT_LENGTH:
        return False
    for pattern in SHORT_LIVED_PATTERNS:
        if re.search(pattern, normalized):
            return False
    return True


def normalize_payload(item: ExtractedMemoryPayload) -> ExtractedMemoryPayload:
    """把单条记忆标准化成更稳定的长期表达。"""
    normalized_content = normalize_memory_text(item.content)
    if not normalized_content.endswith("。"):
        normalized_content = f"{normalized_content}。"
    return replace(item, content=normalized_content)


def merge_payloads(items: list[ExtractedMemoryPayload]) -> ExtractedMemoryPayload:
    """把一组近义记忆合并成一条更完整的结果。"""
    winner = items[0]
    for candidate in items[1:]:
        if is_memory_more_complete(candidate, winner):
            winner = candidate
    merged_source_refs = merge_source_refs(items)
    return ExtractedMemoryPayload(
        memory_type=winner.memory_type,
        content=winner.content,
        priority=max(item.priority for item in items),
        source_refs=merged_source_refs,
    )


def dedupe_payloads(items: list[ExtractedMemoryPayload]) -> list[ExtractedMemoryPayload]:
    """在单次提取结果内先做强去重，避免同义句重复写库。"""
    clusters: list[list[ExtractedMemoryPayload]] = []
    for item in items:
        matched_cluster: list[ExtractedMemoryPayload] | None = None
        for cluster in clusters:
            if any(are_memories_similar(item, existing) for existing in cluster):
                matched_cluster = cluster
                break
        if matched_cluster is None:
            clusters.append([item])
            continue
        matched_cluster.append(item)
    return [merge_payloads(cluster) for cluster in clusters]
