"""通用提取 prompt 构造器。"""

from __future__ import annotations

from app.extraction.profiles import ExtractionProfile
from app.extraction.types import ExtractionSourceItem


def build_extraction_messages(
    *,
    profile: ExtractionProfile,
    items: list[ExtractionSourceItem],
    context: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """把多源输入整理成统一的提取 messages。"""
    context = context or {}
    lines: list[str] = []
    for item in items:
        line = (
            f"[item_id={item.item_id}] "
            f"[source_type={item.source_type}] "
            f"[role={item.role}] "
            f"[actor={item.actor or ''}] "
            f"{item.content}"
        )
        if profile.include_long_text_summary and item.summary_text:
            line += f"\n[long_text_summary] {item.summary_text}"
        lines.append(line)

    meta_lines = [f"{key}={value}" for key, value in context.items() if value]
    hint_lines = "\n".join(profile.extra_hints)
    user_prompt = (
        f"{chr(10).join(meta_lines)}\n"
        f"{profile.instruction_text}\n"
        f"{hint_lines}\n\n"
        f"{chr(10).join(lines)}"
    ).strip()
    return [
        {"role": "system", "content": profile.system_prompt},
        {"role": "user", "content": user_prompt},
    ]
