"""通用提取层的 profile 定义。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ExtractionProfile:
    """定义某类提取任务允许的输入、允许的输出以及提示词。"""

    name: str
    system_prompt: str
    instruction_text: str
    allowed_source_types: set[str]
    allowed_item_types: set[str]
    task: str = "extract"
    type_field_aliases: tuple[str, ...] = ("item_type", "memory_type")
    dedupe_within_run: bool = True
    include_long_text_summary: bool = True
    drop_empty_content: bool = True
    extra_hints: list[str] = field(default_factory=list)
