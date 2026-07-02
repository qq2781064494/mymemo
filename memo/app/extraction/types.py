"""通用提取层的数据类型定义。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


ExtractionSourceType = Literal[
    "user_message",
    "assistant_message",
    "tool_result",
    "external_document",
    "system_message",
    "memory_injection",
    "agent_error",
]
ExtractionTaskType = Literal["extract"]


@dataclass(slots=True)
class ExtractionSourceItem:
    """提取输入的统一抽象，允许不同 agent 把内容源标准化后复用同一套提取逻辑。"""

    item_id: int | str
    source_type: ExtractionSourceType
    role: str
    content: str
    actor: str | None = None
    summary_text: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(slots=True)
class ExtractedCandidate:
    """通用提取结果对象，后续可被不同业务层映射成自己的领域对象。"""

    item_type: str
    content: str
    priority: int
    source_refs: dict[str, Any]


@dataclass(slots=True)
class ExtractionRunResult:
    """一次通用提取执行的结果。"""

    source_item_count: int
    candidate_count: int
    status: str
    candidates: list[ExtractedCandidate]
    raw_response_text: str
