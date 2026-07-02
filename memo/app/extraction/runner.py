"""通用提取执行器：负责 profile 过滤、模型调用与候选级清洗。"""

from __future__ import annotations

from app.extraction.filters import clean_candidates
from app.extraction.filters import filter_source_items
from app.extraction.models import get_extraction_client
from app.extraction.models import get_extraction_model_config
from app.extraction.parser import parse_extracted_candidates
from app.extraction.profiles import ExtractionProfile
from app.extraction.prompting import build_extraction_messages
from app.extraction.types import ExtractionRunResult
from app.extraction.types import ExtractionSourceItem


async def run_extraction(
    profile: ExtractionProfile,
    items: list[ExtractionSourceItem],
    task: str = "extract",
    context: dict[str, str] | None = None,
) -> ExtractionRunResult:
    """执行一次通用提取，但不绑定任何具体落库逻辑。"""
    filtered_items = filter_source_items(items, profile)
    if not filtered_items:
        return ExtractionRunResult(
            source_item_count=0,
            candidate_count=0,
            status="no_source_items",
            candidates=[],
            raw_response_text="[]",
        )

    client = get_extraction_client(task or profile.task)
    model_config = get_extraction_model_config(task or profile.task)
    response = await client.chat.completions.create(
        model=model_config.model,
        temperature=0,
        messages=build_extraction_messages(profile=profile, items=filtered_items, context=context),
    )
    raw_response_text = response.choices[0].message.content or "[]"
    parsed = parse_extracted_candidates(raw_response_text, profile)
    cleaned = clean_candidates(parsed, profile)
    return ExtractionRunResult(
        source_item_count=len(filtered_items),
        candidate_count=len(cleaned),
        status="done",
        candidates=cleaned,
        raw_response_text=raw_response_text,
    )
