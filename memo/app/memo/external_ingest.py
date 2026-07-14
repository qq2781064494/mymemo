"""外部提取接入层：把外部候选项或外部 memory 安全映射进入 memo。

外部系统可以已经做了自己的抽取，但进入 memo 时仍必须经过：
- 类型校验
- 长期性过滤
- 规则去重
- 向量判重
- source_refs 补齐

这样外部输入不会绕过 memo 的 L1 质量控制。
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.memo.extract import candidate_to_external_payload
from app.memo.extract import external_memory_to_payload
from app.memo.extract import persist_memory_payloads
from app.memo.types import ExternalExtractCandidate
from app.memo.types import ExternalMemoryPayload
from app.memo.types import ExtractResult
from app.memo.types import ExtractedMemoryPayload


def _with_external_source_refs(
    *,
    payload: ExtractedMemoryPayload,
    source: str,
    user_id: str,
    session_id: str,
    ingest_mode: str,
) -> ExtractedMemoryPayload:
    """统一补齐外部导入来源，保证后续仍能追溯是谁喂进 memo 的。"""
    next_source_refs: dict[str, Any] = {
        "source": source or "external_ingest",
        "user_id": user_id,
        "session_id": session_id,
        "ingest_mode": ingest_mode,
        **(payload.source_refs or {}),
    }
    return ExtractedMemoryPayload(
        memory_type=payload.memory_type,
        content=payload.content,
        priority=payload.priority,
        source_refs=next_source_refs,
        scene_hint=payload.scene_hint,
        scene_reason=payload.scene_reason,
    )


async def ingest_candidates(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    candidates: list[ExternalExtractCandidate],
    source: str = "external_extractor",
) -> ExtractResult:
    """把外部候选项导入 memo，并走和内部提取相同的过滤与去重规则。"""
    mapped_payloads: list[ExtractedMemoryPayload] = []
    invalid_count = 0
    for candidate in candidates:
        # 外部候选项先映射成 memo 可理解的 memory payload；
        # 不支持的类型在这里就被拦下，不允许直接穿透到 memories。
        payload = candidate_to_external_payload(candidate)
        if payload is None:
            invalid_count += 1
            continue
        mapped_payloads.append(
            _with_external_source_refs(
                payload=payload,
                source=source,
                user_id=user_id,
                session_id=session_id,
                ingest_mode="candidate",
            )
        )

    if not mapped_payloads and invalid_count == 0:
        # 调用方可能只是传了空数组，这不应该视为失败；
        # 返回稳定 no_candidates，方便批量导入任务继续推进。
        return ExtractResult(
            session_id=session_id,
            user_id=user_id,
            source_message_count=0,
            extracted_count=0,
            inserted_count=0,
            skipped_count=0,
            status="no_candidates",
            inserted_memory_ids=[],
            quality_metrics={
                "external_candidate_count": 0,
                "invalid_candidate_count": 0,
                "mapped_payload_count": 0,
            },
        )

    # 真正的长期性过滤、规则去重、近义判重都复用内部 L1 持久化流程，
    # 避免“外部导入”绕开 memo 自己的质量门。
    result = await persist_memory_payloads(
        session,
        session_id=session_id,
        user_id=user_id,
        payloads=mapped_payloads,
        source_message_count=len(candidates),
    )
    if invalid_count:
        # 不支持的候选虽然没有进入 payload 流程，但仍应反映在 skipped_count 里，
        # 这样导入统计才能解释“为什么传入数量和真正落库数量对不上”。
        result.skipped_count += invalid_count
    result.quality_metrics = {
        **(result.quality_metrics or {}),
        "external_candidate_count": len(candidates),
        "invalid_candidate_count": invalid_count,
        "mapped_payload_count": len(mapped_payloads),
        "inserted_count": result.inserted_count,
        "skipped_count": result.skipped_count,
    }
    return result


async def ingest_memories(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    memories: list[ExternalMemoryPayload],
    source: str = "external_extractor",
) -> ExtractResult:
    """把外部直接给出的 memory 列表导入 memo，仍然经过过滤和去重。"""
    # 即便外部已经明确传了 memory_type，这里也不直接信任落库，
    # 仍然统一走 memo 的长期过滤、近义去重和追溯补全。
    mapped_payloads = [
        _with_external_source_refs(
            payload=external_memory_to_payload(memory),
            source=source,
            user_id=user_id,
            session_id=session_id,
            ingest_mode="memory",
        )
        for memory in memories
    ]
    if not mapped_payloads:
        # 空 memory 列表直接返回稳定 no_memories，避免调用方把“没有数据”误判成导入异常。
        return ExtractResult(
            session_id=session_id,
            user_id=user_id,
            source_message_count=0,
            extracted_count=0,
            inserted_count=0,
            skipped_count=0,
            status="no_memories",
            inserted_memory_ids=[],
            quality_metrics={
                "external_memory_count": 0,
                "mapped_payload_count": 0,
            },
        )
    # 这里和内部 L1 提取共用同一落库入口，确保外部 memory 也会被统一标准化、过滤和去重。
    result = await persist_memory_payloads(
        session,
        session_id=session_id,
        user_id=user_id,
        payloads=mapped_payloads,
        source_message_count=len(memories),
    )
    result.quality_metrics = {
        **(result.quality_metrics or {}),
        "external_memory_count": len(memories),
        "mapped_payload_count": len(mapped_payloads),
        "inserted_count": result.inserted_count,
        "skipped_count": result.skipped_count,
    }
    return result
