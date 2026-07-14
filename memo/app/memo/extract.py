"""L1 提取层：从 L0 事件真源沉淀原子长期记忆。

本文件是 memo 内部提取主入口，不再拆成通用 extraction 平台。
主流程是：
1. 从 memory_events 读取可提取事件。
2. 排除 memory_injection / agent_error / system_message 等非真源候选。
3. 组装 LLM 提取视图，长文本摘要只作为辅助上下文。
4. 解析模型返回的候选 atom。
5. 做长期性过滤、规则去重、向量判重。
6. 写入 memories，并保留 source_refs 证据链。

不负责：
- L2 场景 update/merge
- L3 persona 刷新
- demo 页面解释
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models.event import MemoryEvent
from app.integrations.llm import get_text_model_client
from app.integrations.llm import get_text_model_config
from app.integrations.llm_output import normalize_chat_completion
from app.memo.dedupe import are_memories_similar
from app.memo.dedupe import is_memory_more_complete
from app.memo.dedupe import merge_source_refs
from app.memo.dedupe import normalize_memory_text
from app.memo.storage import find_similar_memory
from app.memo.storage import get_recent_extractable_events
from app.memo.storage import insert_memory
from app.memo.types import ExternalExtractCandidate
from app.memo.types import ExternalMemoryPayload
from app.memo.types import ExtractResult
from app.memo.types import ExtractedMemoryPayload
from app.memo.vector_index import search_similar_documents


ExtractionSourceType = Literal[
    "user_message",
    "assistant_message",
    "tool_result",
    "external_document",
    "system_message",
    "memory_injection",
    "agent_error",
]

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
MIN_LONG_LIVED_SCORE = 60


@dataclass(slots=True)
class ExtractionSourceItem:
    """提取输入的统一事件视图。"""

    item_id: int | str
    source_type: ExtractionSourceType
    role: str
    content: str
    actor: str | None = None
    summary_text: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(slots=True)
class ExtractedCandidate:
    """模型返回的候选项，还未进入 memo 领域落库。"""

    item_type: str
    content: str
    priority: int
    source_refs: dict[str, Any]
    scene_hint: str | None = None
    scene_reason: str | None = None
    long_lived_score: int | None = None


@dataclass(slots=True)
class ExtractionRunResult:
    """一次内部提取执行的结果。"""

    source_item_count: int
    raw_candidate_count: int
    candidate_count: int
    status: str
    candidates: list[ExtractedCandidate]
    raw_response_text: str
    quality_metrics: dict[str, Any] | None = None


@dataclass(slots=True)
class ExtractionProfile:
    """定义某类提取任务的输入白名单、输出类型和提示词。"""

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


@dataclass(slots=True)
class MemoryPersistStats:
    """L1 payload 落库阶段的计数器。

    单独建这个小对象，是为了让 `persist_memory_payloads()` 的主流程只表达：
    过滤 -> 去重 -> 插入，而不是散落维护十几个计数字段。
    """

    inserted_count: int = 0
    skipped_count: int = 0
    short_lived_filtered_count: int = 0
    low_long_lived_score_filtered_count: int = 0
    duplicate_skipped_count: int = 0
    inserted_memory_ids: list[int] = field(default_factory=list)
    filter_reason_counts: dict[str, int] = field(
        default_factory=lambda: {
            "short_lived": 0,
            "low_long_lived_score": 0,
            "duplicate": 0,
        }
    )


L1_EXTRACTION_SYSTEM_PROMPT = """你要从一段对话中提取可长期复用的记忆。
只返回 JSON 数组，不要输出任何额外说明。
每一项必须包含：
- memory_type: 取值只能是 preference、fact、constraint、goal
- content: 简洁中文句子
- priority: 1 到 100 的整数
- long_lived_score: 1 到 100 的整数，表示这条候选未来多轮复用的稳定程度
- source_refs: 包含 session_id 和 message_ids 的对象
- scene_hint: 这条记忆最可能归属的长期主题/场景标题，必须是简洁中文短语
- scene_reason: 为什么它属于这个场景，必须是简洁中文短句

只提取长期有效、后续仍可能复用的记忆。
应保留：
- 稳定的用户偏好与协作风格
- 长期项目约束
- 持续性目标
- 未来多轮对话中仍可能复用的事实

不要保留：
- 一次性任务步骤
- 临时聊天上下文
- 同一意思的重复改写
- 寒暄或情绪化填充
- 助手冗长解释
- 之后大概率不会再用到的细节

content 规则：
- 使用简洁的中文陈述句
- 一条记忆只表达一个稳定事实
- 不要把许多无关事实混成一个大总结
- 避免使用“这次”“刚刚”“当前这轮”“本轮提到”这类短期措辞
- 优先做稳定抽象，不要机械照抄原话
- 如果两条候选记忆高度相似，保留信息更完整的那条
- long_lived_score 低于 60 的内容通常不应输出；如果输出，memo 会在落库前过滤

scene_hint 规则：
- 用于提前帮助 L2 聚合场景，类似“中文协作与简洁表达偏好”“memo 项目存储约束”
- 不要写成一次性任务名
- 同一长期主题尽量使用一致标题
- 如果无法判断，填“通用长期记忆”

不要输出 markdown。
"""


def build_memo_l1_extraction_profile() -> ExtractionProfile:
    """构造 memo 内部 L1 提取 profile。"""
    return ExtractionProfile(
        name="memo_l1",
        task="extract",
        system_prompt=L1_EXTRACTION_SYSTEM_PROMPT,
        instruction_text="下面是最近的多源上下文，请提取可复用的长期记忆，并以 JSON 数组返回。",
        allowed_source_types={"user_message", "assistant_message", "tool_result", "external_document"},
        allowed_item_types=set(VALID_MEMORY_TYPES),
        extra_hints=[
            "source_refs.message_ids 应尽量引用参与提取的 item_id。",
            "如果原文提供了 long_text_summary，可以把它作为辅助理解，但不要把摘要机械复制成记忆。",
            "scene_hint 用来帮助后续 L2 场景归并，请尽量稳定、短小、可复用。",
        ],
    )


def get_extraction_client(task: str):
    """按任务路由返回文本模型客户端。"""
    return get_text_model_client(task)


def get_extraction_model_config(task: str):
    """按任务路由返回文本模型配置。"""
    return get_text_model_config(task)


def filter_source_items(items: list[ExtractionSourceItem], profile: ExtractionProfile) -> list[ExtractionSourceItem]:
    """先按 source 白名单过滤，避免不该提取的事件进入 prompt。"""
    filtered: list[ExtractionSourceItem] = []
    for item in items:
        if item.source_type not in profile.allowed_source_types:
            continue
        if profile.drop_empty_content and not item.content.strip():
            continue
        filtered.append(item)
    return filtered


def _format_source_metadata_for_prompt(item: ExtractionSourceItem) -> str:
    """把 L0 真源索引整理成 prompt 里的显式元信息。

    L1 提取时模型看到的正文可能被摘要、附件说明或工具前缀增强过；真正用于
    回表审计的仍是 event_id / turn_id / attachment_id。这里把这些索引单独
    写成 `[source_meta]`，避免模型只从自然语言正文里猜来源。
    """

    metadata = item.metadata or {}
    parts: list[str] = []
    for field in ("event_id", "session_id", "user_id", "turn_id"):
        value = metadata.get(field)
        if value not in (None, ""):
            parts.append(f"{field}={value}")

    attachment_ids: list[str] = []
    for ref in metadata.get("attachment_refs") or []:
        if not isinstance(ref, dict):
            continue
        attachment_id = ref.get("attachment_id")
        if isinstance(attachment_id, str) and attachment_id:
            attachment_ids.append(attachment_id)
    if attachment_ids:
        parts.append(f"attachment_ids={attachment_ids}")

    return f"[source_meta] {' '.join(parts)}" if parts else ""


def build_extraction_messages(
    *,
    profile: ExtractionProfile,
    items: list[ExtractionSourceItem],
    context: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """把事件输入整理成统一提取 prompt。"""
    context = context or {}
    lines: list[str] = []
    for item in items:
        # 这里保留 item_id/source_type/role/actor 这些显式标签，
        # 让模型输出 source_refs 时更容易准确指回原始输入项。
        line = (
            f"[item_id={item.item_id}] "
            f"[source_type={item.source_type}] "
            f"[role={item.role}] "
            f"[actor={item.actor or ''}] "
            f"{item.content}"
        )
        source_meta = _format_source_metadata_for_prompt(item)
        if source_meta:
            # 真正可审计的回源字段单独放一行，避免被正文语义淹没。
            line += f"\n{source_meta}"
        if profile.include_long_text_summary and item.summary_text:
            # 长文本摘要只作为辅助理解，不替代正文，也不保证一定会被转成记忆。
            line += f"\n[long_text_summary] {item.summary_text}"
        lines.append(line)

    meta_lines = [f"{key}={value}" for key, value in context.items() if value]
    hint_lines = "\n".join(profile.extra_hints)
    # 最终 prompt 结构固定成：上下文元信息 -> 指令 -> 额外提示 -> 多源输入，
    # 这样不同提取轮次更容易保持输出稳定。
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


def strip_json_fence(raw_text: str) -> str:
    """去掉模型偶发返回的 markdown 代码块包装。"""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _pick_item_type(item: dict[str, Any], aliases: tuple[str, ...]) -> str | None:
    """按当前 profile 指定的字段名提取类型。"""
    for alias in aliases:
        value = item.get(alias)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def parse_extracted_candidates(raw_text: str, profile: ExtractionProfile) -> list[ExtractedCandidate]:
    """解析模型输出，得到候选项列表。"""
    payload = json.loads(strip_json_fence(raw_text))
    if not isinstance(payload, list):
        raise ValueError("模型返回结果必须是 JSON 数组。")

    parsed: list[ExtractedCandidate] = []
    for item in payload:
        if not isinstance(item, dict):
            # 非对象项直接忽略，保证单条脏输出不会污染整批解析。
            continue
        item_type = _pick_item_type(item, profile.type_field_aliases)
        content = item.get("content")
        priority = item.get("priority", 50)
        long_lived_score = item.get("long_lived_score")
        source_refs = item.get("source_refs") or {}
        scene_hint = item.get("scene_hint")
        scene_reason = item.get("scene_reason")
        if not item_type or not isinstance(content, str):
            # 至少要有类型和正文，否则这条候选无法映射成 memo L1 payload。
            continue
        if not isinstance(priority, int):
            priority = 50
        if not isinstance(long_lived_score, int):
            long_lived_score = None
        if not isinstance(source_refs, dict):
            source_refs = {}
        # 这里先做字段级别容错和边界裁剪，后续 clean/persist 再决定是否真正保留。
        parsed.append(
            ExtractedCandidate(
                item_type=item_type,
                content=content.strip(),
                priority=priority,
                source_refs=source_refs,
                scene_hint=scene_hint.strip() if isinstance(scene_hint, str) and scene_hint.strip() else None,
                scene_reason=scene_reason.strip() if isinstance(scene_reason, str) and scene_reason.strip() else None,
                long_lived_score=max(1, min(long_lived_score, 100)) if long_lived_score is not None else None,
            )
        )
    return parsed


def clean_candidates(candidates: list[ExtractedCandidate], profile: ExtractionProfile) -> list[ExtractedCandidate]:
    """在通用候选层做最小清洗，不让明显脏结果进入 memo 映射。"""
    filtered: list[ExtractedCandidate] = []
    seen: dict[tuple[str, str], ExtractedCandidate] = {}
    for candidate in candidates:
        content = candidate.content.strip()
        if not content:
            continue
        if candidate.item_type not in profile.allowed_item_types:
            continue
        # 这一层只按“类型 + 归一化文本”做轻量去重，
        # 避免模型同轮输出两条几乎相同的候选。
        normalized_key = (candidate.item_type, " ".join(content.split()))
        normalized_candidate = ExtractedCandidate(
            item_type=candidate.item_type,
            content=content,
            priority=max(1, min(candidate.priority, 100)),
            source_refs=candidate.source_refs,
            # scene_hint / scene_reason 是 L1 提前给 L2 的场景线索，清洗时不能丢。
            scene_hint=candidate.scene_hint,
            scene_reason=candidate.scene_reason,
            # long_lived_score 是候选质量控制字段，最终不单独落 memory 表。
            long_lived_score=candidate.long_lived_score,
        )
        if not profile.dedupe_within_run:
            filtered.append(normalized_candidate)
            continue
        existing = seen.get(normalized_key)
        if existing is None or normalized_candidate.priority >= existing.priority:
            # 同轮完全同 key 的候选，优先保留 priority 更高的那条。
            seen[normalized_key] = normalized_candidate
    return list(seen.values()) if profile.dedupe_within_run else filtered


def _long_lived_score_summary(scores: list[int | None]) -> dict[str, Any]:
    """汇总长期性评分，方便诊断 L1 提取质量是否稳定。"""
    present_scores = [score for score in scores if isinstance(score, int)]
    missing_count = len(scores) - len(present_scores)
    if not present_scores:
        return {
            "present_count": 0,
            "missing_count": missing_count,
            "min": None,
            "max": None,
            "avg": None,
        }
    return {
        "present_count": len(present_scores),
        "missing_count": missing_count,
        "min": min(present_scores),
        "max": max(present_scores),
        "avg": round(sum(present_scores) / len(present_scores), 2),
    }


def _scene_hint_summary(payloads: list[ExtractedMemoryPayload]) -> dict[str, Any]:
    """汇总 L1 的 scene_hint 覆盖情况。

    TencentDB-Agent-Memory 的 L1 会提前产出 scene_name，后续 L2 才能稳定归并。
    这里把 scene_hint 覆盖率写进质量指标，方便 playback / 诊断包发现：
    L1 是真的在给 L2 提供场景线索，还是又退回了平铺 memory。
    """

    total = len(payloads)
    hints = [(item.scene_hint or "").strip() for item in payloads]
    present = [hint for hint in hints if hint]
    groups: dict[str, list[int]] = {}
    for index, item in enumerate(payloads):
        hint = (item.scene_hint or "").strip()
        if not hint:
            continue
        # L1 的 scene_hint 不是只看有没有，还要看能不能形成 L2 候选簇。
        # 至少两条 L1 指向同一长期主题时，L2 才更有把握 update/create 一个场景块。
        groups.setdefault(hint, []).append(index)
    ready_groups = [
        {"scene_hint": hint, "payload_indexes": indexes, "memory_count": len(indexes)}
        for hint, indexes in sorted(groups.items())
        if len(indexes) >= 2
    ]
    singleton_hints = [hint for hint, indexes in sorted(groups.items()) if len(indexes) == 1]
    return {
        "total_count": total,
        "present_count": len(present),
        "missing_count": total - len(present),
        "coverage_rate": round(len(present) / total, 4) if total else None,
        "unique_count": len(set(present)),
        "top_hints": sorted(set(present))[:10],
        "ready_group_count": len(ready_groups),
        "ready_groups": ready_groups[:10],
        "singleton_hints": singleton_hints[:10],
        "l2_ready": bool(ready_groups),
    }


def _build_l1_quality_summary(
    *,
    raw_candidate_count: int,
    payload_count: int,
    deduped_payload_count: int,
    short_lived_filtered_count: int,
    low_long_lived_score_filtered_count: int,
    duplicate_skipped_count: int,
    inserted_count: int,
    skipped_count: int,
    scene_hint_summary: dict[str, Any],
    score_summary: dict[str, Any],
) -> dict[str, Any]:
    """生成一眼可读的 L1 提取质量摘要。

    TencentDB-Agent-Memory 的主链很重视“每层沉淀是否真的有效”。这里不再只散落
    原始计数，而是给 L1 一个稳定摘要，方便 demo / worker / 回放直接判断：
    是模型没提出来、被过滤掉、被去重跳过，还是成功写入了可供 L2 使用的 atom。
    """

    filtered_count = short_lived_filtered_count + low_long_lived_score_filtered_count
    within_run_dropped_count = max(0, payload_count - deduped_payload_count)
    if inserted_count > 0:
        status = "inserted"
        next_action = "continue_l2_grouping"
    elif raw_candidate_count == 0:
        status = "empty"
        next_action = "wait_for_more_events"
    elif filtered_count > 0 and filtered_count >= deduped_payload_count:
        status = "filtered"
        next_action = "tighten_or_review_l1_prompt"
    elif duplicate_skipped_count > 0 and duplicate_skipped_count >= deduped_payload_count:
        status = "duplicates"
        next_action = "no_new_memory_needed"
    else:
        status = "skipped"
        next_action = "review_quality_metrics"

    return {
        "status": status,
        "next_action": next_action,
        "raw_candidate_count": raw_candidate_count,
        "payload_count": payload_count,
        "deduped_payload_count": deduped_payload_count,
        "within_run_dropped_count": within_run_dropped_count,
        "filtered_count": filtered_count,
        "short_lived_filtered_count": short_lived_filtered_count,
        "low_long_lived_score_filtered_count": low_long_lived_score_filtered_count,
        "duplicate_skipped_count": duplicate_skipped_count,
        "inserted_count": inserted_count,
        "skipped_count": skipped_count,
        "scene_hint_coverage_rate": scene_hint_summary.get("coverage_rate"),
        "scene_hint_l2_ready": scene_hint_summary.get("l2_ready"),
        "long_lived_score_present_count": score_summary.get("present_count"),
        "long_lived_score_missing_count": score_summary.get("missing_count"),
    }


async def run_extraction(
    profile: ExtractionProfile,
    items: list[ExtractionSourceItem],
    task: str = "extract",
    context: dict[str, str] | None = None,
) -> ExtractionRunResult:
    """执行一次 memo 内部提取，但不直接决定落库。"""
    filtered_items = filter_source_items(items, profile)
    if not filtered_items:
        # 没有合法 source item 时返回稳定 no-op 结果，
        # 让上层区分“这次没有可提取输入”和“模型或数据库真的失败”。
        return ExtractionRunResult(
            source_item_count=0,
            raw_candidate_count=0,
            candidate_count=0,
            status="no_source_items",
            candidates=[],
            raw_response_text="[]",
            quality_metrics={
                "source_item_count": 0,
                "raw_candidate_count": 0,
                "cleaned_candidate_count": 0,
                "cleaned_dropped_count": 0,
                "candidate_long_lived_score_summary": _long_lived_score_summary([]),
            },
        )

    # 提取阶段只做“让模型提出候选”，还不会写 memories；
    # 这样调用方可以在落库前继续做规则过滤、质量统计和去重。
    client = get_extraction_client(task or profile.task)
    model_config = get_extraction_model_config(task or profile.task)
    response = await client.chat.completions.create(
        model=model_config.model,
        temperature=0,
        messages=build_extraction_messages(profile=profile, items=filtered_items, context=context),
    )
    # 所有 OpenAI-compatible 网关输出都先归一化，避免 choices=[]、content list
    # 或 dict 响应导致提取任务直接崩掉。
    normalized_response = normalize_chat_completion(response)
    raw_response_text = normalized_response.content or "[]"
    parsed = parse_extracted_candidates(raw_response_text, profile)
    # cleaned 只做最小清洗和同轮去重，不决定长期性，也不查库判重。
    cleaned = clean_candidates(parsed, profile)
    return ExtractionRunResult(
        source_item_count=len(filtered_items),
        raw_candidate_count=len(parsed),
        candidate_count=len(cleaned),
        status="done",
        candidates=cleaned,
        raw_response_text=raw_response_text,
        quality_metrics={
            "source_item_count": len(filtered_items),
            "raw_candidate_count": len(parsed),
            "cleaned_candidate_count": len(cleaned),
            "cleaned_dropped_count": max(0, len(parsed) - len(cleaned)),
            "candidate_long_lived_score_summary": _long_lived_score_summary(
                [item.long_lived_score for item in cleaned]
            ),
        },
    )


def _is_long_lived_memory(content: str) -> bool:
    """按 memo 口径过滤明显偏短期、偏口语的记忆内容。"""
    normalized = content.strip()
    if len(normalized) < MIN_MEMORY_CONTENT_LENGTH:
        return False
    for pattern in SHORT_LIVED_PATTERNS:
        if re.search(pattern, normalized):
            return False
    return True


def _normalize_payload(item: ExtractedMemoryPayload) -> ExtractedMemoryPayload:
    """把单条记忆标准化成更稳定的长期表述。"""
    normalized_content = normalize_memory_text(item.content)
    if not normalized_content.endswith("。"):
        normalized_content = f"{normalized_content}。"
    return replace(item, content=normalized_content)


def _merge_payloads(items: list[ExtractedMemoryPayload]) -> ExtractedMemoryPayload:
    """把同一主题的多条 payload 合并成一条更完整的结果。"""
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
        scene_hint=winner.scene_hint,
        scene_reason=winner.scene_reason,
        long_lived_score=max((item.long_lived_score or 0) for item in items) or None,
    )


def _dedupe_payloads(items: list[ExtractedMemoryPayload]) -> list[ExtractedMemoryPayload]:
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
    return [_merge_payloads(cluster) for cluster in clusters]


def event_to_source_item(event: MemoryEvent) -> ExtractionSourceItem | None:
    """把 event 真源统一投影成提取输入对象。

    这里严格遵守“原始事件是真源，摘要和附件元信息只是辅助表示”：
    - `content` 仍优先使用事件原文
    - `summary_text` 只是长文本辅助理解
    - `attachment_refs` 只作为提取提示补充，不直接把附件正文混入消息正文
    """
    text = (event.content_text or "").strip()
    if not text:
        # 没有正文的事件不进入 L1 提取，避免把纯状态事件误当成长期事实来源。
        return None
    role_map = {
        "user_message": "user",
        "assistant_message": "assistant",
        "tool_result": "tool",
        "external_document": "document",
        "system_message": "system",
        "memory_injection": "memory",
        "agent_error": "error",
    }
    role = role_map.get(event.event_type)
    if role is None:
        # 未知 event_type 不强行猜角色，宁可跳过也不把语义标签打错。
        return None
    if event.event_type == "tool_result":
        tool_name = ""
        if isinstance(event.content_json, dict):
            tool_name = str(event.content_json.get("tool_name") or "")
        # tool_result 前缀帮助模型理解“这段话是工具输出，不是用户自然表达”。
        text = f"[tool_result:{tool_name or event.actor}] {text}"
    attachment_refs: list[dict[str, Any]] = []
    if isinstance(event.content_json, dict):
        raw_refs = event.content_json.get("attachment_refs") or []
        if isinstance(raw_refs, list):
            attachment_refs = [ref for ref in raw_refs if isinstance(ref, dict)]
    if attachment_refs:
        attachment_lines = []
        for ref in attachment_refs:
            file_name = str(ref.get("file_name") or "")
            attachment_type = str(ref.get("attachment_type") or "")
            mime_type = str(ref.get("mime_type") or "")
            attachment_lines.append(
                f"- attachment_id={ref.get('attachment_id') or ''} "
                f"name={file_name} type={attachment_type} mime={mime_type}"
            )
        # 这里只补附件元信息，不把附件正文直接拼进来，避免 L1 混淆消息真源与文件内容真源。
        text = f"{text}\n[attachment_refs]\n" + "\n".join(attachment_lines)
    return ExtractionSourceItem(
        item_id=event.id,
        source_type=event.event_type,
        role=role,
        actor=event.actor,
        content=text,
        summary_text=(str(getattr(event, "summary_text", "") or "").strip() or None),
        metadata={
            "event_id": getattr(event, "event_id", None),
            "session_id": getattr(event, "session_id", None),
            "user_id": getattr(event, "user_id", None),
            "turn_id": getattr(event, "turn_id", None),
            "attachment_refs": attachment_refs,
        },
    )


def candidate_to_memory_payload(candidate: ExtractedCandidate) -> ExtractedMemoryPayload:
    """把候选项映射成 memo 可消费的 L1 payload。"""
    return ExtractedMemoryPayload(
        memory_type=candidate.item_type,  # type: ignore[arg-type]
        content=candidate.content,
        priority=candidate.priority,
        source_refs=candidate.source_refs,
        scene_hint=candidate.scene_hint,
        scene_reason=candidate.scene_reason,
        long_lived_score=candidate.long_lived_score,
    )


def candidate_to_external_payload(candidate: ExternalExtractCandidate) -> ExtractedMemoryPayload | None:
    """把外部候选项映射成 memo payload；非法类型直接丢弃。"""
    if candidate.item_type not in VALID_MEMORY_TYPES:
        # 外部系统可以传自定义候选类型，但 memo L1 只接受受控的四类 memory_type。
        return None
    return ExtractedMemoryPayload(
        memory_type=candidate.item_type,  # type: ignore[arg-type]
        content=candidate.content,
        priority=candidate.priority,
        source_refs=candidate.source_refs,
        scene_hint=candidate.scene_hint,
        scene_reason=candidate.scene_reason,
    )


def external_memory_to_payload(memory: ExternalMemoryPayload) -> ExtractedMemoryPayload:
    """把外部直接传入的 memory 对象映射成统一 payload。"""
    return ExtractedMemoryPayload(
        memory_type=memory.memory_type,
        content=memory.content,
        priority=memory.priority,
        source_refs=memory.source_refs,
        scene_hint=memory.scene_hint,
        scene_reason=memory.scene_reason,
    )


def _payload_filter_reason(item: ExtractedMemoryPayload) -> str | None:
    """判断一个 L1 payload 是否应在落库前被过滤。

    L1 只保存长期可复用 atom：短期措辞、过低 long_lived_score 都不应该进入
    `memories`，否则后续 L2/L3 会被噪声污染。
    """
    if not _is_long_lived_memory(item.content):
        return "short_lived"
    if item.long_lived_score is not None and item.long_lived_score < MIN_LONG_LIVED_SCORE:
        return "low_long_lived_score"
    return None


def _record_persist_skip(stats: MemoryPersistStats, reason: str) -> None:
    """记录 L1 payload 被过滤或去重跳过的原因。"""
    stats.skipped_count += 1
    # 所有 skip 都统一累计到 reason 计数，方便回放和诊断包直接看分布而不是手算。
    stats.filter_reason_counts[reason] += 1
    if reason == "short_lived":
        stats.short_lived_filtered_count += 1
    if reason == "low_long_lived_score":
        stats.low_long_lived_score_filtered_count += 1
    if reason == "duplicate":
        stats.duplicate_skipped_count += 1


async def _find_duplicate_memory_for_payload(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str,
    item: ExtractedMemoryPayload,
) -> object | None:
    """按“向量优先、SQL 兜底”的顺序检查 L1 近义重复。

    向量能拦住同义改写；SQL 兜底保证 Milvus/embedding 暂时不可用时，
    L1 主链不会因为外部索引失败而完全停止。
    """
    try:
        # 先查向量近义，主要是为了拦住“表述不同但含义相同”的重复记忆。
        hits = await search_similar_documents(
            item.content,
            doc_type="memory",
            user_id=user_id,
            top_k=3,
        )
        duplicate = next(
            (
                hit
                for hit in hits
                if hit.doc_type == "memory"
                and hit.score >= get_settings().VECTOR_DEDUPE_MEMORY_THRESHOLD
            ),
            None,
        )
        if duplicate is not None:
            return duplicate
    except Exception:
        # 向量索引是增强能力，不应该因为暂时不可用就把 L1 主链整体打断。
        pass

    # 向量不可用或没命中时，退回 SQL 相似查找，保证最基本的重复控制仍然存在。
    return await find_similar_memory(
        session,
        session_id=session_id,
        memory_type=item.memory_type,
        content=item.content,
    )


async def _insert_memory_payload(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str,
    item: ExtractedMemoryPayload,
) -> object:
    """把一个已通过过滤和去重的 L1 payload 写入 memories。"""
    source_refs: dict[str, Any] = {"session_id": session_id, "user_id": user_id, **item.source_refs}
    if item.scene_hint:
        # scene_hint 同时写入字段和 source_refs，前者便于 L2 使用，后者便于审计导出回看。
        source_refs["scene_hint"] = item.scene_hint
    return await insert_memory(
        session,
        session_id=session_id,
        user_id=user_id,
        memory_type=item.memory_type,
        content=item.content,
        priority=item.priority,
        source_refs=source_refs,
        scene_hint=item.scene_hint,
        scene_reason=item.scene_reason,
    )


async def _persist_single_memory_payload(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str,
    item: ExtractedMemoryPayload,
    stats: MemoryPersistStats,
) -> None:
    """处理单条 L1 payload：先质量过滤，再近义去重，最后写库。"""
    filter_reason = _payload_filter_reason(item)
    if filter_reason:
        # 明确记录过滤原因，后面 quality_metrics 才能区分“模型没提”和“规则拦下了”。
        _record_persist_skip(stats, filter_reason)
        return

    duplicate = await _find_duplicate_memory_for_payload(
        session,
        session_id=session_id,
        user_id=user_id,
        item=item,
    )
    if duplicate:
        # 近义重复不再写库，但会计入 skip 指标，帮助判断 L1 是“重复多”还是“提取少”。
        _record_persist_skip(stats, "duplicate")
        return

    memory = await _insert_memory_payload(
        session,
        session_id=session_id,
        user_id=user_id,
        item=item,
    )
    stats.inserted_count += 1
    stats.inserted_memory_ids.append(memory.id)


def _build_persist_memory_result(
    *,
    session_id: str,
    user_id: str,
    payloads: list[ExtractedMemoryPayload],
    parsed: list[ExtractedMemoryPayload],
    source_message_count: int,
    status: str,
    stats: MemoryPersistStats,
    source_event_ids: list[int] | None,
    source_turn_ids: list[str] | None,
) -> ExtractResult:
    """把 L1 落库计数整理成 ExtractResult。

    这一步只做结果汇总，不再做过滤、去重或数据库写入。这样主流程可以清楚
    地停在“commit 完成”，质量指标的细节则集中在这里维护。
    """
    # 先把候选级别的长期性和 scene_hint 指标收束出来，再组装最终结果对象。
    score_summary = _long_lived_score_summary([item.long_lived_score for item in parsed])
    scene_hint_summary = _scene_hint_summary(parsed)
    l1_quality_summary = _build_l1_quality_summary(
        raw_candidate_count=len(payloads),
        payload_count=len(payloads),
        deduped_payload_count=len(parsed),
        short_lived_filtered_count=stats.short_lived_filtered_count,
        low_long_lived_score_filtered_count=stats.low_long_lived_score_filtered_count,
        duplicate_skipped_count=stats.duplicate_skipped_count,
        inserted_count=stats.inserted_count,
        skipped_count=stats.skipped_count,
        scene_hint_summary=scene_hint_summary,
        score_summary=score_summary,
    )
    return ExtractResult(
        session_id=session_id,
        user_id=user_id,
        source_message_count=source_message_count,
        extracted_count=len(parsed),
        inserted_count=stats.inserted_count,
        skipped_count=stats.skipped_count,
        status=status,
        inserted_memory_ids=stats.inserted_memory_ids,
        source_event_ids=source_event_ids,
        source_turn_ids=source_turn_ids,
        quality_metrics={
            "source_item_count": source_message_count,
            "payload_count": len(payloads),
            "deduped_payload_count": len(parsed),
            "within_run_dropped_count": max(0, len(payloads) - len(parsed)),
            "short_lived_filtered_count": stats.short_lived_filtered_count,
            "low_long_lived_score_filtered_count": stats.low_long_lived_score_filtered_count,
            "duplicate_skipped_count": stats.duplicate_skipped_count,
            "filter_reason_counts": stats.filter_reason_counts,
            "payload_long_lived_score_summary": score_summary,
            "scene_hint_summary": scene_hint_summary,
            "l1_quality_summary": l1_quality_summary,
            "inserted_count": stats.inserted_count,
            "skipped_count": stats.skipped_count,
        },
    )


async def persist_memory_payloads(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str,
    payloads: list[ExtractedMemoryPayload],
    source_message_count: int,
    status: str = "done",
    source_event_ids: list[int] | None = None,
    source_turn_ids: list[str] | None = None,
) -> ExtractResult:
    """统一执行标准化、长期过滤、去重并落入 memories。"""
    # 先把语言形式归一化，例如补句号、做文本标准化，
    # 避免同一稳定事实因为表述细节不同而增加重复率。
    parsed = [_normalize_payload(item) for item in payloads]
    # 单次提取结果内部先强去重，再做跨库近义判重，减少无意义的数据库查询和插入。
    parsed = _dedupe_payloads(parsed)
    stats = MemoryPersistStats()
    for item in parsed:
        # 每条 payload 独立走过滤/判重/插入流程，但统计统一累计到同一个 stats 对象。
        await _persist_single_memory_payload(
            session,
            session_id=session_id,
            user_id=user_id,
            item=item,
            stats=stats,
        )

    # 只有所有 payload 都处理完后才统一 commit；
    # 这样本次 L1 落库要么整批成功，要么由外层事务决定回滚。
    await session.commit()
    return _build_persist_memory_result(
        session_id=session_id,
        user_id=user_id,
        payloads=payloads,
        parsed=parsed,
        source_message_count=source_message_count,
        status=status,
        stats=stats,
        source_event_ids=source_event_ids,
        source_turn_ids=source_turn_ids,
    )


def _prepare_l1_extraction_sources(events: list[MemoryEvent]) -> tuple[list[ExtractionSourceItem], list[int], list[str]]:
    """把 L0 event 真源转换为 L1 提取视图，并保留 checkpoint 游标。"""
    # items 只保留当前还能投影成提取输入的事件；source_event_ids/source_turn_ids
    # 则保留完整游标，供 pipeline 判断这轮 L1 消费到了哪里。
    items = [item for event in events if (item := event_to_source_item(event)) is not None]
    source_event_ids = [event.id for event in events if getattr(event, "id", None) is not None]
    source_turn_ids = [event.turn_id for event in events if getattr(event, "turn_id", None)]
    return items, source_event_ids, source_turn_ids


def _empty_extract_result(
    *,
    session_id: str,
    user_id: str,
    source_event_ids: list[int],
    source_turn_ids: list[str],
) -> ExtractResult:
    """没有可提取事件时返回稳定结果，避免 worker 把空输入误判为失败。"""
    empty_score_summary = _long_lived_score_summary([])
    empty_scene_hint_summary = _scene_hint_summary([])
    return ExtractResult(
        session_id=session_id,
        user_id=user_id,
        source_message_count=0,
        extracted_count=0,
        inserted_count=0,
        skipped_count=0,
        status="no_messages",
        inserted_memory_ids=[],
        source_event_ids=source_event_ids,
        source_turn_ids=source_turn_ids,
        quality_metrics={
            "source_item_count": 0,
            "raw_candidate_count": 0,
            "cleaned_candidate_count": 0,
            "inserted_count": 0,
            "skipped_count": 0,
            "l1_quality_summary": _build_l1_quality_summary(
                raw_candidate_count=0,
                payload_count=0,
                deduped_payload_count=0,
                short_lived_filtered_count=0,
                low_long_lived_score_filtered_count=0,
                duplicate_skipped_count=0,
                inserted_count=0,
                skipped_count=0,
                scene_hint_summary=empty_scene_hint_summary,
                score_summary=empty_score_summary,
            ),
        },
    )


def _payloads_from_extraction_candidates(
    *,
    candidates: list[ExtractedCandidate],
    items: list[ExtractionSourceItem],
    session_id: str,
    user_id: str,
) -> list[ExtractedMemoryPayload]:
    """把模型候选转换成 memo L1 payload，并补齐 event/source_refs 证据链。"""
    item_by_id = {item.item_id: item for item in items}
    # enrich 之后的 payload 才真正具备 event_id / attachment_id / session_id 等回表能力。
    return [
        _enrich_payload_source_refs(
            candidate_to_memory_payload(candidate),
            item_by_id=item_by_id,
            session_id=session_id,
            user_id=user_id,
        )
        for candidate in candidates
    ]


async def extract_l1_from_events(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str,
    message_limit: int = 10,
) -> ExtractResult:
    """从 event 真源读取最近事件，提取并沉淀为 L1 memories。"""
    events = await get_recent_extractable_events(session, session_id=session_id, limit=message_limit)
    # 先把真源事件投影成提取视图，并记住这轮消费到的 event/turn 游标。
    items, source_event_ids, source_turn_ids = _prepare_l1_extraction_sources(events)
    profile = build_memo_l1_extraction_profile()
    # 先跑候选提取，得到“模型认为值得记住的内容”，这一步还没有真正写库。
    extraction_result = await run_extraction(
        profile,
        items,
        task="extract",
        context={"user_id": user_id, "session_id": session_id},
    )
    if extraction_result.source_item_count == 0:
        # 空输入直接返回 no_messages，避免 worker 把这类自然空跑误判成异常。
        return _empty_extract_result(
            session_id=session_id,
            user_id=user_id,
            source_event_ids=source_event_ids,
            source_turn_ids=source_turn_ids,
        )

    # 把模型候选补成可回表的 source_refs，再进入真正的长期性过滤和持久化流程。
    parsed = _payloads_from_extraction_candidates(
        candidates=extraction_result.candidates,
        items=items,
        session_id=session_id,
        user_id=user_id,
    )
    result = await persist_memory_payloads(
        session,
        session_id=session_id,
        user_id=user_id,
        payloads=parsed,
        source_message_count=extraction_result.source_item_count,
        source_event_ids=source_event_ids,
        source_turn_ids=source_turn_ids,
    )
    # 最终质量指标同时保留“模型阶段”和“落库阶段”的信息，
    # 这样能区分是模型没提到、规则过滤掉了，还是被数据库判重跳过。
    result.quality_metrics = {
        **(extraction_result.quality_metrics or {}),
        **(result.quality_metrics or {}),
        "raw_response_char_count": len(extraction_result.raw_response_text or ""),
    }
    return result


def _parse_memories(raw_text: str) -> list[ExtractedMemoryPayload]:
    """解析模型 JSON，并映射回 memo 内部 payload。"""
    profile = build_memo_l1_extraction_profile()
    candidates = parse_extracted_candidates(raw_text, profile)
    # 这里只负责解析文本结果，不补 source_refs，因为这一步常用于测试或单独调试。
    return [candidate_to_memory_payload(item) for item in candidates]


def _enrich_payload_source_refs(
    payload: ExtractedMemoryPayload,
    *,
    item_by_id: dict[int | str, ExtractionSourceItem],
    session_id: str,
    user_id: str,
) -> ExtractedMemoryPayload:
    """把模型返回的粗 source_refs 补成可审计、可回表的稳定来源链。

    目标是让一条 memory 至少能反查到：
    - 它来自哪些 event
    - 这些 event 是否关联附件
    - 对应 user/session 是什么
    """
    source_refs = dict(payload.source_refs or {})
    message_ids = source_refs.get("message_ids") or []
    event_ids: list[int] = []
    event_public_ids: list[str] = []
    attachment_ids: list[str] = []

    if isinstance(message_ids, list):
        for item_id in message_ids:
            source_item = item_by_id.get(item_id)
            if source_item is None:
                # 模型返回了不存在的 message_id 时直接跳过，避免伪造回源关系。
                continue
            if isinstance(source_item.item_id, int) and source_item.item_id not in event_ids:
                event_ids.append(source_item.item_id)
            metadata = source_item.metadata or {}
            event_id = metadata.get("event_id")
            if isinstance(event_id, str) and event_id and event_id not in event_public_ids:
                event_public_ids.append(event_id)
            for ref in metadata.get("attachment_refs") or []:
                if not isinstance(ref, dict):
                    continue
                attachment_id = ref.get("attachment_id")
                if isinstance(attachment_id, str) and attachment_id and attachment_id not in attachment_ids:
                    attachment_ids.append(attachment_id)

    # 无论模型有没有写全，session/user 级别的基础来源信息都由系统侧补齐。
    source_refs["session_id"] = session_id
    source_refs["user_id"] = user_id
    if event_ids:
        source_refs["event_ids"] = sorted(event_ids)
    if event_public_ids:
        source_refs["event_public_ids"] = event_public_ids
    if attachment_ids:
        source_refs["attachment_ids"] = attachment_ids
    return ExtractedMemoryPayload(
        memory_type=payload.memory_type,
        content=payload.content,
        priority=payload.priority,
        source_refs=source_refs,
        scene_hint=payload.scene_hint,
        scene_reason=payload.scene_reason,
        long_lived_score=payload.long_lived_score,
    )


async def extract_l1_memories_for_session(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str,
    message_limit: int = 10,
) -> ExtractResult:
    """L1 提取正式入口。

    执行步骤：
    1. 读取当前 session 最近的可提取 event。
    2. 将 event 转为内部 source item。
    3. 调 LLM 生成原子记忆候选。
    4. 过滤短期噪声和非法类型。
    5. 去重后写入 memories。
    """
    return await extract_l1_from_events(
        session,
        session_id=session_id,
        user_id=user_id,
        message_limit=message_limit,
    )
