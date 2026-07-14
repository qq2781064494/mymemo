"""长文本摘要子系统：异步用专用模型对超长事件做滚动摘要。

本文件属于 L0 派生表示层：
- 输入是真源事件 `memory_events.content_text`
- 输出是辅助字段 `summary_text`
- 摘要会参与 recall 和调试展示，但永远不替代原始事件真源

不负责：
- 判断长期记忆
- 写入 L1/L2/L3
- 直接修改用户原文
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.integrations.llm import get_text_model_client
from app.integrations.llm import get_text_model_config
from app.integrations.llm_output import normalize_chat_completion
from app.memo.prompting import build_long_text_summary_messages
from app.memo.storage import get_memory_event_by_id
from app.memo.storage import update_memory_event_summary


# 默认兜底只在模型没有暴露上下文限制时使用。
LONG_TEXT_SUMMARY_FALLBACK_CONTEXT_WINDOW = 8192
LONG_TEXT_SUMMARY_FALLBACK_OUTPUT_WINDOW = 1024


def _summary_tuning() -> tuple[float, float, int, int, float]:
    """读取长文本摘要预算估算参数。

    模型上下文上限仍来自文本模型路由；这里的参数只控制“最多用多少上下文、
    token 大概折算多少字符、上一轮摘要携带多少”等估算策略。
    """
    settings = get_settings()
    context_utilization = min(0.95, max(0.1, float(getattr(settings, "LONG_TEXT_SUMMARY_CONTEXT_UTILIZATION", 0.55))))
    chars_per_token = max(0.5, float(getattr(settings, "LONG_TEXT_SUMMARY_CHARS_PER_TOKEN", 1.2)))
    min_input_chars = max(800, int(getattr(settings, "LONG_TEXT_SUMMARY_MIN_INPUT_CHARS", 2000)))
    min_carry_chars = max(200, int(getattr(settings, "LONG_TEXT_SUMMARY_MIN_CARRY_CHARS", 500)))
    max_carry_ratio = min(0.6, max(0.05, float(getattr(settings, "LONG_TEXT_SUMMARY_MAX_CARRY_RATIO", 0.3))))
    return context_utilization, chars_per_token, min_input_chars, min_carry_chars, max_carry_ratio


def _resolve_summary_budgets(context_window: int, output_window: int) -> tuple[int, int, int]:
    """根据模型上下文上限动态估算滚动摘要窗口。

    这里不能把 token 上限直接当字符上限，所以采用保守折算：
    - 先扣除输出区
    - 再乘安全使用率
    - 最后按 token->char 的保守系数换成字符预算
    """
    safe_context_window = context_window or LONG_TEXT_SUMMARY_FALLBACK_CONTEXT_WINDOW
    safe_output_window = output_window or LONG_TEXT_SUMMARY_FALLBACK_OUTPUT_WINDOW
    context_utilization, chars_per_token, min_input_chars, min_carry_chars, max_carry_ratio = _summary_tuning()
    usable_tokens = max(1024, int((safe_context_window - safe_output_window) * context_utilization))
    max_input_chars = max(min_input_chars, int(usable_tokens * chars_per_token))
    carry_chars = max(
        min_carry_chars,
        int(max_input_chars * max_carry_ratio),
    )
    carry_chars = min(carry_chars, max_input_chars - 800)
    raw_chars = max(800, max_input_chars - carry_chars)
    return max_input_chars, carry_chars, raw_chars


def get_long_text_summary_budget_snapshot() -> dict[str, int | float | str]:
    """返回当前长文本摘要路由的实际预算，供 Demo 和调试面板展示。"""
    model_config = get_text_model_config("long_text_summary")
    context_utilization, chars_per_token, min_input_chars, min_carry_chars, max_carry_ratio = _summary_tuning()
    max_input_chars, carry_chars, raw_chars = _resolve_summary_budgets(
        model_config.context_window,
        model_config.output_window,
    )
    return {
        "model": model_config.model,
        "provider": model_config.provider,
        "context_window": model_config.context_window or LONG_TEXT_SUMMARY_FALLBACK_CONTEXT_WINDOW,
        "output_window": model_config.output_window or LONG_TEXT_SUMMARY_FALLBACK_OUTPUT_WINDOW,
        "max_input_chars": max_input_chars,
        "carry_chars": carry_chars,
        "raw_chunk_chars": raw_chars,
        "chars_per_token": chars_per_token,
        "context_utilization": context_utilization,
        "min_input_chars": min_input_chars,
        "min_carry_chars": min_carry_chars,
        "max_carry_ratio": max_carry_ratio,
    }


def _split_text(text: str, size: int) -> list[str]:
    """按固定窗口切分长文本，供滚动摘要逐段处理。"""
    normalized = text.strip()
    if not normalized:
        return []
    return [normalized[start : start + size] for start in range(0, len(normalized), size)]


def _carry_summary(summary_text: str) -> str:
    """只把上一版摘要的尾部保留到下一轮，控制输入预算稳定。"""
    _, carry_chars, _ = _resolve_summary_budgets(0, 0)
    summary_text = summary_text.strip()
    if len(summary_text) <= carry_chars:
        return summary_text
    return summary_text[-carry_chars:]


async def summarize_event_by_id(
    session: AsyncSession,
    *,
    event_id: int,
) -> dict[str, str | int]:
    """按事件主键生成一条长文本语义摘要并写回数据库。"""
    # 先读取事件真源；找不到事件时直接返回，避免后续模型调用浪费资源。
    event = await get_memory_event_by_id(session, event_id)
    if event is None:
        return {"status": "missing", "event_id": event_id}

    # 某些事件在前置规则里已经被标记为“不需要摘要”，这里尊重该决策。
    if event.summary_status == "not_needed":
        return {"status": "not_needed", "event_id": event_id}

    source_text = (event.content_text or "").strip()
    if not source_text:
        # 空文本无法生成稳定摘要，明确写成 failed 方便后续排查脏数据来源。
        await update_memory_event_summary(session, event, summary_status="failed", summary_text=None, summary_model=None)
        return {"status": "failed", "event_id": event_id}

    # 按模型上下文动态拆块，避免一次性把超长文本塞进窗口导致截断或报错。
    client = get_text_model_client("long_text_summary")
    model_config = get_text_model_config("long_text_summary")
    _, carry_chars, raw_chars = _resolve_summary_budgets(
        model_config.context_window,
        model_config.output_window,
    )
    chunks = _split_text(source_text, raw_chars)
    rolling_summary = ""
    summary_rounds = 0

    for chunk_index, chunk in enumerate(chunks):
        # 每轮只携带上一轮摘要尾部，让模型既保留上下文连续性，又不挤占太多预算。
        response = await client.chat.completions.create(
            model=model_config.model,
            temperature=0,
            messages=build_long_text_summary_messages(
                event_type=event.event_type,
                source=event.source,
                actor=event.actor,
                content_text=chunk,
                content_json=event.content_json or {},
                existing_summary=(rolling_summary[-carry_chars:] if rolling_summary else None),
                chunk_index=chunk_index,
                total_chunks=len(chunks),
            ),
        )
        # 摘要模型可能来自本地 MLX 或代理网关，统一用 normalizer 读取可见正文。
        rolling_summary = normalize_chat_completion(response).content.strip()
        summary_rounds += 1

    summary_text = rolling_summary
    if len(chunks) > 1 and rolling_summary:
        # 多块摘要结束后再做一次收束，把滚动中间态整理成更适合存档和 recall 的最终版本。
        response = await client.chat.completions.create(
            model=model_config.model,
            temperature=0,
            messages=build_long_text_summary_messages(
                event_type=event.event_type,
                source=event.source,
                actor=event.actor,
                content_text="",
                content_json=event.content_json or {},
                existing_summary=rolling_summary,
                finalize=True,
            ),
        )
        summary_text = normalize_chat_completion(response).content.strip()
        summary_rounds += 1

    # 摘要文本和所用模型一并落库，便于后续定位质量问题和模型迁移影响。
    await update_memory_event_summary(
        session,
        event,
        summary_status="done" if summary_text else "failed",
        summary_text=summary_text or None,
        summary_model=model_config.model,
    )
    return {
        "status": "done" if summary_text else "failed",
        "event_id": event_id,
        "summary_model": model_config.model,
        "summary_rounds": summary_rounds,
    }
