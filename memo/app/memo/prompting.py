"""提取与注入提示词构造器。"""

from typing import Any

from app.db.models.conversation import Conversation
from app.db.models.memory import Memory
from app.db.models.scenario import Scenario
from app.extraction.prompting import build_extraction_messages
from app.extraction.types import ExtractionSourceItem
from app.memo.extraction_adapter import build_memo_l1_extraction_profile


L1_EXTRACTION_SYSTEM_PROMPT = """你要从一段对话中提取可长期复用的记忆。
只返回 JSON 数组，不要输出任何额外说明。
每一项必须包含：
- memory_type: 取值只能是 preference、fact、constraint、goal
- content: 简洁中文句子
- priority: 1 到 100 的整数
- source_refs: 包含 session_id 和 message_ids 的对象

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

`content` 的规则：
- 使用简洁的中文陈述句
- 一条记忆只表达一个稳定事实
- 不要把许多无关事实混成一个大总结
- 避免使用“这次”“刚刚”“当前这轮”“本轮提到”这类短期措辞
- 优先做稳定抽象，不要机械照抄原话
- 如果两条候选记忆高度相似，保留信息更完整的那条

不要输出 markdown。
"""

L2_SCENARIO_SYSTEM_PROMPT = """你要根据结构化长期记忆生成长期场景。
只返回 JSON 数组，不要输出任何额外说明。
每一项必须包含：
- title: 简洁中文标题
- summary: 简洁中文摘要句或短段落
- source_memory_ids: 整数数组

只聚合能够构成长期可复用主题的记忆。
不要为一次性任务细节创建场景。
不要逐条重复复述每个 L1 记忆。
每个场景应概括一个长期主题，例如协作风格、项目约束或持续目标。
不要输出 markdown。
"""

PERSONA_REFRESH_SYSTEM_PROMPT = """你要根据场景和记忆刷新一份稳定用户画像。
只返回纯中文文本，不要输出任何额外说明。
画像应概括稳定的协作偏好、约束、目标和长期事实。
不要出现“本轮”“这次”“刚刚”等短期措辞。
不要逐字复制场景标题或摘要。
优先输出高层、稳定的画像描述，而不是原始记忆句子的拼接。
不要包含一次性项目步骤或临时任务细节。
不要输出 markdown 标题或多层列表。
"""

LONG_TEXT_SUMMARY_SYSTEM_PROMPT = """你要对一段较长的事件正文做中文摘要。
只返回纯文本摘要，不要输出 JSON，不要输出 markdown 表格。
摘要要求：
- 简洁
- 保真
- 保留关键事实、约束、偏好、错误结论、工具结果要点
- 不扩写，不猜测，不补充原文没有的信息
- 尽量适合后续 recall、debug、extract 阅读
"""

LONG_TEXT_SUMMARY_ROLLING_HINT = """当前任务采用滚动摘要。
如果已经给了上一轮摘要，你要在保留旧信息的前提下，吸收这批新增正文，输出一份新的、更完整但仍然简洁的摘要。
不要丢失之前已经确认的重要事实。"""


def build_l1_extraction_messages(session_id: str, user_id: str, messages: list[Conversation | Any]) -> list[dict[str, str]]:
    """兼容旧入口：内部转调通用 extraction prompt 构造器。"""
    items: list[ExtractionSourceItem] = []
    for message in messages:
        role = str(getattr(message, "role", "assistant") or "assistant")
        source_type = "user_message" if role == "user" else "assistant_message"
        items.append(
            ExtractionSourceItem(
                item_id=getattr(message, "id"),
                source_type=source_type,  # type: ignore[arg-type]
                role=role,
                content=str(getattr(message, "content", "") or ""),
                summary_text=(str(getattr(message, "summary_text", "") or "").strip() or None),
            )
        )
    return build_extraction_messages(
        profile=build_memo_l1_extraction_profile(),
        items=items,
        context={"user_id": user_id, "session_id": session_id},
    )


def build_l2_scenario_messages(
    user_id: str,
    session_id: str | None,
    memories: list[Memory],
) -> list[dict[str, str]]:
    """把若干条 L1 记忆整理成 L2 场景聚合提示词。"""
    memory_lines: list[str] = []
    for memory in memories:
        memory_lines.append(
            f"[memory_id={memory.id}] [type={memory.memory_type}] [priority={memory.priority}] {memory.content}"
        )

    user_prompt = (
        f"user_id={user_id}\n"
        f"session_id={session_id or ''}\n"
        "下面是结构化的长期记忆。\n"
        "请把它们归并成可复用的长期场景，并以 JSON 数组返回。\n\n"
        f"{chr(10).join(memory_lines)}"
    )
    return [
        {"role": "system", "content": L2_SCENARIO_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_persona_refresh_messages(
    user_id: str,
    scenarios: list[Scenario],
    memories: list[Memory],
) -> list[dict[str, str]]:
    """把 L2 场景和高优先级 L1 记忆整理成 persona 刷新提示词。"""
    scenario_lines = [f"[scenario_id={scenario.id}] [title={scenario.title}] {scenario.summary}" for scenario in scenarios]
    memory_lines = [f"[memory_id={memory.id}] [type={memory.memory_type}] {memory.content}" for memory in memories]
    user_prompt = (
        f"user_id={user_id}\n"
        "请根据下面的场景和记忆刷新一份稳定用户画像。\n\n"
        "[scenarios]\n"
        f"{chr(10).join(scenario_lines) if scenario_lines else '(无)'}\n\n"
        "[memories]\n"
        f"{chr(10).join(memory_lines) if memory_lines else '(无)'}"
    )
    return [
        {"role": "system", "content": PERSONA_REFRESH_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_long_text_summary_messages(
    *,
    event_type: str,
    source: str,
    actor: str,
    content_text: str,
    content_json: dict[str, Any],
    existing_summary: str | None = None,
    chunk_index: int | None = None,
    total_chunks: int | None = None,
    finalize: bool = False,
) -> list[dict[str, str]]:
    """构造长文本摘要专用 prompt。"""
    if finalize:
        user_prompt = (
            f"event_type={event_type}\n"
            f"source={source}\n"
            f"actor={actor}\n"
            "下面是一份已经滚动生成的阶段摘要，请压缩成最终版摘要。\n"
            "要求继续保真、简洁，不要新增原文中没有的信息。\n\n"
            "[rolling_summary]\n"
            f"{existing_summary or content_text}\n\n"
            "[content_json]\n"
            f"{content_json if content_json else '{}'}"
        )
    else:
        user_prompt = (
            f"event_type={event_type}\n"
            f"source={source}\n"
            f"actor={actor}\n"
            f"chunk_index={chunk_index if chunk_index is not None else 0}\n"
            f"total_chunks={total_chunks if total_chunks is not None else 1}\n"
            f"{LONG_TEXT_SUMMARY_ROLLING_HINT}\n\n"
            f"[existing_summary]\n{existing_summary or '(无)'}\n\n"
            "[content_text]\n"
            f"{content_text}\n\n"
            "[content_json]\n"
            f"{content_json if content_json else '{}'}"
        )
    return [
        {"role": "system", "content": LONG_TEXT_SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_memory_context(memories: list[Memory], max_items: int = 3) -> str:
    """把召回记忆稳定格式化成可直接注入模型上下文的文本块。"""
    if not memories:
        return ""

    lines = ["[相关长期记忆]"]
    for memory in memories[:max_items]:
        lines.append(f"- {memory.content}")
    return "\n".join(lines)


def build_persona_context(persona_content: str) -> str:
    """把 persona 文本格式化成稳定用户画像块。"""
    if not persona_content.strip():
        return ""
    return f"[稳定用户画像]\n{persona_content.strip()}"


def build_scenario_context(scenarios: list[Scenario], max_items: int = 3) -> str:
    """把 L2 场景整理成稳定可注入的场景块。"""
    if not scenarios:
        return ""

    lines = ["[相关场景]"]
    for scenario in scenarios[:max_items]:
        lines.append(f"- {scenario.title}: {scenario.summary}")
    return "\n".join(lines)


def build_stable_context(persona_context: str, scenario_context: str) -> str:
    """把 persona 与场景块拼成稳定上下文。"""
    parts = [part for part in [persona_context.strip(), scenario_context.strip()] if part]
    return "\n\n".join(parts)


def build_conversation_context(conversations: list[Conversation], max_items: int = 4) -> str:
    """把命中的原始对话片段整理成注入块，保留最小必要事实。"""
    if not conversations:
        return ""

    lines = ["[相关原始对话片段]"]
    for conversation in conversations[:max_items]:
        role_label = "用户" if conversation.role == "user" else "助手"
        lines.append(f"- {role_label}: {conversation.content}")
    return "\n".join(lines)


def build_summary_context(summary_items: list[Any], max_items: int = 3) -> str:
    """把长文本摘要命中整理成摘要优先的注入块。"""
    if not summary_items:
        return ""

    lines = ["[相关长文本摘要]"]
    for item in summary_items[:max_items]:
        summary_text = str(getattr(item, "summary_text", "") or "").strip()
        if not summary_text:
            continue
        lines.append(f"- {summary_text}")
    return "\n".join(lines)


def build_model_input(
    user_input: str,
    *,
    persona_context: str,
    scenario_context: str,
    memory_context: str,
    summary_context: str = "",
    conversation_context: str = "",
) -> str:
    """按固定层次拼接最终给模型的输入。"""
    parts = [
        part
        for part in [
            persona_context.strip(),
            scenario_context.strip(),
            memory_context.strip(),
            summary_context.strip(),
            conversation_context.strip(),
        ]
        if part
    ]
    parts.append(f"[当前用户输入]\n{user_input}")
    return "\n\n".join(parts)


def inject_memory_context(user_input: str, memory_context: str) -> str:
    """兼容旧接口：仅用记忆块拼接当前输入。"""
    if not memory_context.strip():
        return user_input
    return build_model_input(
        user_input,
        persona_context="",
        scenario_context="",
        memory_context=memory_context,
        conversation_context="",
    )


def build_extraction_messages(session_id: str, messages: list[Conversation]) -> list[dict[str, str]]:
    """兼容旧接口：没有 user_id 时默认回退为 session_id。"""
    return build_l1_extraction_messages(session_id=session_id, user_id=session_id, messages=messages)
