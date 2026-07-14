"""Prompt 构造层：集中维护 L1/L2/L3/Recall 的提示词文本。

本文件只负责把业务对象格式化成模型可读 messages 或上下文块。
它不调用模型、不写数据库、不决定 checkpoint。

这样做是为了让提示词变更集中可查，避免散落在 extract/scenario/persona/recall 里。
"""

from typing import Any

from app.db.models.conversation import Conversation
from app.db.models.memory import Memory
from app.db.models.scenario import Scenario

L2_SCENARIO_SYSTEM_PROMPT = """你要根据结构化长期记忆维护长期场景块。
只返回 JSON 数组，不要输出任何额外说明。
每一项必须包含：
- action: 取值只能是 create、update、merge
- title: 简洁中文标题
- summary: 简洁中文摘要句或短段落
- source_memory_ids: 整数数组
- scenario_type: 取值建议 preference、project_constraint、goal、fact、workflow、general

当 action=update 时，必须包含 scenario_id。
当 action=merge 时，必须包含 merge_scenario_ids，表示要合并的已有场景 id。

只聚合能够构成长期可复用主题的记忆。
不要为一次性任务细节创建场景。
不要逐条重复复述每个 L1 记忆。
每个场景应概括一个长期主题，例如协作风格、项目约束或持续目标。
优先使用 L1 的 scene_hint 做归并，但可以把相似 scene_hint 合并成更稳定的场景。
如果已有场景能承载新记忆，优先 update，不要重复 create。
如果两个已有场景语义高度重叠，使用 merge。
不要输出 markdown。
"""

PERSONA_REFRESH_SYSTEM_PROMPT = """你要根据 L2 场景刷新一份稳定用户画像。
只返回纯中文文本，不要输出任何额外说明。
画像应概括稳定的协作偏好、约束、目标和长期事实。
不要出现“本轮”“这次”“刚刚”等短期措辞。
不要逐字复制场景标题或摘要。
优先输出高层、稳定的画像描述，而不是原始记忆句子的拼接。
不要包含一次性项目步骤或临时任务细节。
不要输出 markdown 标题或多层列表。
L2 场景是主来源；只有 [scenarios] 为空时，才允许使用 [memories] 作为早期兜底。
如果 [scenarios] 已存在，不要直接复述 L1 记忆，也不要把 L1 当成画像主依据。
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

def _format_existing_scenario_lines(existing_scenarios: list[Scenario]) -> list[str]:
    """把已有 L2 场景压成短行，帮助模型优先 update/merge 而不是重复 create。"""
    lines: list[str] = []
    for scenario in existing_scenarios:
        lines.append(
            "[scenario_id={id}] [type={type}] [heat={heat}] [evidence_count={evidence}] {title}: {summary}".format(
                id=scenario.id,
                type=getattr(scenario, "scenario_type", "general") or "general",
                heat=getattr(scenario, "heat", 1) or 1,
                evidence=getattr(scenario, "evidence_count", 0) or 0,
                title=scenario.title,
                summary=scenario.summary,
            )
        )
    return lines


def _group_memories_by_scene_hint(memories: list[Memory]) -> list[tuple[str, list[Memory]]]:
    """按 L1 的 scene_hint 聚类，给 L2 一个稳定的候选场景簇。"""
    grouped_memories: dict[str, list[Memory]] = {}
    for memory in memories:
        scene_hint = (getattr(memory, "scene_hint", None) or "未分组").strip() or "未分组"
        grouped_memories.setdefault(scene_hint, []).append(memory)

    # 返回前按“簇大小 -> 最高 priority -> scene_hint 名称”排序，
    # 让模型先看到更稳定、更重要的候选主题。
    return sorted(
        grouped_memories.items(),
        key=lambda item: (
            len(item[1]),
            max((getattr(memory, "priority", 0) or 0) for memory in item[1]),
            item[0],
        ),
        reverse=True,
    )


def _format_scene_hint_group_lines(sorted_groups: list[tuple[str, list[Memory]]]) -> list[str]:
    """输出 scene_hint 到 memory_ids 的映射，便于模型看见 L1 的主题簇。"""
    lines: list[str] = []
    for scene_hint, group_memories in sorted_groups:
        memory_ids = [memory.id for memory in group_memories]
        lines.append(f"[scene_hint={scene_hint}] [memory_ids={memory_ids}]")
    return lines


def _format_scene_workspace_lines(scene_workspace: dict[str, Any]) -> list[str]:
    """把场景 Markdown 投影和治理建议放入 prompt，约束 L2 不盲目膨胀。"""
    lines: list[str] = []
    scene_index = scene_workspace.get("scene_index")
    if scene_index:
        lines.append("[scene_index]")
        lines.append(str(scene_index))
        if isinstance(scene_index, dict):
            governance = scene_index.get("governance") or {}
            if isinstance(governance, dict):
                recommended_merge_groups = governance.get("recommended_merge_groups") or []
                if recommended_merge_groups:
                    lines.append("[recommended_merge_groups]")
                    lines.append(str(recommended_merge_groups))

    for block in scene_workspace.get("scenario_blocks", []) or []:
        if not isinstance(block, dict):
            continue
        lines.append(
            "[scene_block path={path} scenario_id={scenario_id} title={title}]\n{preview}".format(
                path=block.get("relative_path") or block.get("path") or "",
                scenario_id=block.get("scenario_id") or "",
                title=block.get("title") or block.get("name") or "",
                preview=block.get("preview") or "",
            )
        )
    return lines


def _format_l2_memory_lines(sorted_groups: list[tuple[str, list[Memory]]]) -> list[str]:
    """按场景簇顺序输出 L1 原子记忆，避免 prompt 重新退化成无序平铺。"""
    lines: list[str] = []
    ordered_memories = [memory for _, group_memories in sorted_groups for memory in group_memories]
    for memory in ordered_memories:
        scene_hint = getattr(memory, "scene_hint", None) or ""
        lines.append(
            f"[memory_id={memory.id}] [type={memory.memory_type}] [priority={memory.priority}] [scene_hint={scene_hint}] {memory.content}"
        )
    return lines


def _build_l2_user_prompt(
    *,
    user_id: str,
    session_id: str | None,
    max_scene_blocks: int,
    scenario_lines: list[str],
    workspace_lines: list[str],
    scene_group_lines: list[str],
    memory_lines: list[str],
) -> str:
    """拼装 L2 prompt 的用户消息；这里集中保留场景演化规则。"""
    return (
        f"user_id={user_id}\n"
        f"session_id={session_id or ''}\n"
        f"max_scene_blocks={max_scene_blocks}\n"
        "下面是已有场景和新近结构化长期记忆。\n"
        "请维护场景块：能更新就 update，高度重复就 merge，确实没有承载对象才 create。\n"
        "如果已有场景数量接近或达到 max_scene_blocks，必须优先 update/merge，避免继续膨胀。\n\n"
        "如果 [recommended_merge_groups] 非空，必须优先输出 action=merge，并把 primary_scenario_id 与 absorb_scenario_ids 放入 merge_scenario_ids。\n\n"
        "[existing_scenarios]\n"
        f"{chr(10).join(scenario_lines) if scenario_lines else '(无)'}\n\n"
        "[scene_workspace]\n"
        f"{chr(10).join(workspace_lines) if workspace_lines else '(无)'}\n\n"
        "[scene_hint_groups]\n"
        f"{chr(10).join(scene_group_lines) if scene_group_lines else '(无)'}\n\n"
        "[memories]\n"
        f"{chr(10).join(memory_lines)}"
    )


def build_l2_scenario_messages(
    user_id: str,
    session_id: str | None,
    memories: list[Memory],
    existing_scenarios: list[Scenario] | None = None,
    max_scene_blocks: int = 15,
    scene_workspace: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """把 L1 记忆和已有 L2 场景整理成场景演化提示词。"""
    existing_scenarios = existing_scenarios or []
    scene_workspace = scene_workspace or {}
    # 先把 L1 按 scene_hint 聚成簇，让模型先看到“天然同主题”的记忆集合，
    # 减少 prompt 因为输入无序而重复 create 场景的概率。
    sorted_groups = _group_memories_by_scene_hint(memories)
    # user prompt 同时放已有场景、工作区投影和新记忆簇，
    # 这样模型更容易做 update/merge，而不是只盯着最新几条 memory。
    user_prompt = _build_l2_user_prompt(
        user_id=user_id,
        session_id=session_id,
        max_scene_blocks=max_scene_blocks,
        scenario_lines=_format_existing_scenario_lines(existing_scenarios),
        workspace_lines=_format_scene_workspace_lines(scene_workspace),
        scene_group_lines=_format_scene_hint_group_lines(sorted_groups),
        memory_lines=_format_l2_memory_lines(sorted_groups),
    )
    return [
        {"role": "system", "content": L2_SCENARIO_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_persona_refresh_messages(
    user_id: str,
    scenarios: list[Scenario],
    memories: list[Memory],
    scene_workspace: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """把 L2 场景整理成 persona 刷新提示词；L1 仅在没有 L2 时兜底。

    TencentDB-Agent-Memory 的 persona 更像从 scene_blocks 工作区提炼，
    不是直接从数据库摘要或 L1 原句拼接。`scene_workspace` 是 MySQL
    场景的白盒投影镜像，只辅助模型理解 L2 演化状态，不作为新真源。
    """
    scene_workspace = scene_workspace or {}
    # persona prompt 明确保留两层来源，但语义上要求“L2 主、L1 辅”，
    # 避免模型把零散 L1 原句直接拼成画像。
    scenario_lines = [f"[scenario_id={scenario.id}] [title={scenario.title}] {scenario.summary}" for scenario in scenarios]
    memory_lines = [f"[memory_id={memory.id}] [type={memory.memory_type}] {memory.content}" for memory in memories]
    workspace_lines: list[str] = []
    scene_index = scene_workspace.get("scene_index")
    if scene_index:
        workspace_lines.append("[scene_index]")
        workspace_lines.append(str(scene_index))
    for block in scene_workspace.get("scenario_blocks", []) or []:
        if not isinstance(block, dict):
            continue
        workspace_lines.append(
            "[scene_block path={path} scenario_id={scenario_id}]\n{preview}".format(
                path=block.get("relative_path") or block.get("path") or "",
                scenario_id=block.get("scenario_id") or "",
                preview=block.get("preview") or "",
            )
        )
    # 最终 prompt 里同时给 scene_index 和 scene_block 预览，是为了让 L3 看见
    # “场景是如何组织和演化的”，而不是只拿几段 summary 生拼画像。
    user_prompt = (
        f"user_id={user_id}\n"
        "请根据下面的 L2 场景刷新一份稳定用户画像。\n"
        "L2 场景是主来源；只有 [scenarios] 为空时，才使用 [memories] 兜底。\n"
        "如果 [scenarios] 非空，即使 [memories] 里有内容，也只能把它当作证据背景，不能作为画像主依据。\n"
        "如果 [scene_workspace] 非空，优先参考 scene_blocks 的演化状态和证据导航，再提炼稳定画像。\n\n"
        "[scenarios]\n"
        f"{chr(10).join(scenario_lines) if scenario_lines else '(无)'}\n\n"
        "[scene_workspace]\n"
        f"{chr(10).join(workspace_lines) if workspace_lines else '(无)'}\n\n"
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
        # finalize 阶段不是再看原始分块，而是把已有滚动摘要压成最终版，
        # 让后续 recall/extract 面对的是一份稳定摘要而不是越来越长的累计文本。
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
        # 增量阶段按 chunk 滚动摘要，目的是把超长正文拆成更稳的多轮摘要流程，
        # 而不是一次把整段长文本塞给模型。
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
        # memory_context 只放最终 L1 表达，不展开 source_refs，把证据留给 drill-down 和 trace。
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
            # 没有有效 summary_text 的命中不注入，避免空行污染上下文预算。
            continue
        lines.append(f"- {summary_text}")
    return "\n".join(lines)


def build_memory_tools_guide() -> str:
    """生成给宿主模型看的记忆工具指南。

    这里借鉴 TencentDB-Agent-Memory 的“先注入高层结构，必要时再下钻”的思路：
    memo 不接管 agent 的工具调度，只在最终上下文里告诉模型有哪些可用的
    查询入口。真正是否把这些函数包装成 LangGraph tool，由宿主 agent 决定。
    """

    return "\n".join(
        [
            "[记忆工具使用指南]",
            "- 已注入的 persona / scenario / memory 足够回答时，直接回答，不要重复查询。",
            "- 需要更多长期偏好、目标或约束时，调用 memo_memory_search(query)。",
            "- 需要核对用户原话、附件关联或历史证据时，调用 memo_conversation_search(query)。",
            "- 需要解释本轮为什么这样召回时，调用 memo_trace_search() 查看最近 recall trace。",
            "- 工具结果只作为证据补充；最终回答仍应优先使用已注入的高层记忆。"
        ]
    )


def build_model_input(
    user_input: str,
    *,
    persona_context: str,
    scenario_context: str,
    memory_context: str,
    summary_context: str = "",
    task_context: str = "",
    conversation_context: str = "",
    include_memory_tools_guide: bool = False,
) -> str:
    """按固定层次拼接最终给模型的输入。"""
    # 拼接顺序固定为“稳定高层 -> 事实补充 -> 短期任务 -> 原话证据”。
    # 这样模型先看到 persona/scenario 约束，再看到 memory/summary/raw 细节。
    parts = [
        part
        for part in [
            persona_context.strip(),
            scenario_context.strip(),
            memory_context.strip(),
            summary_context.strip(),
            task_context.strip(),
            conversation_context.strip(),
        ]
        if part
    ]
    if include_memory_tools_guide:
        # 工具指南只在宿主显式要求时追加，避免每次都把工具说明压进最小 prompt。
        parts.append(build_memory_tools_guide())
    parts.append(f"[当前用户输入]\n{user_input}")
    return "\n\n".join(parts)
