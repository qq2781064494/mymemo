"""OpenAI-compatible 模型输出统一解析器。

这个模块只负责“把不同网关返回的对象形态归一化”，不负责发请求。
业务层拿到模型响应后统一调用这里，避免到处散落
`response.choices[0].message.content` 这种容易因网关差异崩掉的代码。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class NormalizedToolCall:
    """归一化后的工具调用。

    OpenAI-compatible 网关通常返回 tool_calls，但 SDK 对象和 dict 形态会混用；
    这里统一成 demo agent 可直接执行的稳定结构。
    """

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str
    warnings: list[str]


@dataclass(slots=True)
class NormalizedLLMOutput:
    """归一化后的模型输出。

    content 是唯一允许进入用户可见回答、提取、摘要和记忆沉淀的文本。
    reasoning_content 不会进入 content，只会产生 warning，避免把推理过程写进记忆。
    """

    content: str
    tool_calls: list[NormalizedToolCall]
    finish_reason: str | None
    raw_shape: str
    fallback_used: bool
    warnings: list[str]


def get_field(obj: Any, field_name: str, default: Any = None) -> Any:
    """兼容 SDK 对象和 dict 的字段读取。"""

    if isinstance(obj, dict):
        return obj.get(field_name, default)
    return getattr(obj, field_name, default)


def _raw_shape(obj: Any) -> str:
    """生成一个轻量结构名，供 debug 面板解释本轮模型返回形态。"""

    if isinstance(obj, dict):
        return "dict"
    return type(obj).__name__


def _get_choices(response: Any) -> list[Any]:
    """安全读取 choices；不存在时返回空列表。"""

    choices = get_field(response, "choices", []) or []
    return choices if isinstance(choices, list) else []


def _content_part_to_text(part: Any) -> str:
    """把 content list 里的单个 part 转成文本。"""

    if isinstance(part, str):
        return part
    if not isinstance(part, dict):
        return ""
    for field_name in ("text", "content", "output_text"):
        value = part.get(field_name)
        if isinstance(value, str):
            return value
    return ""


def normalize_content_value(value: Any) -> tuple[str, list[str]]:
    """统一解析 message.content / delta.content。

    兼容两种常见形式：
    - str: 直接作为文本
    - list[dict|str]: OpenAI 新版多 part content，合并其中的文本 part
    """

    if isinstance(value, str):
        return value, []
    if isinstance(value, list):
        text = "".join(_content_part_to_text(part) for part in value).strip()
        warnings = [] if text else ["content_list_without_text"]
        return text, warnings
    if value is None:
        return "", []
    return "", [f"unsupported_content_type:{type(value).__name__}"]


def _fallback_text_from_outer(obj: Any) -> tuple[str, list[str]]:
    """少数网关把文本挂在外层字段上，这里做最后兜底。"""

    for field_name in ("output_text", "text", "content"):
        text, warnings = normalize_content_value(get_field(obj, field_name, None))
        if text:
            return text, [f"used_outer_{field_name}", *warnings]
    return "", []


def _normalize_tool_arguments(raw_arguments: Any) -> tuple[dict[str, Any], str, list[str]]:
    """解析工具参数，失败时返回空 dict 并记录 warning。"""

    if isinstance(raw_arguments, dict):
        return raw_arguments, json.dumps(raw_arguments, ensure_ascii=False), []
    if raw_arguments is None:
        return {}, "{}", []
    if not isinstance(raw_arguments, str):
        return {}, json.dumps(raw_arguments, ensure_ascii=False, default=str), [f"unsupported_tool_arguments:{type(raw_arguments).__name__}"]
    if not raw_arguments.strip():
        return {}, raw_arguments, []
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return {}, raw_arguments, ["invalid_tool_arguments_json"]
    if not isinstance(parsed, dict):
        return {}, raw_arguments, ["tool_arguments_not_object"]
    return parsed, raw_arguments, []


def normalize_tool_call(tool_call: Any) -> NormalizedToolCall:
    """把单个 OpenAI-compatible tool_call 归一化。"""

    function = get_field(tool_call, "function", {}) or {}
    name = str(get_field(function, "name", "") or "")
    raw_arguments = get_field(function, "arguments", "{}")
    arguments, raw_arguments_text, warnings = _normalize_tool_arguments(raw_arguments)
    call_id = str(get_field(tool_call, "id", f"tool-call-{name}") or f"tool-call-{name}")
    if not name:
        warnings.append("tool_call_without_name")
    return NormalizedToolCall(
        id=call_id,
        name=name,
        arguments=arguments,
        raw_arguments=raw_arguments_text,
        warnings=warnings,
    )


def normalize_tool_calls(raw_tool_calls: Any) -> list[NormalizedToolCall]:
    """归一化 tool_calls 列表。"""

    if not raw_tool_calls:
        return []
    if not isinstance(raw_tool_calls, list):
        return []
    return [normalize_tool_call(tool_call) for tool_call in raw_tool_calls]


def _message_has_reasoning_only(message: Any) -> bool:
    """判断 message 是否只携带 reasoning 字段。"""

    for field_name in ("reasoning_content", "reasoning", "reasoning_text"):
        value = get_field(message, field_name, None)
        if isinstance(value, str) and value.strip():
            return True
    return False


def normalize_chat_completion(response: Any, *, fallback_used: bool = False) -> NormalizedLLMOutput:
    """解析非流式 chat completion 响应。"""

    warnings: list[str] = []
    choices = _get_choices(response)
    if not choices:
        text, outer_warnings = _fallback_text_from_outer(response)
        warnings.extend(["choices_empty", *outer_warnings])
        return NormalizedLLMOutput(
            content=text.strip(),
            tool_calls=[],
            finish_reason=None,
            raw_shape=_raw_shape(response),
            fallback_used=fallback_used,
            warnings=warnings,
        )

    choice = choices[0]
    message = get_field(choice, "message", None)
    finish_reason = get_field(choice, "finish_reason", None)
    tool_calls: list[NormalizedToolCall] = []
    content = ""

    if message is not None:
        content, content_warnings = normalize_content_value(get_field(message, "content", None))
        warnings.extend(content_warnings)
        tool_calls = normalize_tool_calls(get_field(message, "tool_calls", []))
        for tool_call in tool_calls:
            warnings.extend(tool_call.warnings)
        if not content and _message_has_reasoning_only(message):
            warnings.append("reasoning_content_ignored")

    if not content:
        choice_text, choice_warnings = normalize_content_value(get_field(choice, "text", None))
        if choice_text:
            content = choice_text
            warnings.extend(["used_choice_text", *choice_warnings])

    if not content:
        outer_text, outer_warnings = _fallback_text_from_outer(response)
        if outer_text:
            content = outer_text
            warnings.extend(outer_warnings)

    if not content and not tool_calls:
        warnings.append("empty_content")

    return NormalizedLLMOutput(
        content=content.strip(),
        tool_calls=tool_calls,
        finish_reason=str(finish_reason) if finish_reason is not None else None,
        raw_shape=_raw_shape(response),
        fallback_used=fallback_used,
        warnings=warnings,
    )


def normalize_stream_chunk(chunk: Any) -> NormalizedLLMOutput:
    """解析单个流式 chunk。

    流式输出只抽取可展示 content；如果只有 reasoning 字段，会返回空 content
    并记录 warning，调用方可决定是否展示 warning 或触发非流式 fallback。
    """

    warnings: list[str] = []
    choices = _get_choices(chunk)
    content = ""
    finish_reason: str | None = None
    tool_calls: list[NormalizedToolCall] = []

    if choices:
        choice = choices[0]
        finish_reason_value = get_field(choice, "finish_reason", None)
        finish_reason = str(finish_reason_value) if finish_reason_value is not None else None
        delta = get_field(choice, "delta", None)
        message = get_field(choice, "message", None)
        source = delta if delta is not None else message
        if source is not None:
            content, content_warnings = normalize_content_value(get_field(source, "content", None))
            warnings.extend(content_warnings)
            tool_calls = normalize_tool_calls(get_field(source, "tool_calls", []))
            for tool_call in tool_calls:
                warnings.extend(tool_call.warnings)
            if not content and _message_has_reasoning_only(source):
                warnings.append("reasoning_content_ignored")
    else:
        warnings.append("choices_empty")

    if not content:
        outer_text, outer_warnings = _fallback_text_from_outer(chunk)
        if outer_text:
            content = outer_text
            warnings.extend(outer_warnings)

    return NormalizedLLMOutput(
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        raw_shape=_raw_shape(chunk),
        fallback_used=False,
        warnings=warnings,
    )
