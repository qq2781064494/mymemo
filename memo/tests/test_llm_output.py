"""LLM 输出归一化测试：覆盖常见 OpenAI-compatible 网关差异。"""

from types import SimpleNamespace

from app.integrations.llm_output import normalize_chat_completion
from app.integrations.llm_output import normalize_stream_chunk


def test_normalize_chat_completion_reads_string_content():
    """标准 message.content 字符串应被稳定解析。"""

    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="你好"))])

    normalized = normalize_chat_completion(response)

    assert normalized.content == "你好"
    assert normalized.tool_calls == []
    assert "empty_content" not in normalized.warnings


def test_normalize_chat_completion_merges_content_list():
    """新版多 part content 应合并其中的文本 part。"""

    response = {
        "choices": [
            {
                "message": {
                    "content": [
                        {"type": "text", "text": "第一段"},
                        {"type": "text", "text": "第二段"},
                    ]
                }
            }
        ]
    }

    normalized = normalize_chat_completion(response)

    assert normalized.content == "第一段第二段"


def test_normalize_chat_completion_handles_empty_choices_with_outer_text():
    """choices 为空时不应 IndexError，可尝试读取外层兼容文本。"""

    normalized = normalize_chat_completion({"choices": [], "output_text": "外层文本"})

    assert normalized.content == "外层文本"
    assert "choices_empty" in normalized.warnings
    assert "used_outer_output_text" in normalized.warnings


def test_normalize_chat_completion_ignores_reasoning_content():
    """reasoning_content 不应作为用户可见正文进入记忆。"""

    response = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "reasoning_content": "这里是内部推理",
                }
            }
        ]
    }

    normalized = normalize_chat_completion(response)

    assert normalized.content == ""
    assert "reasoning_content_ignored" in normalized.warnings


def test_normalize_stream_chunk_reads_dict_delta_content():
    """流式 chunk 是 dict 时也应能读取 delta.content。"""

    chunk = {"choices": [{"delta": {"content": "流式"}}]}

    normalized = normalize_stream_chunk(chunk)

    assert normalized.content == "流式"


def test_normalize_stream_chunk_ignores_reasoning_only_delta():
    """流式 delta 只有 reasoning 字段时不展示，并给出 warning。"""

    chunk = {"choices": [{"delta": {"reasoning_content": "内部推理"}}]}

    normalized = normalize_stream_chunk(chunk)

    assert normalized.content == ""
    assert "reasoning_content_ignored" in normalized.warnings


def test_normalize_tool_calls_accepts_dict_arguments():
    """工具参数为 dict 时应原样保留。"""

    response = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "function": {
                                "name": "memo_memory_search",
                                "arguments": {"query": "中文注释"},
                            },
                        }
                    ],
                }
            }
        ]
    }

    normalized = normalize_chat_completion(response)

    assert normalized.tool_calls[0].id == "call-1"
    assert normalized.tool_calls[0].name == "memo_memory_search"
    assert normalized.tool_calls[0].arguments == {"query": "中文注释"}


def test_normalize_tool_calls_warns_on_invalid_json_arguments():
    """工具参数是非法 JSON 时不抛错，返回空参数并记录 warning。"""

    response = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "function": {
                                "name": "memo_memory_search",
                                "arguments": "{bad-json",
                            },
                        }
                    ]
                }
            }
        ]
    }

    normalized = normalize_chat_completion(response)

    assert normalized.tool_calls[0].arguments == {}
    assert "invalid_tool_arguments_json" in normalized.warnings
