"""记忆注入文本格式测试。"""

from types import SimpleNamespace

from app.memo.prompting import build_memory_context
from app.memo.prompting import build_model_input
from app.memo.prompting import build_persona_context
from app.memo.prompting import build_scenario_context
from app.memo.prompting import inject_memory_context


def test_build_memory_context_returns_empty_when_no_memory():
    """无召回结果时不应该生成空标题块。"""
    assert build_memory_context([]) == ""


def test_build_memory_context_formats_fixed_block():
    """有召回结果时应输出稳定的固定文本块。"""
    memories = [
        SimpleNamespace(content="用户偏好先做本地模块。"),
        SimpleNamespace(content="项目保留 MySQL 和 Redis。"),
    ]
    context = build_memory_context(memories)
    assert context.startswith("[相关长期记忆]")
    assert "- 用户偏好先做本地模块。" in context
    assert "- 项目保留 MySQL 和 Redis。" in context


def test_build_memory_context_limits_items_to_three():
    """注入层默认最多保留 3 条 L1，避免重复堆叠。"""
    memories = [
        SimpleNamespace(content="1"),
        SimpleNamespace(content="2"),
        SimpleNamespace(content="3"),
        SimpleNamespace(content="4"),
    ]
    context = build_memory_context(memories)
    assert "- 1" in context
    assert "- 2" in context
    assert "- 3" in context
    assert "- 4" not in context


def test_inject_memory_context_keeps_raw_input_when_empty():
    """没有记忆块时应直接返回原始输入。"""
    assert inject_memory_context("你好", "") == "你好"


def test_inject_memory_context_formats_user_input_section():
    """注入后应包含固定标题和当前用户输入分区。"""
    result = inject_memory_context("测试输入", "[相关长期记忆]\n- 用户喜欢中文注释。")
    assert "[相关长期记忆]" in result
    assert "[当前用户输入]" in result
    assert result.endswith("测试输入")


def test_build_model_input_contains_layered_sections():
    """最终模型输入应按 persona、scenario、memory、user_input 顺序拼接。"""
    result = build_model_input(
        "请总结我的偏好",
        persona_context=build_persona_context("偏好中文注释。"),
        scenario_context=build_scenario_context([SimpleNamespace(title="协作风格", summary="偏好简洁说明。")]),
        memory_context=build_memory_context([SimpleNamespace(content="项目保留 MySQL 和 Redis。")]),
    )
    assert "[稳定用户画像]" in result
    assert "[相关场景]" in result
    assert "[相关长期记忆]" in result
    assert result.endswith("请总结我的偏好")
