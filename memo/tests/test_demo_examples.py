"""demo 样例数据测试。"""

from app.memo.sanitize import MAX_CONTENT_TEXT_LENGTH
from demo.examples import LONG_TEXT_SUMMARY_PROMPT
from demo.examples import MULTI_TURN_EXAMPLES
from demo.examples import SINGLE_TURN_EXAMPLES


def test_single_turn_examples_are_not_empty():
    """单轮样例至少要有标签和 prompt。"""
    assert SINGLE_TURN_EXAMPLES
    for item in SINGLE_TURN_EXAMPLES:
        assert item["label"]
        assert item["prompt"]


def test_multi_turn_examples_cover_multiple_turns():
    """多轮样例至少应包含 3 轮以上对话。"""
    assert MULTI_TURN_EXAMPLES
    for item in MULTI_TURN_EXAMPLES:
        assert item["label"]
        assert len(item["turns"]) >= 3


def test_long_text_summary_example_exceeds_clip_threshold():
    """长文本摘要测试样例应稳定超过裁剪阈值，确保能触发摘要任务。"""
    assert len(LONG_TEXT_SUMMARY_PROMPT) > MAX_CONTENT_TEXT_LENGTH
