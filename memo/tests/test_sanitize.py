"""capture 清洗逻辑测试。"""

from app.memo.sanitize import sanitize_capture_content


def test_sanitize_capture_masks_secret_and_marks_long_text():
    """密钥应被遮罩，超长文本应保留真文并标记走长文本摘要。"""
    raw = "api_key=sk-1234567890abcdef\n" + ("x" * 5000)
    result = sanitize_capture_content(content_text=raw)

    # 清洗后的正文仍应存在，只是敏感片段被遮罩，而不是整个内容被清空。
    assert result.content_text is not None
    assert "sk-1234567890abcdef" not in result.content_text
    assert "***MASKED***" in result.content_text
    # 超长文本不会被硬截断到极短，而是保留足够正文供后续摘要链路使用。
    assert len(result.content_text) > 4000
    assert result.content_json is not None
    # long_text_meta 是后续 pipeline 判断要不要做长文本总结的关键开关。
    assert result.content_json["long_text_meta"]["needs_summary"] is True
    assert result.was_clipped is True
