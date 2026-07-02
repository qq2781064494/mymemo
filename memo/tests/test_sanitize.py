"""capture 清洗逻辑测试。"""

from app.memo.sanitize import sanitize_capture_content


def test_sanitize_capture_masks_secret_and_marks_long_text():
    """密钥应被遮罩，超长文本应保留真文并标记走长文本摘要。"""
    raw = "api_key=sk-1234567890abcdef\n" + ("x" * 5000)
    result = sanitize_capture_content(content_text=raw)

    assert result.content_text is not None
    assert "sk-1234567890abcdef" not in result.content_text
    assert "***MASKED***" in result.content_text
    assert len(result.content_text) > 4000
    assert result.content_json is not None
    assert result.content_json["long_text_meta"]["needs_summary"] is True
    assert result.was_clipped is True
