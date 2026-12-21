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
    # 原始长度按输入统计，摘要元信息仍按脱敏后的完整正文统计。
    assert result.original_length == len(raw) == 5028
    # 先遮罩 sk- 密钥，保留 api_key= 前缀。
    assert result.content_text == "api_key=***MASKED***\n" + ("x" * 5000)
    assert result.content_json["long_text_meta"]["original_length"] == len(result.content_text)


def test_sanitize_capture_uses_masked_length_for_summary_threshold():
    # 按脱敏后缀的实际长度计算填充，使清洗后的正文恰好达到阈值。
    masked_suffix = " api_key=***MASKED***"
    padding = "x" * (4000 - len(masked_suffix))
    raw = padding + " api_key=sk-1234567890abcdef"
    result = sanitize_capture_content(content_text=raw)

    assert len(raw) > 4000
    assert result.original_length == len(raw)
    assert result.content_text == padding + masked_suffix
    assert len(result.content_text) == 4000
    assert len(result.content_text) <= 4000
    assert result.content_json is None
    assert result.was_clipped is False


def test_sanitize_capture_preserves_original_length_for_short_text():
    # 普通文本脱敏后长度可能变化，原始长度仍应反映输入。
    raw = "你好 api_key=sk-1234567890abcdef"
    result = sanitize_capture_content(content_text=raw)

    assert result.original_length == len(raw)
    # 密钥遮罩后仍保留输入中的字段前缀。
    assert result.content_text == "你好 api_key=***MASKED***"
    assert result.content_json is None
    assert result.was_clipped is False


def test_sanitize_capture_empty_text_and_missing_text():
    # 空字符串和未提供文本都没有原始文本长度。
    empty = sanitize_capture_content(content_text="")
    missing = sanitize_capture_content()

    assert empty.original_length == 0
    assert empty.content_text == ""
    assert empty.content_json is None
    assert empty.was_clipped is False
    assert missing.original_length == 0
    assert missing.content_text is None
    assert missing.content_json is None
    assert missing.was_clipped is False


def test_sanitize_capture_json_only_keeps_masked_text_mirror():
    # 仅传结构化数据时，文本镜像不计入原始输入长度。
    data = {"message": "api_key=sk-1234567890abcdef", "label": "你好"}
    result = sanitize_capture_content(content_json=data)

    assert result.original_length == 0
    assert result.content_json == data
    # 结构化数据的文本镜像同样保留字段前缀。
    assert result.content_text == '{"message": "api_key=***MASKED***", "label": "你好"}'
    assert result.was_clipped is False
