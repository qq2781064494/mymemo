"""通用 extraction runner 测试。"""

from types import SimpleNamespace

import pytest

from app.extraction.profiles import ExtractionProfile
from app.extraction.runner import run_extraction
from app.extraction.types import ExtractionSourceItem


@pytest.mark.asyncio
async def test_run_extraction_respects_profile_source_whitelist(monkeypatch):
    """profile 应能决定哪些 source 会真正参与提取。"""

    class FakeResponse:
        class Choice:
            class Message:
                content = '[{"item_type":"fact","content":"用户明确要求中文注释。","priority":90,"source_refs":{"message_ids":[1]}}]'

            message = Message()

        choices = [Choice()]

    class FakeClient:
        class Chat:
            class Completions:
                async def create(self, **kwargs):
                    prompt_text = kwargs["messages"][-1]["content"]
                    assert "memory_injection" in prompt_text
                    assert "assistant_message" not in prompt_text
                    return FakeResponse()

            completions = Completions()

        chat = Chat()

    profile = ExtractionProfile(
        name="generic-test",
        task="extract",
        system_prompt="只返回 JSON。",
        instruction_text="请提取结构化候选。",
        allowed_source_types={"memory_injection"},
        allowed_item_types={"fact"},
    )
    items = [
        ExtractionSourceItem(item_id=1, source_type="memory_injection", role="memory", content="这是注入摘要。"),
        ExtractionSourceItem(item_id=2, source_type="assistant_message", role="assistant", content="这条不应进入提取。"),
    ]

    monkeypatch.setattr("app.extraction.runner.get_extraction_client", lambda task: FakeClient())
    monkeypatch.setattr("app.extraction.runner.get_extraction_model_config", lambda task: SimpleNamespace(model="extract-test"))

    result = await run_extraction(profile, items, task="extract", context={"session_id": "s1"})

    assert result.source_item_count == 1
    assert result.candidate_count == 1
    assert result.candidates[0].item_type == "fact"


def test_run_extraction_parser_accepts_memory_type_alias():
    """通用 parser 需要兼容 memo 侧的 memory_type 字段命名。"""
    from app.extraction.parser import parse_extracted_candidates

    profile = ExtractionProfile(
        name="alias-test",
        task="extract",
        system_prompt="",
        instruction_text="",
        allowed_source_types={"user_message"},
        allowed_item_types={"preference"},
    )
    candidates = parse_extracted_candidates(
        '[{"memory_type":"preference","content":"用户偏好中文注释。","priority":80,"source_refs":{"message_ids":[1]}}]',
        profile,
    )
    assert len(candidates) == 1
    assert candidates[0].item_type == "preference"
