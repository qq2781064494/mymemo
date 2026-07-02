"""LangGraph 记忆节点测试。"""

from dataclasses import dataclass

import pytest

from app.memo.langgraph import capture_node
from app.memo.langgraph import extract_node
from app.memo.langgraph import recall_node
from app.memo.types import ExtractResult
from app.memo.types import RecallResult


@dataclass
class FakeConversation:
    """测试用对话记录对象。"""

    id: int


@dataclass
class FakeMemory:
    """测试用记忆对象。"""

    content: str


class FakeMemoService:
    """测试用 memo service，避免依赖真实数据库。"""

    def __init__(self):
        self.capture_calls = []
        self.extract_calls = []
        self.enqueue_calls = []
        self.recall_calls = []

    async def recall(
        self,
        session_id: str,
        query: str,
        user_id: str | None = None,
        limit: int = 5,
        turn_id: str | None = None,
        run_id: str | None = None,
    ):
        self.recall_calls.append((session_id, user_id, query, limit))
        memories = [FakeMemory(content="用户偏好先做本地模块。")]
        return RecallResult(
            ephemeral_memories=memories,
            recalled_memories=memories,
            recalled_scenarios=[],
            recalled_persona=None,
            recalled_conversations=[],
            recalled_summary_event_ids=[],
            recalled_memory_ids=[],
            recalled_scenario_ids=[],
            recalled_persona_ids=[],
            recalled_conversation_ids=[],
            vector_hits=[],
            summary_vector_hits=[],
            raw_vector_hits=[],
            memory_context_text="[相关长期记忆]\n- 用户偏好先做本地模块。",
            persona_context_text="[稳定用户画像]\n偏好简洁说明。",
            scenario_context_text="[相关场景]\n- 本地模块: 先做轻量方案。",
            summary_context_text="",
            raw_chunk_context_text="",
            conversation_context_text="",
            stable_context_text="[稳定用户画像]\n偏好简洁说明。\n\n[相关场景]\n- 本地模块: 先做轻量方案。",
            model_input="[稳定用户画像]\n偏好简洁说明。\n\n[相关场景]\n- 本地模块: 先做轻量方案。\n\n[相关长期记忆]\n- 用户偏好先做本地模块。\n\n[当前用户输入]\n我现在应该先做什么",
        )

    async def capture_turn(self, session_id: str, user_text: str, assistant_text: str, user_id: str | None = None):
        self.capture_calls.append((session_id, user_id, user_text, assistant_text))
        return FakeConversation(id=1), FakeConversation(id=2)

    async def extract_l1(self, session_id: str, user_id: str | None = None):
        self.extract_calls.append((session_id, user_id))
        return ExtractResult(
            session_id=session_id,
            user_id=user_id or session_id,
            source_message_count=2,
            extracted_count=1,
            inserted_count=1,
            skipped_count=0,
            status="done",
        )

    async def enqueue_extract_l1(self, session_id: str, user_id: str | None = None):
        self.enqueue_calls.append((session_id, user_id))
        return "job-123"


@pytest.mark.asyncio
async def test_recall_node_writes_memory_context_and_model_input():
    """recall 节点应把召回结果和注入后的输入写回 state。"""
    service = FakeMemoService()
    state = {"session_id": "s1", "user_id": "u1", "user_input": "我现在应该先做什么"}
    updated = await recall_node(state, service)
    assert service.recall_calls == [("s1", "u1", "我现在应该先做什么", 5)]
    assert updated["recalled_memories"]
    assert "[相关长期记忆]" in updated["memory_context_text"]
    assert "[稳定用户画像]" in updated["persona_context_text"]
    assert "[相关场景]" in updated["scenario_context_text"]
    assert "[当前用户输入]" in updated["model_input"]


@pytest.mark.asyncio
async def test_capture_node_writes_captured_turn_ids():
    """capture 节点应把一轮消息落库结果写回 state。"""
    service = FakeMemoService()
    state = {"session_id": "s1", "user_id": "u1", "user_input": "你好", "assistant_output": "你好，我来帮你"}
    updated = await capture_node(state, service)
    assert service.capture_calls == [("s1", "u1", "你好", "你好，我来帮你")]
    assert updated["captured_turn_ids"] == [1, 2]


@pytest.mark.asyncio
async def test_extract_node_returns_extract_result_in_sync_mode():
    """extract 节点同步模式应写回 ExtractResult。"""
    service = FakeMemoService()
    state = {"session_id": "s1", "user_id": "u1"}
    updated = await extract_node(state, service, enqueue=False)
    assert service.extract_calls == [("s1", "u1")]
    assert updated["extract_result"].inserted_count == 1


@pytest.mark.asyncio
async def test_extract_node_returns_job_id_in_enqueue_mode():
    """extract 节点异步模式应写回 job id。"""
    service = FakeMemoService()
    state = {"session_id": "s1", "user_id": "u1"}
    updated = await extract_node(state, service, enqueue=True)
    assert service.enqueue_calls == [("s1", "u1")]
    assert updated["extract_job_id"] == "job-123"
