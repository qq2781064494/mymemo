"""真实 DeepSeek 多轮回放测试。只有显式开启时才运行。"""

from __future__ import annotations

import os
import uuid

import pytest

from app.core.config import get_settings
from app.memo import MemoService
from app.adapters.langgraph import capture_node
from app.adapters.langgraph import extract_node
from app.adapters.langgraph import recall_node


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_REAL_E2E_TEST") != "1",
    reason="仅在显式设置 RUN_REAL_E2E_TEST=1 时运行真实 DeepSeek 回放测试。",
)


@pytest.mark.asyncio
async def test_real_deepseek_conversation_replay():
    """用真实 DeepSeek 跑多轮对话，观察 capture/extract/recall 是否形成闭环。"""
    settings = get_settings()
    # 显式要求真实 key，避免测试只是因为 skip 条件绕过后又在运行期才报配置缺失。
    assert settings.llm_api_key

    memo = MemoService()
    session_id = f"real-e2e-{uuid.uuid4().hex[:8]}"
    user_id = f"user-{uuid.uuid4().hex[:8]}"

    turn_1 = {
        "session_id": session_id,
        "user_id": user_id,
        "user_input": "以后和我合作时，请优先用中文注释，解释要简洁。",
        "assistant_output": "好的，后续我会优先使用中文注释，并保持解释简洁。",
    }
    turn_2 = {
        "session_id": session_id,
        "user_id": user_id,
        "user_input": "这个 memo 项目先保留 MySQL 和 Redis，不要先换 SQLite。",
        "assistant_output": "明白，当前版本继续保留 MySQL 和 Redis。",
    }
    turn_3 = {
        "session_id": session_id,
        "user_id": user_id,
        "user_input": "我之后最想做的是把记忆层真正接进 LangGraph。",
        "assistant_output": "好的，后续重点会放在接入 LangGraph 和记忆上下文注入。",
    }

    for turn in (turn_1, turn_2, turn_3):
        turn["turn_id"] = f"turn-{uuid.uuid4().hex[:8]}"
        turn["run_id"] = f"run-{uuid.uuid4().hex[:8]}"
        # capture 阶段先把三轮对话都沉到 L0，为后面的 extract / recall 提供真实素材。
        await capture_node(turn, memo)

    extract_state = await extract_node({"session_id": session_id, "user_id": user_id}, memo, enqueue=False)
    # 这里走同步 extract，目的是让 E2E 在单个测试里闭环，不依赖外部 worker 轮询。
    assert extract_state["extract_result"].source_message_count > 0

    recall_state = await recall_node(
        {"session_id": session_id, "user_id": user_id, "user_input": "我现在的长期偏好和项目约束是什么？"},
        memo,
    )
    # 既验证 recall 命中，也验证模型注入文本真的带上了 memo 前缀块。
    assert recall_state["recalled_memories"]
    assert "[相关长期记忆]" in recall_state["model_input"]

    contents = [memory.content for memory in recall_state["recalled_memories"]]
    combined = "\n".join(contents)
    # 断言放宽为三类主题任一命中，避免真实模型抽取措辞轻微变化导致测试过脆。
    assert ("中文注释" in combined) or ("MySQL" in combined) or ("LangGraph" in combined)
