"""外部 LangGraph agent 接入 memo 的最小示例。

这个文件故意不依赖 Streamlit，也不复用 demo/langgraph_app.py。它展示的是：
普通 LangGraph 项目只要 import `LangGraphMemoAdapter`，就能把 memo 挂到
模型调用前后，获得 recall/capture/extract 的完整生命周期。

运行前需要你本地 MySQL / Redis / Milvus 等基础设施已经按 README 配好。
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END
from langgraph.graph import START
from langgraph.graph import StateGraph

from app.memo import MemoService
from app.adapters.langgraph import LangGraphMemoAdapter


class ExternalAgentState(TypedDict, total=False):
    """外部 agent 自己的 state。

    memo 不要求外部项目必须照抄 demo.state；这里只保留最小字段。
    `before_model_state()` 会补齐 recall 相关字段，模型节点只读 `model_input`。
    """

    session_id: str
    user_id: str
    user_input: str
    model_input: str
    assistant_output: str
    extract_job_id: str
    captured_turn_ids: list[int]
    latest_answer_source: str
    host_context: Any


async def simple_model_node(state: ExternalAgentState) -> dict[str, Any]:
    """示例模型节点。

    真实项目里这里可以换成任意 LLM / tool agent / LangGraph 子图。
    memo 只关心：这个节点最后把 `assistant_output` 写回 state。
    """

    user_input = state.get("user_input", "")
    model_input = state.get("model_input", "")
    # 这里故意不调用真实模型，而是把 memo 注入后的 model_input 回显出来，方便
    # 开发者先验证 recall/capture/extract 链路是否接通。
    answer = (
        "这是一个外部 LangGraph agent 的示例回复。\n"
        f"我收到的问题是：{user_input}\n\n"
        "本轮 memo 已经在模型调用前把长期记忆注入到 model_input；"
        "下面是注入文本的前 200 个字符：\n"
        f"{model_input[:200]}"
    )
    return {"assistant_output": answer, "latest_answer_source": "external_langgraph_agent"}


def build_external_agent_graph(adapter: LangGraphMemoAdapter):
    """构造外部 LangGraph 图。

    图本身只有三段：
    - model：外部 agent 自己的模型/业务逻辑
    - capture：memo 在模型输出后记录 assistant_message
    - extract：memo 异步入队 L1 提取
    """

    graph = StateGraph(ExternalAgentState)
    # 外部图只负责模型后的流程；用户消息 capture + recall 放在图外，更容易嵌入
    # 现有 LangGraph 项目，不强迫宿主重构主图入口。
    graph.add_node("model", simple_model_node)
    graph.add_node("capture", adapter.build_capture_node())
    graph.add_node("extract", adapter.build_extract_node(enqueue=True))
    graph.add_edge(START, "model")
    graph.add_edge("model", "capture")
    graph.add_edge("capture", "extract")
    graph.add_edge("extract", END)
    return graph.compile()


async def run_external_turn(
    *,
    session_id: str,
    user_id: str,
    user_input: str,
    memo_service: MemoService | None = None,
) -> dict[str, Any]:
    """运行一轮外部 agent。

    注意边界：
    - `before_model_state()` 在图外调用，负责 capture 用户消息和 recall。
    - 图内只跑外部模型节点、capture 节点、extract 节点。
    - 返回前移除 `host_context`，避免把运行时对象打印到控制台。
    """

    adapter = LangGraphMemoAdapter(memo_service=memo_service or MemoService())
    # before_model_state 会先做用户消息 capture 与 recall，把外部宿主需要的最小
    # state 准备好，再交给 LangGraph 主图继续跑。
    initial_state = await adapter.before_model_state(
        session_id=session_id,
        user_id=user_id,
        user_input=user_input,
    )
    graph = build_external_agent_graph(adapter)
    final_state = await graph.ainvoke(initial_state)
    # host_context 里可能带连接器/运行时对象，只适合流程内部传递，不适合示例直接打印。
    final_state.pop("host_context", None)
    return dict(final_state)


async def _amain() -> None:
    """命令行入口，方便直接手动验证外部接入链路。"""

    parser = argparse.ArgumentParser(description="Run a minimal external LangGraph agent with memo.")
    parser.add_argument("--user-id", default="external-demo-user")
    parser.add_argument("--session-id", default=f"external-demo-session-{uuid4().hex[:8]}")
    parser.add_argument("--message", default="你记得我的协作偏好吗？")
    args = parser.parse_args()

    final_state = await run_external_turn(
        session_id=args.session_id,
        user_id=args.user_id,
        user_input=args.message,
    )
    # 输出刻意保持极简：先看 agent 回复，再看 extract 是否成功入队。
    print(final_state["assistant_output"])
    print(f"extract_job_id={final_state.get('extract_job_id')}")


if __name__ == "__main__":
    asyncio.run(_amain())
