"""Streamlit Demo 页面底部使用的测试样例。"""

from __future__ import annotations


LONG_TEXT_SUMMARY_PROMPT = (
    "下面这段是专门给 memo 的长文本摘要链做测试的输入。"
    "请你先正常回答，但我更关心 capture event 是否会被裁剪，以及后台 summarize_event_task 是否会调用 "
    "Qwen3.5-9B-MLX-4bit 生成中文摘要。"
    "这段文本会重复描述同一组要求：以后协作时优先中文注释，解释保持简洁，项目先保留 MySQL、Redis 和 Milvus，"
    "暂时不要切换到 SQLite，也不要把向量检索和原始真源混为一谈。"
    * 45
)


SINGLE_TURN_EXAMPLES: list[dict[str, str]] = [
    {
        "label": "建立长期偏好",
        "prompt": "以后和我合作时，请优先用中文注释，解释要简洁。",
    },
    {
        "label": "建立项目约束",
        "prompt": "这个 memo 项目先保留 MySQL 和 Redis，不要先换 SQLite。",
    },
    {
        "label": "建立长期目标",
        "prompt": "我之后最想做的是把记忆层真正接进 LangGraph。",
    },
    {
        "label": "换说法召回",
        "prompt": "你记得我的协作偏好和当前项目约束吗？",
    },
    {
        "label": "超长文本摘要测试",
        "prompt": LONG_TEXT_SUMMARY_PROMPT,
    },
]


MULTI_TURN_EXAMPLES: list[dict[str, object]] = [
    {
        "label": "长期记忆回放 4 轮",
        "turns": [
            "以后和我合作时，请优先用中文注释，解释要简洁。",
            "这个 memo 项目先保留 MySQL 和 Redis，不要先换 SQLite。",
            "我之后最想做的是把记忆层真正接进 LangGraph。",
            "你现在总结一下我的长期偏好、项目约束和目标。",
        ],
    }
]
