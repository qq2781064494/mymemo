"""memo 主链数据契约。

这个文件只放跨 L1/L2/L3/Recall 会复用的轻量 dataclass 和枚举：
- L1 提取结果
- L2 场景构建结果
- L3 persona 刷新结果
- recall 分层返回结果

不在这里放业务流程、SQL 查询、LLM 调用或 demo 展示逻辑。
保持类型集中，是为了让外部 agent 调 memo 时能先看清输入输出边界。
"""

from dataclasses import dataclass
from typing import Any, Literal

from app.db.models.conversation import Conversation
from app.db.models.memory import Memory
from app.db.models.persona import Persona
from app.db.models.scenario import Scenario


MemoryType = Literal["preference", "fact", "constraint", "goal"]
VectorDocType = Literal["conversation_chunk", "conversation_summary", "memory", "scenario", "persona"]
RecallRoute = Literal["persona_query", "scenario_query", "fact_query", "evidence_query"]
RecallQuality = Literal["strong", "medium", "weak", "empty"]
# 这几组 Literal 是主链各层共享的“窄接口”，目的是让路由、索引和结果结构尽量收敛，
# 避免不同模块各自发明字符串常量，最后在调试时难以追踪。


@dataclass(slots=True)
class ExtractedMemoryPayload:
    """模型返回并通过校验后的单条记忆对象。"""
    # 这是进入持久化前的标准 L1 载荷：已经过解析/清洗，但还没有落到数据库。
    memory_type: MemoryType
    content: str
    priority: int
    source_refs: dict[str, Any]
    scene_hint: str | None = None
    scene_reason: str | None = None
    long_lived_score: int | None = None


@dataclass(slots=True)
class ExternalExtractCandidate:
    """外部提取器传入的候选项对象，先经过 memo 映射再沉淀为长期记忆。"""

    item_type: str
    content: str
    priority: int
    source_refs: dict[str, Any]
    scene_hint: str | None = None
    scene_reason: str | None = None


@dataclass(slots=True)
class ExternalMemoryPayload:
    """外部系统直接传入的 memory 对象，仍需经过 memo 的过滤与去重。"""

    memory_type: MemoryType
    content: str
    priority: int
    source_refs: dict[str, Any]
    scene_hint: str | None = None
    scene_reason: str | None = None


@dataclass(slots=True)
class ExtractResult:
    """一次提取任务的统计结果。"""
    # 结果对象同时承载“处理了哪些输入”和“产出了哪些记忆”，
    # 这样 worker、CLI、调试面板可以复用同一份结构。
    session_id: str
    user_id: str
    source_message_count: int
    extracted_count: int
    inserted_count: int
    skipped_count: int
    status: str
    inserted_memory_ids: list[int] | None = None
    source_event_ids: list[int] | None = None
    source_turn_ids: list[str] | None = None
    quality_metrics: dict[str, Any] | None = None


@dataclass(slots=True)
class ScenarioPayload:
    """模型返回并通过校验后的单条场景对象。"""

    action: Literal["create", "update", "merge"]
    title: str
    summary: str
    source_memory_ids: list[int]
    scenario_type: str = "general"
    scenario_id: int | None = None
    merge_scenario_ids: list[int] | None = None


@dataclass(slots=True)
class ScenarioBuildResult:
    """一次 L2 场景聚合任务的统计结果。"""

    user_id: str
    session_id: str | None
    source_memory_count: int
    built_count: int
    updated_count: int
    status: str
    built_scenario_ids: list[int] | None = None
    updated_scenario_ids: list[int] | None = None
    source_memory_ids: list[int] | None = None
    merged_count: int = 0
    merged_scenario_ids: list[int] | None = None
    quality_metrics: dict[str, Any] | None = None


@dataclass(slots=True)
class PersonaRefreshResult:
    """一次 persona 刷新任务的统计结果。"""

    user_id: str
    source_scenario_count: int
    source_memory_count: int
    version: int
    status: str
    persona_id: int | None = None
    source_scenario_ids: list[int] | None = None
    quality_metrics: dict[str, Any] | None = None


@dataclass(slots=True)
class RecallResult:
    """分层 recall 的结构化返回结果。"""
    # 这个对象既包含最终注入上下文，也保留命中 id / trace / fallback 信息，
    # 目的是让“给模型喂什么”和“为什么这样喂”可以一起被复盘。

    recall_route: RecallRoute
    recall_quality: RecallQuality
    used_fallback: bool
    covered_topics: list[str]
    dropped_memory_ids: list[int]
    dropped_summary_event_ids: list[int]
    dropped_raw_chunk_keys: list[str]
    ephemeral_memories: list[Memory]
    recalled_memories: list[Memory]
    recalled_scenarios: list[Scenario]
    recalled_persona: Persona | None
    recalled_summaries: list[Any]
    recalled_conversations: list[Conversation]
    recalled_summary_event_ids: list[int]
    recalled_memory_ids: list[int]
    recalled_scenario_ids: list[int]
    recalled_persona_ids: list[int]
    recalled_conversation_ids: list[int]
    vector_hits: list["VectorSearchHit"]
    summary_vector_hits: list["VectorSearchHit"]
    raw_vector_hits: list["VectorSearchHit"]
    memory_context_text: str
    persona_context_text: str
    scenario_context_text: str
    summary_context_text: str
    task_context_text: str
    task_context_refs: list[dict[str, Any]]
    raw_chunk_context_text: str
    conversation_context_text: str
    stable_context_text: str
    model_input: str
    keyword_hits: list["VectorSearchHit"] | None = None
    fused_hits: list["VectorSearchHit"] | None = None
    recall_trace: dict[str, Any] | None = None
    recall_trace_path: str | None = None


@dataclass(slots=True)
class RecallPlan:
    """本轮 recall 的路由与预算配置。"""

    route: RecallRoute
    use_persona: bool
    use_scenario: bool
    use_memory: bool
    use_summary: bool
    use_raw_chunk: bool
    need_evidence: bool
    limit_by_type: dict[str, int]
    # 记录路由判定证据：每条路线命中了哪些词、各自得分是多少。
    # 这不是业务真源，只是给 trace/demo/诊断用来解释“为什么走这条 recall 路线”。
    route_scores: dict[str, int] | None = None
    route_matches: dict[str, list[str]] | None = None


@dataclass(slots=True)
class VectorDocument:
    """Milvus 中的单条向量文档抽象。

    注意这里表示的是“检索副本”，不是事实真源。
    事实真源仍然在 MySQL 的 `memory_events` / `memories` / `scenarios` / `personas`。
    """

    doc_id: str
    doc_type: VectorDocType
    sql_id: int
    event_id: str | None
    user_id: str
    session_id: str | None
    content: str
    chunk_index: int
    role: str | None
    created_at: str
    content_hash: str
    embedding_model: str
    is_active: bool = True


@dataclass(slots=True)
class VectorSearchHit:
    """Milvus 检索命中结果。

    命中结果只负责告诉系统“哪条派生表示最相似”，真正回答和调试时仍需按
    `sql_id` / `event_id` 回表拿真内容。
    """

    doc_type: VectorDocType
    sql_id: int
    event_id: str | None
    user_id: str
    session_id: str | None
    chunk_index: int
    role: str | None
    score: float
    content_hash: str


@dataclass(slots=True)
class EmbeddingResult:
    """单条文本的 embedding 结果。"""

    # 把向量和模型名一起返回，便于索引层在重建/对比时判断嵌入来源是否一致。
    vector: list[float]
    model: str
