"""memo 业务层使用的数据类型定义。"""

from dataclasses import dataclass
from typing import Any, Literal

from app.db.models.conversation import Conversation
from app.db.models.memory import Memory
from app.db.models.persona import Persona
from app.db.models.scenario import Scenario


MemoryType = Literal["preference", "fact", "constraint", "goal"]
VectorDocType = Literal["conversation_chunk", "conversation_summary", "memory", "scenario", "persona"]


@dataclass(slots=True)
class ExtractedMemoryPayload:
    """模型返回并通过校验后的单条记忆对象。"""
    memory_type: MemoryType
    content: str
    priority: int
    source_refs: dict[str, Any]


@dataclass(slots=True)
class ExtractResult:
    """一次提取任务的统计结果。"""
    session_id: str
    user_id: str
    source_message_count: int
    extracted_count: int
    inserted_count: int
    skipped_count: int
    status: str
    inserted_memory_ids: list[int] | None = None


@dataclass(slots=True)
class ScenarioPayload:
    """模型返回并通过校验后的单条场景对象。"""

    title: str
    summary: str
    source_memory_ids: list[int]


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


@dataclass(slots=True)
class PersonaRefreshResult:
    """一次 persona 刷新任务的统计结果。"""

    user_id: str
    source_scenario_count: int
    source_memory_count: int
    version: int
    status: str
    persona_id: int | None = None


@dataclass(slots=True)
class RecallResult:
    """分层 recall 的结构化返回结果。"""

    ephemeral_memories: list[Memory]
    recalled_memories: list[Memory]
    recalled_scenarios: list[Scenario]
    recalled_persona: Persona | None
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
    raw_chunk_context_text: str
    conversation_context_text: str
    stable_context_text: str
    model_input: str


@dataclass(slots=True)
class VectorDocument:
    """Milvus 中的单条向量文档抽象。"""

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
    """Milvus 检索命中结果。"""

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

    vector: list[float]
    model: str
