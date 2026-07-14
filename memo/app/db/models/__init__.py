"""数据库模型统一导出入口。"""

# 统一从这里导出模型，主要是为了让 Alembic、初始化脚本和业务层拿到一致的元数据集合，
# 避免某些新模型只在局部 import，导致迁移或 create_all 漏表。

from app.db.models.attachment import Attachment
from app.db.models.conversation import Conversation
from app.db.models.event import MemoryEvent
from app.db.models.event_attachment import EventAttachment
from app.db.models.event_chunk import EventChunk
from app.db.models.memory import Memory
from app.db.models.persona import Persona
from app.db.models.pipeline_state import MemoPipelineState
from app.db.models.scenario import Scenario
from app.db.models.scenario_operation import ScenarioOperation
from app.db.models.task import MemoTask
from app.db.models.user import User

__all__ = [
    "Attachment",
    "Conversation",
    "EventAttachment",
    "EventChunk",
    "MemoryEvent",
    "Memory",
    "Scenario",
    "ScenarioOperation",
    "Persona",
    "MemoPipelineState",
    "MemoTask",
    "User",
]
