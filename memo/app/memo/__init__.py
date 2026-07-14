"""memo 记忆内核公开入口。

这个包只导出长期记忆主链能力：
- MemoKernel：L0 事件真源 capture
- MemoService：对外业务 facade
- types：L1/L2/L3/Recall 的稳定结果类型

LangGraph、宿主钩子、CLI、调试工具等边缘能力请从 `app.adapters` 或 `app.ops`
显式导入，避免主入口重新混入非主链功能。
"""

from app.memo.kernel import MemoKernel
from app.memo.service import MemoService
from app.memo.types import ExternalExtractCandidate
from app.memo.types import ExternalMemoryPayload
from app.memo.types import ExtractResult
from app.memo.types import ExtractedMemoryPayload
from app.memo.types import PersonaRefreshResult
from app.memo.types import RecallResult
from app.memo.types import ScenarioBuildResult

# 这里显式维护 __all__，目的是把对外公共 API 和内部实现文件隔开，
# 避免外部调用方意外依赖某个暂时存在的内部模块。
__all__ = [
    "MemoKernel",
    "MemoService",
    "ExternalExtractCandidate",
    "ExternalMemoryPayload",
    "ExtractResult",
    "ExtractedMemoryPayload",
    "ScenarioBuildResult",
    "PersonaRefreshResult",
    "RecallResult",
]
