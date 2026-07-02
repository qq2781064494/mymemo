"""通用 extraction 包：负责多源内容的结构化提取，不直接绑定 memo。"""

from app.extraction.profiles import ExtractionProfile
from app.extraction.runner import run_extraction
from app.extraction.types import ExtractedCandidate
from app.extraction.types import ExtractionRunResult
from app.extraction.types import ExtractionSourceItem

__all__ = [
    "ExtractionProfile",
    "ExtractionSourceItem",
    "ExtractedCandidate",
    "ExtractionRunResult",
    "run_extraction",
]
