"""文件沙箱目录管理。"""

from pathlib import Path

from app.core.config import get_settings


def ensure_sandbox() -> Path:
    """确保 sandbox 目录存在，并返回该目录路径。"""
    # 沙箱路径来自统一配置，这样测试、开发、生产可以各自指向不同目录。
    settings = get_settings()
    sandbox = Path(settings.TARGET_FILE_SANDBOX)
    # 使用 parents=True 允许多级目录首次创建；exist_ok=True 则保证重复调用幂等。
    sandbox.mkdir(parents=True, exist_ok=True)
    # 返回 Path 对象而不是字符串，方便后续文件操作直接复用 pathlib 能力。
    return sandbox
