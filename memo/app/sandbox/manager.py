"""文件沙箱目录管理。"""

from pathlib import Path

from app.core.config import get_settings


def ensure_sandbox() -> Path:
    """确保 sandbox 目录存在，并返回该目录路径。"""
    settings = get_settings()
    sandbox = Path(settings.TARGET_FILE_SANDBOX)
    sandbox.mkdir(parents=True, exist_ok=True)
    return sandbox
