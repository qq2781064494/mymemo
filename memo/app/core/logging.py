"""日志初始化工具。"""

import logging


def configure_logging(debug: bool) -> None:
    """按 debug 开关设置全局日志等级和格式。"""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
