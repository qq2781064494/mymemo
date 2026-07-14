"""日志初始化工具。"""

import logging


def configure_logging(debug: bool) -> None:
    """按 debug 开关设置全局日志等级和格式。"""
    # debug 模式尽量暴露更多内部细节，便于本地排查异步任务和模型调用链路。
    level = logging.DEBUG if debug else logging.INFO
    # basicConfig 在进程启动早期统一配置根日志，避免各模块各自定义格式导致输出不一致。
    # 这里不做复杂 handler 装配，保持 CLI、worker、demo 页面都能共享一套最小日志输出。
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
