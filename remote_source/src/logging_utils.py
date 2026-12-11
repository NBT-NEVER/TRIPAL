# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-13
文件名: logging_utils.py
功能说明: 使用 UTF-8 文件日志保存仿真进度、输出与未处理异常
版本号：2.0
"""

import logging
from pathlib import Path

from config import RUN_LOG


def get_run_logger(path: Path = RUN_LOG) -> logging.Logger:
    """功能：构造只向文件输出的运行日志，重复调用不叠加处理器。
    参数：path 为配置集中管理的日志路径。
    返回：可追加写入的 logger。
    调用位置：入口、仿真初始化和异常处理。
    """

    logger = logging.getLogger("search_rescue")
    logger.setLevel(logging.INFO)
    resolved = str(path.resolve())
    if not any(getattr(handler, "baseFilename", None) == resolved for handler in logger.handlers):
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8", mode="a")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [pid=%(process)d] %(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger
