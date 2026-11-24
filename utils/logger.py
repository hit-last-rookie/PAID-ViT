"""
日志工具 —— 统一管理终端输出与文件日志
"""

import logging
import os
import sys
from datetime import datetime


def setup_logger(name: str, log_dir: str, level: int = logging.INFO) -> logging.Logger:
    """
    创建并配置 logger，同时输出到终端和日志文件

    Args:
        name: logger 名称
        log_dir: 日志文件保存目录
        level: 日志级别
    Returns:
        配置好的 logger 实例
    """
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 终端输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件输出
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f"{name}_{timestamp}.log"), encoding="utf-8"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
