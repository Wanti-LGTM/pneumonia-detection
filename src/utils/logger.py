"""统一的日志配置：同时输出到控制台和文件。

替代 print 的理由：print 做不到三件事——记下时间、区分级别、在训练跑了几小时之后
回看中途发生了什么。logging 一条语句同时解决，而且输出格式统一。
"""

import logging
import sys
from pathlib import Path


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """取得一个 logger；同名重复调用不会重复添加 handler。

    handler 重复添加会让每条日志打印多遍，这是 logging 最经典的坑，
    所以这里用 `if logger.handlers` 提前返回。
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
