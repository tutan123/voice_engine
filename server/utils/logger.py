import sys
from pathlib import Path
from loguru import logger

# 创建日志目录
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

# 移除默认处理器
logger.remove()

# 添加控制台处理器
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO",
    colorize=True
)

# 添加文件处理器 - 普通日志
logger.add(
    log_dir / "voice_engine.log",
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
    level="INFO",
    rotation="10 MB",
    retention="30 days",
    encoding="utf-8"
)

# 添加文件处理器 - 错误日志
logger.add(
    log_dir / "voice_engine_error.log",
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
    level="ERROR",
    rotation="10 MB",
    retention="30 days",
    encoding="utf-8"
)

# 添加文件处理器 - 性能日志
logger.add(
    log_dir / "voice_engine_perf.log",
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
    level="INFO",
    rotation="10 MB",
    retention="30 days",
    encoding="utf-8",
    filter=lambda record: "PERF" in record["extra"] or "performance" in record["message"].lower()
)

def get_logger(name: str = "voice_engine"):
    """获取指定名称的日志器"""
    return logger.bind(name=name)
