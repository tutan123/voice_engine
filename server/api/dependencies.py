from typing import Optional
from fastapi import Request, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from ..services.asr_engine import ASREngine
from ..services.stream_processor import StreamProcessor
from ..services.file_processor import FileProcessor
from ..config import settings
from ..utils.logger import get_logger

logger = get_logger(__name__)

# 全局服务实例
_asr_engine: Optional[ASREngine] = None
_stream_processor: Optional[StreamProcessor] = None
_file_processor: Optional[FileProcessor] = None


async def initialize_services():
    """初始化所有服务（启动时调用）"""
    global _asr_engine, _stream_processor, _file_processor
    logger.info("正在初始化ASR服务...")
    
    if _asr_engine is None:
        _asr_engine = ASREngine()
        await _asr_engine.load_model()
        logger.info("✅ ASR引擎初始化完成")
    
    if _stream_processor is None:
        _stream_processor = StreamProcessor(_asr_engine)
        logger.info("✅ 流式处理器初始化完成")
    
    if _file_processor is None:
        _file_processor = FileProcessor(_asr_engine)
        logger.info("✅ 文件处理器初始化完成")

security = HTTPBearer(auto_error=False)


async def get_asr_engine() -> ASREngine:
    """获取ASR引擎实例（应该已经在启动时初始化）"""
    global _asr_engine
    if _asr_engine is None:
        logger.warning("ASR引擎未初始化，正在延迟初始化...")
        _asr_engine = ASREngine()
        await _asr_engine.load_model()
    return _asr_engine


async def get_stream_processor() -> StreamProcessor:
    """获取流式处理器实例（应该已经在启动时初始化）"""
    global _stream_processor, _asr_engine
    if _stream_processor is None:
        if _asr_engine is None:
            logger.warning("ASR引擎未初始化，正在延迟初始化...")
            _asr_engine = ASREngine()
            await _asr_engine.load_model()
        _stream_processor = StreamProcessor(_asr_engine)
    return _stream_processor


async def get_file_processor() -> FileProcessor:
    """获取文件处理器实例（应该已经在启动时初始化）"""
    global _file_processor, _asr_engine
    if _file_processor is None:
        if _asr_engine is None:
            logger.warning("ASR引擎未初始化，正在延迟初始化...")
            _asr_engine = ASREngine()
            await _asr_engine.load_model()
        _file_processor = FileProcessor(_asr_engine)
    return _file_processor


async def verify_token(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)) -> bool:
    """
    验证API令牌（可选功能）

    如果设置了API_TOKEN环境变量，则需要验证
    """
    api_token = settings.__dict__.get("api_token") or None

    if api_token is None:
        return True  # 不需要验证

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="API token required"
        )

    if credentials.credentials != api_token:
        raise HTTPException(
            status_code=401,
            detail="Invalid API token"
        )

    return True


async def rate_limit_check(request: Request) -> None:
    """
    简单的速率限制检查

    使用客户端IP进行限制，可根据需要扩展
    """
    client_ip = request.client.host if request.client else "unknown"

    # 这里可以实现更复杂的速率限制逻辑
    # 例如使用Redis或其他缓存系统

    # 简化实现：记录请求但不实际限制
    logger.debug(f"Request from IP: {client_ip}")


async def log_request(request: Request) -> None:
    """记录请求日志"""
    logger.info(f"{request.method} {request.url.path} - {request.client.host if request.client else 'unknown'}")


# 组合依赖
async def get_services(
    asr_engine: ASREngine = Depends(get_asr_engine),
    stream_processor: StreamProcessor = Depends(get_stream_processor),
    file_processor: FileProcessor = Depends(get_file_processor),
    authenticated: bool = Depends(verify_token)
):
    """获取所有服务实例的组合依赖（带身份验证）"""
    return {
        "asr_engine": asr_engine,
        "stream_processor": stream_processor,
        "file_processor": file_processor
    }


async def get_services_no_auth(
    asr_engine: ASREngine = Depends(get_asr_engine),
    stream_processor: StreamProcessor = Depends(get_stream_processor),
    file_processor: FileProcessor = Depends(get_file_processor)
):
    """获取所有服务实例的组合依赖（无身份验证，适用于WebSocket）"""
    return {
        "asr_engine": asr_engine,
        "stream_processor": stream_processor,
        "file_processor": file_processor
    }
