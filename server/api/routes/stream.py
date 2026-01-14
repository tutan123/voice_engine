from typing import Optional
from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import JSONResponse

from ...models.request_models import StreamStartRequest, StreamConfig, StreamEndRequest, StreamAudioRequest
from ...models.response_models import StreamResponse, ErrorResponse
from ...api.dependencies import get_services
from ...utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/stream", tags=["Stream ASR"])


@router.post("/start", summary="开始流式识别会话")
async def start_stream_session(
    request: StreamStartRequest,
    services: dict = Depends(get_services)
):
    """
    开始一个新的流式识别会话

    返回会话ID，用于后续的音频数据发送和会话管理
    """
    try:
        stream_processor = services["stream_processor"]

        # 创建会话
        session_id = await stream_processor.create_session(request.config)

        return {
            "status": "success",
            "message": "流式会话已创建",
            "data": {
                "session_id": session_id,
                "config": request.config.model_dump()
            }
        }

    except Exception as e:
        logger.error(f"创建流式会话错误: {str(e)}")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                status="error",
                message="创建会话失败",
                error_code="STREAM_START_FAILED",
                details={"error": str(e)}
            ).model_dump(mode='json')
        )


@router.post("/audio", summary="发送流式音频数据")
async def process_stream_audio(
    request: StreamAudioRequest,
    services: dict = Depends(get_services)
):
    """
    发送音频数据块到流式识别会话

    每次调用会返回当前的识别结果
    """
    try:
        session_id = request.session_id
        if not session_id:
            raise HTTPException(status_code=400, detail="缺少session_id参数")

        # 处理音频数据 - 支持bytes或base64字符串
        if isinstance(request.audio_data, str):
            # 如果是base64字符串，解码
            import base64
            audio_data = base64.b64decode(request.audio_data)
        else:
            audio_data = request.audio_data

        if not audio_data:
            raise HTTPException(status_code=400, detail="音频数据为空")

        stream_processor = services["stream_processor"]

        # 处理音频块
        result = await stream_processor.process_audio_chunk(session_id, audio_data)

        if result:
            return StreamResponse(
                status="success",
                message="音频块处理完成",
                session_id=session_id,
                data=result
            )
        else:
            # 返回空结果，但保持响应格式一致
            from ...models.response_models import ASRResult
            empty_result = ASRResult(
                text="",
                language="auto",
                confidence=0.0
            )
            return StreamResponse(
                status="success",
                message="音频块已接收，等待识别结果",
                session_id=session_id,
                data=empty_result,
                is_final=False
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"流式音频处理错误 (session: {session_id}): {str(e)}")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                status="error",
                message="音频处理失败",
                error_code="STREAM_AUDIO_FAILED",
                details={"error": str(e), "session_id": session_id}
            ).model_dump(mode='json')
        )


@router.post("/end", summary="结束流式识别会话")
async def end_stream_session(
    request: StreamEndRequest,
    services: dict = Depends(get_services)
):
    """
    结束流式识别会话并返回最终结果
    """
    try:
        session_id = request.session_id
        if not session_id:
            raise HTTPException(status_code=400, detail="缺少session_id参数")

        stream_processor = services["stream_processor"]

        # 结束会话
        final_result = await stream_processor.end_session(session_id)

        if final_result:
            return StreamResponse(
                status="success",
                message="会话已结束",
                session_id=session_id,
                is_final=True,
                data=final_result
            )
        else:
            return {
                "status": "success",
                "message": "会话已结束，无识别结果",
                "session_id": session_id,
                "is_final": True
            }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"结束流式会话错误 (session: {session_id}): {str(e)}")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                status="error",
                message="结束会话失败",
                error_code="STREAM_END_FAILED",
                details={"error": str(e), "session_id": session_id}
            ).model_dump(mode='json')
        )


@router.get("/status/{session_id}", summary="获取会话状态")
async def get_session_status(
    session_id: str,
    services: dict = Depends(get_services)
):
    """获取流式会话的状态信息"""
    try:
        stream_processor = services["stream_processor"]

        # 获取会话信息
        session_info = await stream_processor.get_session_info(session_id)

        if session_info:
            return {
                "status": "success",
                "data": session_info
            }
        else:
            return {
                "status": "error",
                "message": "会话不存在",
                "data": None
            }

    except Exception as e:
        logger.error(f"获取会话状态错误 (session: {session_id}): {str(e)}")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                status="error",
                message="获取状态失败",
                error_code="SESSION_STATUS_FAILED",
                details={"error": str(e), "session_id": session_id}
            ).model_dump(mode='json')
        )


@router.get("/stats", summary="获取流式处理统计")
async def get_stream_stats(services: dict = Depends(get_services)):
    """获取流式处理的统计信息"""
    try:
        stream_processor = services["stream_processor"]

        active_sessions = await stream_processor.get_active_sessions_count()

        return {
            "status": "success",
            "data": {
                "active_sessions": active_sessions,
                "max_sessions": 10  # 可以从配置中获取
            }
        }

    except Exception as e:
        logger.error(f"获取流式统计错误: {str(e)}")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                status="error",
                message="获取统计失败",
                error_code="STREAM_STATS_FAILED",
                details={"error": str(e)}
            ).model_dump(mode='json')
        )
