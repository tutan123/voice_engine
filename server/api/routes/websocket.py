import json
import asyncio
from typing import Optional
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends
from fastapi.responses import JSONResponse

from ...models.request_models import RealtimeConfig
from ...models.response_models import StreamResponse, ErrorResponse
from ...api.dependencies import get_services_no_auth
from ...utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["WebSocket"])


@router.websocket("/realtime")
async def realtime_asr_websocket(
    websocket: WebSocket,
    services: dict = Depends(get_services_no_auth)
):
    """
    实时语音识别WebSocket端点

    消息格式:
    1. JSON 文本消息 (控制消息):
       - {"type": "start", "config": {"sample_rate": 48000, ...}} - 开始会话
       - {"type": "end"} - 结束会话
    2. Binary 二进制消息 (PCM音频数据):
       - 直接发送 int16 PCM 原始数据，将自动使用 start 中指定的采样率

    服务端发送:
    - {"status": "started", "session_id": "..."} - 会话开始确认
    - {"status": "result", "text": "...", "is_final": false, ...} - 识别结果
    - {"status": "ended", "final_result": {...}} - 会话结束
    - {"status": "error", "message": "..."} - 错误信息
    """
    await websocket.accept()
    logger.info("WebSocket连接已建立")

    stream_processor = services["stream_processor"]
    session_id: Optional[str] = None
    config: Optional[RealtimeConfig] = None
    sample_rate: int = 16000  # 默认采样率

    try:
        while True:
            # 等待接收消息 (文本或二进制)
            message = await websocket.receive()
            
            if "text" in message:
                # 处理文本 JSON 消息
                try:
                    data = json.loads(message["text"])
                    message_type = data.get("type")

                    if message_type == "start":
                        config_data = data.get("config", {})
                        sample_rate = config_data.get("sample_rate", 16000)
                        config = RealtimeConfig(**config_data)
                        
                        session_id = await stream_processor.create_session(config)
                        await websocket.send_json({
                            "status": "started",
                            "session_id": session_id,
                            "sample_rate": sample_rate,
                            "message": f"实时会话已开始，采样率: {sample_rate}Hz"
                        })
                        logger.info(f"WebSocket会话开始: {session_id}, 采样率: {sample_rate}")

                    elif message_type == "end":
                        if session_id:
                            final_result = await stream_processor.end_session(session_id)
                            await websocket.send_json({
                                "status": "ended",
                                "final_result": final_result.model_dump(mode='json') if final_result else None
                            })
                        logger.info(f"WebSocket会话已重置 (保持连接): {session_id}")
                        session_id = None
                        # 原理修复：这里绝对不能 break，必须保持循环以监听下一次录音

                    elif message_type == "audio":
                        # 处理封装在 JSON 里的 base64 音频 (兼容模式)
                        if not session_id:
                            await websocket.send_json({"status": "error", "message": "请先发送 start 消息"})
                            continue
                        
                        import base64
                        audio_data = base64.b64decode(data.get("data", ""))
                        result = await stream_processor.process_audio_chunk(session_id, audio_data, sample_rate=sample_rate)
                        if result:
                            await websocket.send_json({"status": "result", "data": result.model_dump(mode='json')})

                except Exception as e:
                    logger.error(f"处理文本消息失败: {str(e)}")
                    await websocket.send_json({"status": "error", "message": str(e)})

            elif "bytes" in message:
                # 处理二进制 PCM 消息 (推荐方式，性能最高)
                if not session_id:
                    # 如果没收到 start 就发了数据，自动创建一个默认会话
                    try:
                        # 尝试从 URL 参数或默认配置获取配置
                        config = RealtimeConfig()
                        session_id = await stream_processor.create_session(config)
                        logger.info(f"二进制数据触发自动创建会话: {session_id}, 默认采样率: {sample_rate}")
                    except Exception as e:
                        logger.error(f"自动创建会话失败: {str(e)}")
                        continue

                try:
                    audio_data = message["bytes"]
                    # 直接使用当前设置的 sample_rate (默认16000，除非之前被 start 消息修改过)
                    result = await stream_processor.process_audio_chunk(session_id, audio_data, sample_rate=sample_rate)
                    
                    if result and result.text:
                        await websocket.send_json({
                            "status": "result",
                            "text": result.text,
                            "data": result.model_dump(mode='json')
                        })
                except Exception as e:
                    logger.error(f"处理二进制音频失败: {str(e)}")
                    await websocket.send_json({"status": "error", "message": str(e)})

    except WebSocketDisconnect:
        logger.info(f"WebSocket断开连接: {session_id if session_id else '未建立会话'}")
    except Exception as e:
        logger.error(f"WebSocket发生错误: {str(e)}")
    finally:
        if session_id:
            try:
                await stream_processor.end_session(session_id)
            except:
                pass
