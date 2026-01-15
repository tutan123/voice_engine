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
                        # ... (之前的清理代码)
                        config_data = data.get("config", {})
                        
                        # 重点：如果客户端没传 channels，我们根据 Godot 的常用情况默认给 2
                        sample_rate = config_data.get("sample_rate", 16000)
                        if "channels" not in config_data:
                            config_data["channels"] = 2 # 强制适配 Godot 的立体声
                        
                        config = RealtimeConfig(**config_data)
                        
                        session_id = await stream_processor.create_session(config)
                        await websocket.send_json({
                            "status": "started",
                            "session_id": session_id,
                            "sample_rate": sample_rate,
                            "channels": config.channels,
                            "sample_width": config.sample_width,
                            "message": f"实时会话已开始，采样率: {sample_rate}Hz, 通道: {config.channels}"
                        })
                        logger.info(f"✅ WebSocket会话正式开始: {session_id}, 配置: SR={sample_rate}, CH={config.channels}, Width={config.sample_width}")

                    elif message_type == "audio_config":
                        # 处理来自客户端（如 Godot）的音频配置更新
                        new_sr = data.get("sample_rate")
                        new_ch = data.get("channels")
                        new_sw = data.get("sample_width")
                        
                        if new_sr: sample_rate = new_sr
                        
                        if session_id:
                            session = stream_processor.sessions.get(session_id)
                            if session:
                                if new_sr: session.config.sample_rate = new_sr
                                if new_ch: session.config.channels = new_ch
                                if new_sw: session.config.sample_width = new_sw
                                logger.info(f"🔄 会话 {session_id} 配置实时更新: SR={new_sr}, CH={new_ch}, Width={new_sw}")
                        else:
                            logger.info(f"📝 收到预配置信息 (会话尚未开始): SR={new_sr}, CH={new_ch}, Width={new_sw}")

                        await websocket.send_json({
                            "status": "config_updated",
                            "sample_rate": sample_rate,
                            "channels": new_ch if new_ch else 1
                        })

                    elif message_type == "end":
                        if session_id:
                            final_result = await stream_processor.end_session(session_id)
                            await websocket.send_json({
                                "status": "ended",
                                "final_result": final_result.model_dump(mode='json') if final_result else None
                            })
                        logger.info(f"WebSocket会话已重置 (保持连接): {session_id}")
                        session_id = None
                        # 保持循环以监听下一次录音
                        continue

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
                    # 记录接收到的原始二进制大小
                    # logger.debug(f"收到二进制数据块: {len(audio_data)} bytes")
                    
                    # 直接使用当前设置的 sample_rate
                    result = await stream_processor.process_audio_chunk(session_id, audio_data, sample_rate=sample_rate)
                    
                    if result:
                        # 检查是否有 VAD 事件信息
                        is_vad_end = False
                        if result.metadata and result.metadata.get("is_vad_end"):
                            is_vad_end = True
                            
                        await websocket.send_json({
                            "status": "result",
                            "text": result.text,
                            "is_vad_end": is_vad_end,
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
