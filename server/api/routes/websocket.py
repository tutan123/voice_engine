import json
import asyncio
from typing import Optional
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends
from fastapi.responses import JSONResponse

from ...models.request_models import RealtimeConfig
from ...models.response_models import StreamResponse, ErrorResponse
from ...api.dependencies import get_services
from ...utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["WebSocket"])


@router.websocket("/realtime")
async def realtime_asr_websocket(
    websocket: WebSocket,
    services: dict = Depends(get_services)
):
    """
    实时语音识别WebSocket端点

    消息格式:
    客户端发送:
    - {"type": "start", "config": {...}} - 开始会话
    - {"type": "audio", "data": "base64音频数据"} - 发送音频
    - {"type": "end"} - 结束会话

    服务端发送:
    - {"status": "started", "session_id": "..."} - 会话开始确认
    - {"status": "result", "data": {...}} - 识别结果
    - {"status": "ended", "final_result": {...}} - 会话结束
    - {"status": "error", "message": "..."} - 错误信息
    """
    await websocket.accept()
    logger.info("WebSocket连接已建立")

    stream_processor = services["stream_processor"]
    session_id: Optional[str] = None
    config: Optional[RealtimeConfig] = None

    try:
        while True:
            # 接收消息
            try:
                message = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                data = json.loads(message)
                message_type = data.get("type")

            except asyncio.TimeoutError:
                # 超时检查会话状态
                if session_id:
                    session_info = await stream_processor.get_session_info(session_id)
                    if session_info and not session_info["is_active"]:
                        await websocket.send_json({
                            "status": "ended",
                            "message": "会话已过期"
                        })
                        break
                continue

            except json.JSONDecodeError:
                await websocket.send_json({
                    "status": "error",
                    "message": "无效的JSON格式"
                })
                continue

            # 处理不同类型的消息
            if message_type == "start":
                # 开始会话
                try:
                    config_data = data.get("config", {})
                    config = RealtimeConfig(**config_data)

                    session_id = await stream_processor.create_session(config)

                    await websocket.send_json({
                        "status": "started",
                        "session_id": session_id,
                        "message": "实时识别会话已开始"
                    })

                    logger.info(f"WebSocket会话开始: {session_id}")

                except Exception as e:
                    logger.error(f"开始WebSocket会话失败: {str(e)}")
                    await websocket.send_json({
                        "status": "error",
                        "message": f"开始会话失败: {str(e)}"
                    })

            elif message_type == "audio":
                # 处理音频数据
                if not session_id:
                    await websocket.send_json({
                        "status": "error",
                        "message": "请先开始会话"
                    })
                    continue

                try:
                    # 获取音频数据 (假设是base64编码)
                    audio_b64 = data.get("data", "")
                    if not audio_b64:
                        continue

                    # 解码base64音频数据
                    import base64
                    audio_data = base64.b64decode(audio_b64)

                    # 处理音频块
                    result = await stream_processor.process_audio_chunk(session_id, audio_data)

                    if result:
                        await websocket.send_json({
                            "status": "result",
                            "data": result.model_dump(mode='json')
                        })

                except Exception as e:
                    logger.error(f"处理WebSocket音频数据失败: {str(e)}")
                    await websocket.send_json({
                        "status": "error",
                        "message": f"音频处理失败: {str(e)}"
                    })

            elif message_type == "end":
                # 结束会话
                if session_id:
                    try:
                        final_result = await stream_processor.end_session(session_id)

                        response_data = {
                            "status": "ended",
                            "message": "会话已结束"
                        }

                        if final_result:
                            response_data["final_result"] = final_result.model_dump(mode='json')

                        await websocket.send_json(response_data)
                        logger.info(f"WebSocket会话结束: {session_id}")

                    except Exception as e:
                        logger.error(f"结束WebSocket会话失败: {str(e)}")
                        await websocket.send_json({
                            "status": "error",
                            "message": f"结束会话失败: {str(e)}"
                        })

                session_id = None
                break

            else:
                await websocket.send_json({
                    "status": "error",
                    "message": f"未知消息类型: {message_type}"
                })

    except WebSocketDisconnect:
        logger.info("WebSocket连接已断开")
        if session_id:
            try:
                await stream_processor.end_session(session_id)
                logger.info(f"清理断开连接的会话: {session_id}")
            except Exception as e:
                logger.error(f"清理WebSocket会话失败: {str(e)}")

    except Exception as e:
        logger.error(f"WebSocket处理错误: {str(e)}")
        try:
            await websocket.send_json({
                "status": "error",
                "message": f"服务器错误: {str(e)}"
            })
        except:
            pass  # 连接可能已断开
