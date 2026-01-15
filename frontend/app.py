import gradio as gr
import requests
import json
import base64
import io
import time
import asyncio
import websockets
from typing import Optional, Dict, Any, Union, Tuple
import numpy as np

import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from server.config import settings
from server.utils.logger import get_logger

logger = get_logger(__name__)


class VoiceEngineFrontend:
    """Voice Engine Gradio前端"""

    def __init__(self, api_base_url: str = None):
        self.api_base_url = api_base_url or f"http://localhost:{settings.port}/api/v1"
        self.websocket_url = f"ws://localhost:{settings.port}/api/v1/realtime"
        self.current_session: Optional[str] = None
        self.is_recording = False

    def call_api(self, endpoint: str, method: str = "POST", data: Dict = None, files: Dict = None) -> Dict:
        """调用后端API"""
        try:
            url = f"{self.api_base_url}{endpoint}"

            if method == "POST":
                if files:
                    response = requests.post(url, data=data, files=files, timeout=60)
                else:
                    response = requests.post(url, json=data, timeout=60)
            else:
                response = requests.get(url, timeout=10)

            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as e:
            logger.error(f"API调用失败: {endpoint}, 错误: {str(e)}")
            raise gr.Error(f"API调用失败: {str(e)}")

    async def recognize_file(self, audio_file: str, language: str, use_itn: bool,
                           vad_enabled: bool, emotion_detection: bool, event_detection: bool) -> str:
        """文件识别"""
        if not audio_file:
            raise gr.Error("请选择音频文件")

        try:
            # 读取文件
            with open(audio_file, "rb") as f:
                file_data = f.read()

            # 准备请求数据
            files = {"file": ("audio.wav", file_data, "audio/wav")}
            data = {
                "language": language,
                "use_itn": use_itn,
                "vad_enabled": vad_enabled,
                "emotion_detection": emotion_detection,
                "event_detection": event_detection
            }

            # 调用API
            result = self.call_api("/asr/file", data=data, files=files)

            if result["status"] == "success":
                asr_result = result["data"]
                text = asr_result["text"]
                confidence = asr_result["confidence"]
                emotion = asr_result["emotion"]
                events = ", ".join(asr_result["events"]) if asr_result["events"] else "无"

                # 格式化输出
                output = f"🎤 识别结果:\n{text}\n\n"
                output += f"📊 置信度: {confidence:.2f}\n"
                output += f"😊 情感: {emotion or '未知'}\n"
                output += f"🎵 事件: {events}\n"
                output += f"🌍 语言: {asr_result['language']}"

                return output
            else:
                raise gr.Error(f"识别失败: {result.get('message', '未知错误')}")

        except Exception as e:
            logger.error(f"文件识别失败: {str(e)}")
            raise gr.Error(f"文件识别失败: {str(e)}")

    async def start_recording(self, language: str, use_itn: bool, vad_enabled: bool,
                            emotion_detection: bool, event_detection: bool, 
                            vad_threshold: float = 0.5, vad_silence: int = 500) -> str:
        """开始录音识别"""
        try:
            # 创建流式会话
            config = {
                "language": language,
                "use_itn": use_itn,
                "vad_enabled": vad_enabled,
                "emotion_detection": emotion_detection,
                "event_detection": event_detection,
                "chunk_size": 600,
                "merge_vad": True,
                "merge_length_s": 15,
                "vad_threshold": vad_threshold,
                "vad_min_silence_duration_ms": vad_silence
            }

            result = self.call_api("/stream/start", data={"session_id": "gradio_session", "config": config})

            if result["status"] == "success":
                self.current_session = result["data"]["session_id"]
                self.is_recording = True
                return "🎙️ 录音已开始，请说话..."
            else:
                raise gr.Error("开始录音失败")

        except Exception as e:
            logger.error(f"开始录音失败: {str(e)}")
            raise gr.Error(f"开始录音失败: {str(e)}")

    async def start_recording_session(self, language: str, use_itn: bool, vad_enabled: bool,
                                     emotion_detection: bool, event_detection: bool) -> str:
        """开始录音会话（准备阶段）"""
        try:
            logger.info(f"[前端] 开始创建录音会话 - 当前会话: {self.current_session}")
            
            # 创建流式会话
            config = {
                "language": language,
                "use_itn": use_itn,
                "vad_enabled": vad_enabled,
                "emotion_detection": emotion_detection,
                "event_detection": event_detection,
                "chunk_size": 600,
                "merge_vad": True,
                "merge_length_s": 15
            }

            result = self.call_api("/stream/start", data={"session_id": "gradio_session", "config": config})
            logger.info(f"[前端] 创建会话API响应: {result}")

            if result["status"] == "success":
                self.current_session = result["data"]["session_id"]
                self.is_recording = True
                logger.info(f"[前端] 会话创建成功: {self.current_session}, 录音状态: {self.is_recording}")
                return f"🎙️ 录音会话已创建 (ID: {self.current_session[:8]}...)，请点击录音按钮开始录音..."
            else:
                logger.error(f"[前端] 创建会话失败: {result}")
                raise gr.Error("开始录音失败")

        except Exception as e:
            logger.error(f"[前端] 开始录音失败: {str(e)}", exc_info=True)
            return f"❌ 开始录音失败: {str(e)}"

    async def process_recorded_audio(self, audio_input: Optional[Union[np.ndarray, Tuple[int, np.ndarray]]],
                                    language: str, use_itn: bool, vad_enabled: bool,
                                    emotion_detection: bool, event_detection: bool) -> str:
        """处理录音完成后的音频（简化版，不需要会话）"""
        logger.info(f"[前端] process_recorded_audio 被调用")
        
        if audio_input is None:
            logger.warning("[前端] 音频输入为空")
            return ""

        try:
            # 处理 Gradio 6.0 的音频输入格式
            if isinstance(audio_input, tuple):
                sample_rate, audio_data = audio_input
                audio_array = audio_data
                logger.info(f"[前端] 音频格式: tuple, sample_rate: {sample_rate}, shape: {audio_data.shape}")
            else:
                sample_rate = 16000
                audio_array = audio_input
                logger.info(f"[前端] 音频格式: numpy, shape: {audio_array.shape}")

            # 确保是 numpy 数组
            if not isinstance(audio_array, np.ndarray):
                logger.error(f"[前端] 音频格式错误: {type(audio_array)}")
                return "❌ 音频格式错误"

            # 处理多维数组
            if len(audio_array.shape) > 1:
                audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()
                logger.info(f"[前端] 处理多维数组后 shape: {audio_array.shape}")

            audio_array = audio_array.flatten()
            
            # 检查音频数据（原始）
            audio_max_raw = np.max(np.abs(audio_array)) if len(audio_array) > 0 else 0
            audio_rms_raw = np.sqrt(np.mean(audio_array ** 2)) if len(audio_array) > 0 else 0
            logger.info(f"[前端] 原始音频统计 - 长度: {len(audio_array)}, sample_rate: {sample_rate}, 最大绝对值: {audio_max_raw:.4f}, RMS: {audio_rms_raw:.4f}")

            if len(audio_array) == 0:
                logger.warning("[前端] 音频数组为空")
                return ""

            # 只处理格式转换，不做归一化（保持原始音量）
            # Gradio返回的可能是int16格式（范围-32768到32767）或float32格式（范围-1到1）
            if audio_max_raw > 1.0:
                # 如果是int16格式，转换为float32（范围-1到1），但不做额外的归一化
                audio_array = audio_array.astype(np.float32) / 32768.0
                logger.info(f"[前端] 检测到int16格式，转换为float32（保持原始音量）")
            else:
                # 如果已经是float32格式，确保类型正确
                audio_array = audio_array.astype(np.float32)
                logger.info(f"[前端] 已是float32格式，保持原始音量")
            
            # 不在这里重采样，让funasr-onnx自己处理采样率（避免前端重采样耗时）
            # funasr-onnx内部会使用librosa.load自动处理采样率
            logger.info(f"[前端] 保持原始采样率: {sample_rate}Hz，让funasr-onnx处理")
            
            # 最终检查
            audio_max = np.max(np.abs(audio_array)) if len(audio_array) > 0 else 0
            audio_rms = np.sqrt(np.mean(audio_array ** 2)) if len(audio_array) > 0 else 0
            logger.info(f"[前端] 处理后音频统计 - 长度: {len(audio_array)}, sample_rate: {sample_rate}, 最大绝对值: {audio_max:.4f}, RMS: {audio_rms:.4f}")

            # 转换为int16字节
            audio_array = np.clip(audio_array, -1.0, 1.0)
            audio_bytes = (audio_array * 32767).astype(np.int16).tobytes()
            logger.info(f"[前端] 音频字节长度: {len(audio_bytes)} bytes ({len(audio_bytes)//2} samples)")

            # 将音频数据转换为WAV格式（用于文件识别API）
            # 使用原始采样率，funasr-onnx会自动处理重采样
            import wave
            import io
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, 'wb') as wav_file:
                wav_file.setnchannels(1)  # 单声道
                wav_file.setsampwidth(2)   # 16位 = 2字节
                wav_file.setframerate(sample_rate)  # 使用原始采样率
                wav_file.writeframes(audio_bytes)
            wav_data = wav_buffer.getvalue()
            logger.info(f"[前端] WAV文件大小: {len(wav_data)} bytes, 采样率: {sample_rate}Hz")

            # 使用文件识别API（一次性识别完整音频，而不是流式识别）
            logger.info(f"[前端] 使用文件识别API处理完整音频")
            files = {"file": ("recording.wav", wav_data, "audio/wav")}
            data = {
                "language": language,
                "use_itn": use_itn,
                "vad_enabled": vad_enabled,
                "emotion_detection": emotion_detection,
                "event_detection": event_detection
            }
            
            result = self.call_api("/asr/file", data=data, files=files)
            logger.info(f"[前端] 文件识别响应: {result}")

            if result["status"] == "success" and "data" in result:
                asr_result = result["data"]
                text = asr_result.get("text", "")
                confidence = asr_result.get("confidence", 0.0)
                emotion = asr_result.get("emotion")
                events = ", ".join(asr_result.get("events", [])) if asr_result.get("events") else "无"

                output = f"🎤 录音识别结果:\n{text}\n\n"
                output += f"📊 置信度: {confidence:.2f}\n"
                output += f"😊 情感: {emotion or '未知'}\n"
                output += f"🎵 事件: {events}\n"
                output += f"🌍 语言: {asr_result.get('language', 'auto')}"

                return output
            else:
                return "🎤 录音已处理，无识别结果"

        except Exception as e:
            logger.error(f"处理录音音频失败: {str(e)}")
            return f"❌ 处理失败: {str(e)}"

    async def stop_recording(self) -> str:
        """停止录音识别"""
        logger.info(f"[前端] stop_recording 被调用 - 当前会话: {self.current_session}, 录音状态: {self.is_recording}")
        
        if not self.current_session:
            logger.error(f"[前端] 停止录音失败 - 没有活跃会话: {self.current_session}")
            return "❌ 未找到活跃的录音会话"

        try:
            # 结束会话
            logger.info(f"[前端] 调用结束会话API: {self.current_session}")
            result = self.call_api("/stream/end", data={"session_id": self.current_session})
            logger.info(f"[前端] 结束会话响应: {result}")

            self.is_recording = False
            session_id = self.current_session
            self.current_session = None
            logger.info(f"[前端] 会话已清理 - session_id: {session_id}")

            if result["status"] == "success" and "data" in result:
                asr_result = result["data"]
                text = asr_result["text"]
                confidence = asr_result["confidence"]
                emotion = asr_result["emotion"]
                events = ", ".join(asr_result["events"]) if asr_result["events"] else "无"

                output = f"🎤 录音识别结果:\n{text}\n\n"
                output += f"📊 置信度: {confidence:.2f}\n"
                output += f"😊 情感: {emotion or '未知'}\n"
                output += f"🎵 事件: {events}\n"
                output += f"🌍 语言: {asr_result['language']}"

                return output
            else:
                return "🎤 录音已停止，无识别结果"

        except Exception as e:
            logger.error(f"停止录音失败: {str(e)}")
            return f"❌ 停止录音失败: {str(e)}"

    def clear_recording(self) -> tuple:
        """清空录音结果"""
        return "", None

    async def realtime_recognize(self, audio_input: Optional[Union[np.ndarray, Tuple[int, np.ndarray]]], language: str,
                                use_itn: bool, vad_enabled: bool, vad_threshold: float, vad_silence: int) -> str:
        """实时语音识别"""
        logger.info(f"[前端] realtime_recognize 被调用 - 当前会话: {self.current_session}")
        
        if audio_input is None:
            logger.debug("[前端] 实时识别 - 音频输入为空")
            return "请开始录音..."
        
        # ... (rest of the code needs to be careful with args)

        try:
            # 处理 Gradio 6.0 的音频输入格式
            # 可能是 numpy 数组或 (sample_rate, audio_data) 元组
            if isinstance(audio_input, tuple):
                sample_rate, audio_data = audio_input
                audio_array = audio_data
                logger.info(f"[前端] 实时识别 - tuple格式, sample_rate: {sample_rate}, shape: {audio_data.shape}")
            else:
                sample_rate = 16000  # 默认采样率
                audio_array = audio_input
                logger.info(f"[前端] 实时识别 - numpy格式, shape: {audio_array.shape}")

            # 确保是 numpy 数组
            if not isinstance(audio_array, np.ndarray):
                logger.error(f"[前端] 实时识别 - 音频格式错误: {type(audio_array)}")
                return "❌ 音频格式错误"

            # 处理多维数组（如果是立体声，取第一个通道）
            if len(audio_array.shape) > 1:
                audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()

            # 确保是一维数组
            audio_array = audio_array.flatten()
            
            # 检查原始音频数据
            audio_max_raw = np.max(np.abs(audio_array)) if len(audio_array) > 0 else 0
            audio_rms_raw = np.sqrt(np.mean(audio_array ** 2)) if len(audio_array) > 0 else 0
            logger.info(f"[前端] 实时识别 - 原始音频统计: 长度={len(audio_array)}, sample_rate={sample_rate}, max={audio_max_raw:.4f}, rms={audio_rms_raw:.4f}")

            # 检查数组是否为空
            if len(audio_array) == 0:
                logger.warning("[前端] 实时识别 - 音频数组为空")
                return "🎤 等待音频数据..."

            # 只处理格式转换，不做归一化（保持原始音量）
            if audio_max_raw > 1.0:
                # 如果是int16格式，转换为float32（范围-1到1），但不做额外的归一化
                audio_array = audio_array.astype(np.float32) / 32768.0
                logger.info(f"[前端] 实时识别 - 检测到int16格式，转换为float32（保持原始音量）")
            else:
                # 如果已经是float32格式，确保类型正确
                audio_array = audio_array.astype(np.float32)
                logger.info(f"[前端] 实时识别 - 已是float32格式，保持原始音量")
            
            # 重采样到16000Hz（如果需要）
            if sample_rate != 16000:
                import librosa
                logger.info(f"[前端] 实时识别 - 重采样: {sample_rate}Hz -> 16000Hz")
                audio_array = librosa.resample(audio_array, orig_sr=sample_rate, target_sr=16000)
                sample_rate = 16000
            
            # 最终检查
            audio_max = np.max(np.abs(audio_array)) if len(audio_array) > 0 else 0
            audio_rms = np.sqrt(np.mean(audio_array ** 2)) if len(audio_array) > 0 else 0
            logger.info(f"[前端] 实时识别 - 处理后音频统计: 长度={len(audio_array)}, sample_rate={sample_rate}, max={audio_max:.4f}, rms={audio_rms:.4f}")

            # 转换为int16字节
            audio_array = np.clip(audio_array, -1.0, 1.0)
            audio_bytes = (audio_array * 32767).astype(np.int16).tobytes()
            logger.info(f"[前端] 实时识别 - 音频字节长度: {len(audio_bytes)} bytes")

            # 如果有活跃会话，继续处理
            if self.current_session:
                logger.info(f"[前端] 实时识别 - 发送音频到会话: {self.current_session}")
                # 发送音频数据
                result = self.call_api("/stream/audio", data={
                    "session_id": self.current_session,
                    "audio_data": base64.b64encode(audio_bytes).decode('utf-8')  # 使用base64编码
                })

                if result["status"] == "success" and "data" in result:
                    asr_result = result["data"]
                    text = asr_result["text"]
                    confidence = asr_result.get("confidence", 0.0)
                    is_vad_end = result.get("is_vad_end", False)
                    status_icon = "✅" if is_vad_end else "🎤"
                    return f"{status_icon} {text} (置信度: {confidence:.2f})"
                else:
                    return "🎤 处理中..."
            else:
                # 开始新会话
                return await self.start_recording(language, use_itn, vad_enabled, True, True, vad_threshold, vad_silence)

        except Exception as e:
            logger.error(f"实时识别失败: {str(e)}")
            return f"❌ 实时识别失败: {str(e)}"

    async def process_recording_audio(self, audio_input: Optional[Union[np.ndarray, Tuple[int, np.ndarray]]], language: str,
                                    use_itn: bool, vad_enabled: bool, emotion_detection: bool,
                                    event_detection: bool) -> str:
        """处理录音音频数据"""
        if audio_input is None:
            return ""

        try:
            # 处理 Gradio 6.0 的音频输入格式
            # 可能是 numpy 数组或 (sample_rate, audio_data) 元组
            if isinstance(audio_input, tuple):
                sample_rate, audio_data = audio_input
                audio_array = audio_data
            else:
                sample_rate = 16000  # 默认采样率
                audio_array = audio_input

            # 确保是 numpy 数组
            if not isinstance(audio_array, np.ndarray):
                return ""

            # 处理多维数组（如果是立体声，取第一个通道）
            if len(audio_array.shape) > 1:
                audio_array = audio_array[:, 0] if audio_array.shape[1] > 0 else audio_array.flatten()

            # 确保是一维数组
            audio_array = audio_array.flatten()

            # 检查数组是否为空
            if len(audio_array) == 0:
                return ""

            # 确保数据范围在-1到1之间，然后转换为int16
            audio_array = np.clip(audio_array, -1.0, 1.0)
            audio_bytes = (audio_array * 32767).astype(np.int16).tobytes()

            # 如果有活跃会话，继续处理
            if self.current_session:
                # 发送音频数据
                result = self.call_api("/stream/audio", data={
                    "session_id": self.current_session,
                    "audio_data": base64.b64encode(audio_bytes).decode('utf-8')  # 使用base64编码
                })

                if result["status"] == "success" and "data" in result:
                    asr_result = result["data"]
                    text = asr_result["text"]
                    confidence = asr_result.get("confidence", 0.0)
                    return f"🎤 实时识别: {text} (置信度: {confidence:.2f})"
                else:
                    return "🎤 录音中..."
            else:
                return "请先点击开始录音"

        except Exception as e:
            logger.error(f"录音音频处理失败: {str(e)}")
            return f"❌ 处理失败: {str(e)}"

    def create_interface(self) -> gr.Blocks:
        """创建Gradio界面"""
        with gr.Blocks(
            title="Voice Engine - 语音识别"
        ) as interface:

            gr.HTML("""
            <div class="title">🎤 Voice Engine</div>
            <div class="subtitle">多语言语音识别 - 支持实时流式识别、情感检测和事件识别</div>
            """)

            with gr.Tabs():

                # 文件识别标签页
                with gr.TabItem("📁 文件识别", id="file_tab"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.HTML("""
                            <h3>📤 上传音频文件</h3>
                            <p>支持格式: WAV, MP3, M4A, FLAC</p>
                            <p>最大大小: 100MB</p>
                            """)

                            file_input = gr.File(
                                label="选择音频文件",
                                file_types=["audio"],
                                type="filepath"
                            )

                            with gr.Accordion("⚙️ 高级设置", open=False):
                                language_file = gr.Dropdown(
                                    choices=["auto", "zh", "en", "yue", "ja", "ko", "nospeech"],
                                    value="auto",
                                    label="语言"
                                )
                                use_itn_file = gr.Checkbox(value=True, label="逆文本正则化")
                                vad_enabled_file = gr.Checkbox(value=True, label="启用VAD")
                                emotion_detection_file = gr.Checkbox(value=True, label="情感识别")
                                event_detection_file = gr.Checkbox(value=True, label="事件检测")

                            recognize_file_btn = gr.Button(
                                "🎯 开始识别",
                                variant="primary",
                                size="lg"
                            )

                        with gr.Column(scale=1):
                            gr.HTML("""
                            <h3>📊 识别结果</h3>
                            """)

                            file_output = gr.Textbox(
                                label="识别结果",
                                lines=10
                            )

                    # 连接事件
                    recognize_file_btn.click(
                        self.recognize_file,
                        inputs=[
                            file_input, language_file, use_itn_file, vad_enabled_file,
                            emotion_detection_file, event_detection_file
                        ],
                        outputs=file_output
                    )

                # 录音识别标签页
                with gr.TabItem("🎙️ 录音识别", id="record_tab"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.HTML("""
                            <h3>🎤 实时录音识别</h3>
                            <p>点击录音按钮开始录音，实时显示音频波形</p>
                            <p>识别结果会实时显示</p>
                            """)

                            # 音频录音组件 - 显示实时波形
                            audio_recorder = gr.Audio(
                                sources=["microphone"],
                                type="numpy",
                                label="🎵 录音与波形显示",
                                waveform_options=gr.WaveformOptions(
                                    waveform_color="#2563eb",
                                    show_recording_waveform=True
                                ),
                                interactive=True,  # 允许用户录音
                                streaming=False  # 不使用流式，录音完成后一次性处理
                            )

                            with gr.Accordion("⚙️ 高级设置", open=False):
                                language_record = gr.Dropdown(
                                    choices=["auto", "zh", "en", "yue", "ja", "ko", "nospeech"],
                                    value="auto",
                                    label="语言"
                                )
                                use_itn_record = gr.Checkbox(value=True, label="逆文本正则化")
                                vad_enabled_record = gr.Checkbox(value=True, label="启用VAD")
                                emotion_detection_record = gr.Checkbox(value=True, label="情感识别")
                                event_detection_record = gr.Checkbox(value=True, label="事件检测")

                            with gr.Row():
                                clear_record_btn = gr.Button("🗑️ 清空", variant="secondary")

                        with gr.Column(scale=1):
                            gr.HTML("""
                            <h3>📊 录音结果</h3>
                            """)

                            record_output = gr.Textbox(
                                label="识别结果",
                                lines=10
                            )

                    # 连接事件
                    # 录音完成后自动处理音频（简化版，不需要会话）
                    audio_recorder.change(
                        self.process_recorded_audio,
                        inputs=[
                            audio_recorder, language_record, use_itn_record, vad_enabled_record,
                            emotion_detection_record, event_detection_record
                        ],
                        outputs=record_output
                    )

                    clear_record_btn.click(
                        self.clear_recording,
                        outputs=[record_output, audio_recorder]
                    )

                # 实时流式标签页
                with gr.TabItem("🌊 实时流式", id="stream_tab"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.HTML("""
                            <h3>🎯 实时语音识别</h3>
                            <p>按住说话按钮进行实时识别</p>
                            <p>支持连续对话</p>
                            """)

                            with gr.Accordion("⚙️ 设置", open=False):
                                language_stream = gr.Dropdown(
                                    choices=["auto", "zh", "en", "yue", "ja", "ko", "nospeech"],
                                    value="auto",
                                    label="语言"
                                )
                                use_itn_stream = gr.Checkbox(value=True, label="逆文本正则化")
                                vad_enabled_stream = gr.Checkbox(value=True, label="启用VAD")
                                with gr.Row():
                                    vad_threshold = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.05, label="VAD阈值")
                                    vad_silence = gr.Slider(minimum=100, maximum=2000, value=500, step=100, label="静音检测(ms)")

                            # 实时音频输入
                            audio_input = gr.Audio(
                                sources=["microphone"],
                                type="numpy",
                                label="按住说话",
                                streaming=True
                            )

                        with gr.Column(scale=1):
                            gr.HTML("""
                            <h3>📊 实时结果</h3>
                            """)

                            stream_output = gr.Textbox(
                                label="识别结果",
                                lines=8
                            )

                    # 连接事件
                    audio_input.stream(
                        self.realtime_recognize,
                        inputs=[audio_input, language_stream, use_itn_stream, vad_enabled_stream, vad_threshold, vad_silence],
                        outputs=stream_output
                    )

                # 关于标签页
                with gr.TabItem("ℹ️ 关于", id="about_tab"):
                    gr.HTML("""
                    <div style="text-align: center; padding: 2em;">
                        <h2>🎤 Voice Engine v1.0.0</h2>
                        <p style="font-size: 1.2em; color: #64748b; margin: 1em 0;">
                            基于SenseVoice模型的多语言语音识别服务
                        </p>

                        <div style="text-align: left; max-width: 800px; margin: 2em auto;">
                            <h3>✨ 主要特性</h3>
                            <ul style="text-align: left;">
                                <li>🚀 <strong>高性能识别</strong>: 基于SenseVoice-Small模型，支持多种语言</li>
                                <li>🎯 <strong>实时流式</strong>: 支持实时音频流处理，延迟低至600ms</li>
                                <li>😊 <strong>情感识别</strong>: 检测说话人的情绪状态</li>
                                <li>🎵 <strong>事件检测</strong>: 识别音乐、掌声、笑声等多种音频事件</li>
                                <li>🌍 <strong>多语言支持</strong>: 中文、英文、粤语、日语、韩语</li>
                                <li>📊 <strong>完整API</strong>: 提供RESTful API和WebSocket接口</li>
                            </ul>

                            <h3>🛠️ 技术栈</h3>
                            <ul style="text-align: left;">
                                <li><strong>后端</strong>: FastAPI, Uvicorn</li>
                                <li><strong>语音处理</strong>: FunASR, SenseVoice, PyTorch</li>
                                <li><strong>前端</strong>: Gradio</li>
                                <li><strong>音频处理</strong>: Torchaudio, Librosa</li>
                            </ul>

                            <h3>📚 相关链接</h3>
                            <ul style="text-align: left;">
                                <li><a href="https://github.com/FunAudioLLM/SenseVoice" target="_blank">SenseVoice项目</a></li>
                                <li><a href="https://github.com/modelscope/FunASR" target="_blank">FunASR框架</a></li>
                                <li><a href="/docs" target="_blank">API文档</a></li>
                            </ul>
                        </div>
                    </div>
                    """)

        return interface

    def launch(self, share: bool = False, server_port: int = None):
        """启动Gradio应用"""
        interface = self.create_interface()

        port = server_port or settings.frontend_port

        logger.info(f"启动Gradio前端 - 端口: {port}")

        interface.launch(
            server_name="0.0.0.0",
            server_port=port,
            share=share,
            show_error=True,
            favicon_path=None,
            theme=gr.themes.Soft(),
            css="""
            .gradio-container {
                max-width: 1200px;
                margin: auto;
            }
            .title {
                text-align: center;
                color: #2563eb;
                font-size: 2.5em;
                font-weight: bold;
                margin-bottom: 1em;
            }
            .subtitle {
                text-align: center;
                color: #64748b;
                font-size: 1.2em;
                margin-bottom: 2em;
            }
            """
        )


def main():
    """主函数"""
    frontend = VoiceEngineFrontend()
    frontend.launch()


if __name__ == "__main__":
    main()
