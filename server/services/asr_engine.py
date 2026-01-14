import time
import asyncio
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from pathlib import Path

try:
    from funasr_onnx import SenseVoiceSmall
    from funasr_onnx.utils.postprocess_utils import rich_transcription_postprocess
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    try:
        from funasr import AutoModel
        from funasr.utils.postprocess_utils import sentence_postprocess as rich_transcription_postprocess
    except ImportError:
        AutoModel = None

from ..config import settings, get_model_paths
from ..models.request_models import ASRConfig
from ..models.response_models import ASRResult, Timestamp
from ..utils.audio_utils import AudioProcessor
from ..utils.text_utils import TextProcessor
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ASREngine:
    """ASR引擎核心类 - 使用ONNX模型"""

    def __init__(self, model_path: Optional[str] = None, vad_model_path: Optional[str] = None, device: str = "cpu"):
        self.model_path = model_path or str(settings.model_path)
        self.vad_model_path = vad_model_path or str(settings.vad_model_path)
        self.device = device
        self.model = None
        self.is_loaded = False
        self.use_onnx = False

        logger.info(f"初始化ASR引擎 - 模型路径: {self.model_path}, VAD路径: {self.vad_model_path}, 设备: {device}")

    async def load_model(self) -> bool:
        """加载模型"""
        try:
            if self.is_loaded:
                return True

            logger.info("开始加载SenseVoice模型...")

            # 检查本地模型文件
            model_paths = get_model_paths()
            sensevoice_path = None
            vad_path = None
            use_onnx = False

            # 优先级：外部ONNX -> 本地ONNX -> PT模型 -> ModelScope下载
            # 检查SenseVoice模型
            if (model_paths["onnx_sensevoice"] / "model_quant.onnx").exists():
                sensevoice_path = str(model_paths["onnx_sensevoice"])
                use_onnx = True
                logger.info("使用ONNX SenseVoice模型")
            elif (model_paths["local_sensevoice"] / "model_quant.onnx").exists():
                sensevoice_path = str(model_paths["local_sensevoice"])
                use_onnx = True
                logger.info("使用本地ONNX SenseVoice模型")
            elif (model_paths["local_sensevoice"] / "model.pt").exists():
                sensevoice_path = str(model_paths["local_sensevoice"])
                logger.info("使用本地PT SenseVoice模型")
            elif Path(self.model_path).exists():
                sensevoice_path = self.model_path
                logger.info(f"使用配置路径SenseVoice模型: {self.model_path}")
            else:
                # 使用modelscope下载
                sensevoice_path = "iic/SenseVoiceSmall"
                logger.info("使用在线SenseVoice模型")

            # 检查VAD模型
            if (model_paths["onnx_vad"] / "model_quant.onnx").exists():
                vad_path = str(model_paths["onnx_vad"])
                logger.info("使用ONNX VAD模型")
            elif (model_paths["local_vad"] / "model_quant.onnx").exists():
                vad_path = str(model_paths["local_vad"])
                logger.info("使用本地ONNX VAD模型")
            elif (model_paths["local_vad"] / "model.pt").exists():
                vad_path = str(model_paths["local_vad"])
                logger.info("使用本地PT VAD模型")
            elif Path(self.vad_model_path).exists():
                vad_path = self.vad_model_path
                logger.info(f"使用配置路径VAD模型: {self.vad_model_path}")
            else:
                # 使用modelscope下载
                vad_path = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
                logger.info("使用在线VAD模型")

            # 初始化模型
            if use_onnx and ONNX_AVAILABLE:
                # 使用ONNX模型
                self.model = SenseVoiceSmall(
                    model_dir=sensevoice_path,
                    batch_size=10,
                    quantize=True,
                    device_id=0 if self.device == "cuda" else -1
                )
                self.use_onnx = True
                logger.info("使用ONNX模型进行推理")
            elif AutoModel is not None:
                # 使用PyTorch模型
                self.model = AutoModel(
                    model=sensevoice_path,
                    vad_model=vad_path,
                    trust_remote_code=True,
                    remote_code="./model.py",
                    device=self.device,
                )
                self.use_onnx = False
                logger.info("使用PyTorch模型进行推理")
            else:
                raise ImportError("无法导入funasr或funasr-onnx库")

            self.is_loaded = True
            logger.info("SenseVoice模型加载成功")
            
            # 模型预热 (Warmup)
            await self.warmup()
            
            return True

        except Exception as e:
            logger.error(f"模型加载失败: {str(e)}")
            self.is_loaded = False
            return False

    async def warmup(self):
        """模型预热：通过运行一次空/短音频推理来初始化内部状态和加速库"""
        try:
            logger.info("正在执行模型预热...")
            # 创建 1秒 的静音数据 (16000 采样率)
            dummy_audio = np.zeros(16000, dtype=np.float32)
            config = ASRConfig(language="zh")
            
            start_time = time.time()
            if self.use_onnx:
                # 预热 ONNX
                self.model(dummy_audio, language="zh", textnorm="withitn")
            else:
                # 预热 PT
                self.model.generate(input=dummy_audio, language="zh")
            
            elapsed = time.time() - start_time
            logger.info(f"模型预热完成，耗时: {elapsed:.2f}秒")
        except Exception as e:
            logger.warning(f"模型预热失败 (不影响后续使用): {str(e)}")

    async def recognize_file(self, audio_data: bytes, config: ASRConfig) -> ASRResult:
        """
        文件识别

        Args:
            audio_data: 音频字节数据（WAV/MP3等格式）
            config: 识别配置

        Returns:
            ASRResult: 识别结果
        """
        if not self.is_loaded:
            await self.load_model()

        start_time = time.time()

        try:
            import tempfile
            import os
            
            # 直接保存上传的文件到临时位置，funasr-onnx会自动处理格式
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                tmp_file.write(audio_data)
                tmp_path = tmp_file.name

            try:
                # 直接使用文件路径，funasr-onnx内部会处理音频加载
                result = await self._perform_recognition_from_file(tmp_path, config)
                
                # 计算处理时间
                processing_time = time.time() - start_time
                result.processing_time = processing_time

                logger.info(f"识别完成，处理时间: {processing_time:.2f}秒")
                return result
            finally:
                # 清理临时文件
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        except Exception as e:
            logger.error(f"文件识别失败: {str(e)}")
            raise

    async def recognize_stream_chunk(self, audio_chunk: bytes, session_cache: dict,
                                   config: ASRConfig, sample_rate: int = 16000) -> Tuple[ASRResult, bool]:
        """
        流式识别音频块

        Args:
            audio_chunk: 音频块数据（int16 PCM格式）
            session_cache: 会话缓存
            config: 识别配置
            sample_rate: 客户端发送音频的采样率

        Returns:
            Tuple[ASRResult, bool]: (识别结果, 是否为最终结果)
        """
        if not self.is_loaded:
            await self.load_model()

        try:
            # 1. 转换为 float32
            audio = AudioProcessor.pcm_to_float32(audio_chunk)
            
            # 2. 自动重采样 (如果采样率不匹配)
            if sample_rate != 16000:
                audio = AudioProcessor.resample_audio(audio, sample_rate, 16000)

            # 3. 累积音频数据
            if "audio_buffer" not in session_cache:
                session_cache["audio_buffer"] = []
                session_cache["total_samples"] = 0

            session_cache["audio_buffer"].append(audio)
            session_cache["total_samples"] += len(audio)

            # 4. 合并音频缓冲区进行识别
            combined_audio = np.concatenate(session_cache["audio_buffer"])
            
            # 5. 执行识别
            result = await self._perform_recognition(combined_audio, config)

            return result, False

        except Exception as e:
            logger.error(f"流式识别失败: {str(e)}")
            raise

    async def _perform_recognition_from_file(self, file_path: str, config: ASRConfig) -> ASRResult:
        """
        从文件路径执行语音识别（funasr-onnx会自动处理音频加载）

        Args:
            file_path: 音频文件路径
            config: 识别配置

        Returns:
            ASRResult: 识别结果
        """
        try:
            if self.use_onnx:
                # funasr-onnx可以直接接受文件路径列表
                language = config.language if config.language != "auto" else "auto"
                textnorm = "withitn" if config.use_itn else "noitn"
                
                # 直接调用，funasr-onnx内部会处理文件加载
                results = self.model([file_path], language=language, textnorm=textnorm)
                
                raw_text = results[0] if results and len(results) > 0 else ""
            else:
                # PyTorch模型处理
                raise NotImplementedError("PyTorch模型暂不支持文件路径输入")
            
            # 获取音频时长
            import librosa
            duration = librosa.get_duration(filename=file_path)
            
            return self._format_result(raw_text, config, duration)
        except Exception as e:
            logger.error(f"识别失败: {str(e)}")
            raise

    async def _perform_recognition(self, audio: np.ndarray, config: ASRConfig) -> ASRResult:
        """
        执行语音识别（从numpy数组）
        """
        try:
            # 【改进】更稳定的音频预处理
            # 1. 计算RMS（均方根）音量，比max更稳定
            rms = np.sqrt(np.mean(audio**2))
            max_val = np.max(np.abs(audio))
            
            # 2. 如果音频太安静（RMS < 0.01），可能没有有效语音，跳过识别
            if rms < 0.01:
                logger.warning(f"[后端] 音频太安静，RMS: {rms:.4f}，可能没有有效语音")
                return ASRResult(
                    text="",
                    language=config.language,
                    confidence=0.0,
                    emotion=None,
                    events=[],
                    timestamps=[]
                )
            
            # 3. 使用RMS进行音量标准化，目标RMS为0.1-0.3之间
            target_rms = 0.2  # 目标RMS值
            if rms > 0:
                # 限制增益范围，避免过度放大（1x到10x之间）
                gain = min(max(target_rms / rms, 1.0), 10.0)
                if gain > 1.1 or gain < 0.9:  # 只在需要时调整
                    audio = audio * gain
                    logger.info(f"[后端] 音频音量标准化: RMS {rms:.4f} -> {target_rms:.2f} (增益: {gain:.2f}x)")
            
            # 4. 限制峰值，防止削波
            audio = np.clip(audio, -0.95, 0.95)
            
            audio_info = f"shape: {audio.shape}, RMS: {np.sqrt(np.mean(audio**2)):.4f}, max: {np.max(np.abs(audio)):.4f}"
            logger.info(f"[后端] _perform_recognition 开始 - {audio_info}")
            
            if self.use_onnx:
                # 恢复自动识别语言逻辑
                language = config.language if config.language != "auto" else "auto"
                textnorm = "withitn" if config.use_itn else "noitn"
                
                # 执行推理
                results = self.model(audio, language=language, textnorm=textnorm)
                raw_text = results[0] if results and len(results) > 0 else ""
            else:
                # 使用PyTorch模型推理
                model_kwargs = {
                    "language": config.language,
                    "use_itn": config.use_itn,
                    "batch_size_s": config.batch_size_s,
                    "cache": {},
                }

                # VAD相关参数
                if hasattr(config, 'merge_vad'):
                    model_kwargs["merge_vad"] = config.merge_vad
                    model_kwargs["merge_length_s"] = config.merge_length_s
                if hasattr(config, 'max_single_segment_time'):
                    vad_kwargs = {"max_single_segment_time": config.max_single_segment_time}
                    model_kwargs["vad_kwargs"] = vad_kwargs

                # 执行推理
                raw_result = self.model.generate(
                    input=audio,
                    **model_kwargs
                )

                # 处理结果
                if isinstance(raw_result, list) and len(raw_result) > 0:
                    raw_text = raw_result[0].get("text", "")
                else:
                    raw_text = ""

            # 格式化结果
            duration = len(audio) / settings.sample_rate
            return self._format_result(raw_text, config, duration)

        except Exception as e:
            logger.error(f"识别执行失败: {str(e)}")
            # 返回空结果而不是抛出异常
            return ASRResult(
                text="",
                language=config.language,
                confidence=0.0,
                emotion=None,
                events=[],
                timestamps=[]
            )

    def _format_result(self, raw_text: str, config: ASRConfig, duration: float) -> ASRResult:
        """
        格式化识别结果

        Args:
            raw_text: 原始识别文本
            config: 识别配置
            duration: 音频时长（秒）

        Returns:
            ASRResult: 格式化后的识别结果
        """
        # 后处理文本
        processed_text = rich_transcription_postprocess(raw_text)

        # 解析富文本信息
        clean_text, emotion, events = TextProcessor.format_rich_text(processed_text)

        # 确定语言
        language = TextProcessor.extract_language(raw_text) if raw_text else config.language

        # 计算置信度
        confidence = TextProcessor.calculate_confidence(clean_text)

        # 创建时间戳
        timestamps = []
        if clean_text:
            timestamps.append(Timestamp(
                start=0.0,
                end=duration,
                text=clean_text
            ))

        # 格式化最终文本
        formatted_text = TextProcessor.add_emojis_to_text(clean_text, emotion, events)

        return ASRResult(
            text=formatted_text,
            language=language,
            confidence=confidence,
            emotion=emotion,
            events=events,
            timestamps=timestamps
        )

    async def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            "model_loaded": self.is_loaded,
            "model_path": self.model_path,
            "vad_model_path": self.vad_model_path,
            "device": self.device,
            "model_type": "SenseVoice-Small",
            "use_onnx": self.use_onnx,
            "supported_languages": ["zh", "en", "yue", "ja", "ko", "auto"],
            "features": ["asr", "emotion_detection", "event_detection", "language_id"]
        }
