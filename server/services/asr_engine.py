import time
import asyncio
from typing import Dict, Any, Optional, List, Tuple, Union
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
            is_quantized = True

            # 获取模型类型配置
            model_type = settings.model_type.lower() if hasattr(settings, 'model_type') else "auto"
            logger.info(f"模型类型配置: {model_type}")

            # 根据 model_type 选择模型
            if model_type == "high_acc":
                # 强制使用完整版 ONNX
                if (model_paths["high_acc_onnx_sensevoice"] / "model.onnx").exists():
                    sensevoice_path = str(model_paths["high_acc_onnx_sensevoice"])
                    use_onnx = True
                    is_quantized = False
                    logger.info("✅ 使用完整版 ONNX SenseVoice 模型（高精度，对齐闪电说）")
                else:
                    logger.warning("⚠️ 完整版 ONNX 模型不存在，回退到自动选择")
                    model_type = "auto"  # 回退到自动选择
                    sensevoice_path = None  # 重置，让自动选择逻辑处理
                    use_onnx = False
            
            elif model_type == "quantized":
                # 强制使用量化版 ONNX
                if (model_paths["onnx_sensevoice"] / "model_quant.onnx").exists():
                    sensevoice_path = str(model_paths["onnx_sensevoice"])
                    use_onnx = True
                    is_quantized = True
                    logger.info("✅ 使用量化版 ONNX SenseVoice 模型（速度优先）")
                else:
                    logger.warning("⚠️ 量化版 ONNX 模型不存在，回退到自动选择")
                    model_type = "auto"  # 回退到自动选择
                    sensevoice_path = None  # 重置，让自动选择逻辑处理
                    use_onnx = False
            
            # auto 模式或回退后的自动选择：优先级：完整版ONNX (高精度) -> 量化版ONNX -> PT模型
            if model_type == "auto" and sensevoice_path is None:
                # 1. 检查完整版 ONNX (闪电说同款)
                if (model_paths["high_acc_onnx_sensevoice"] / "model.onnx").exists():
                    sensevoice_path = str(model_paths["high_acc_onnx_sensevoice"])
                    use_onnx = True
                    is_quantized = False
                    logger.info("✅ 使用完整版 ONNX SenseVoice 模型（高精度，对齐闪电说）")
                # 2. 检查量化版 ONNX
                elif (model_paths["onnx_sensevoice"] / "model_quant.onnx").exists():
                    sensevoice_path = str(model_paths["onnx_sensevoice"])
                    use_onnx = True
                    is_quantized = True
                    logger.info("✅ 使用量化版 ONNX SenseVoice 模型（速度优先）")
                # 3. 检查本地PT模型
                elif (model_paths["local_sensevoice"] / "model.pt").exists():
                    sensevoice_path = str(model_paths["local_sensevoice"])
                    logger.info("使用本地PT SenseVoice模型")
                else:
                    sensevoice_path = "iic/SenseVoiceSmall"
                    logger.info("使用在线SenseVoice模型")

            # 检查VAD模型
            if (model_paths["onnx_vad"] / "model_quant.onnx").exists():
                vad_path = str(model_paths["onnx_vad"])
                logger.info("使用ONNX VAD模型")
            elif (model_paths["local_vad"] / "model.pt").exists():
                vad_path = str(model_paths["local_vad"])
                logger.info("使用本地PT VAD模型")
            else:
                vad_path = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
                logger.info("使用在线VAD模型")

            # 初始化模型
            if use_onnx and ONNX_AVAILABLE:
                # 使用 ONNX Runtime 优化参数
                import onnxruntime as ort
                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = 4
                sess_options.inter_op_num_threads = 1
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                
                # 使用ONNX模型
                self.model = SenseVoiceSmall(
                    model_dir=sensevoice_path,
                    batch_size=10,
                    quantize=is_quantized,
                    device_id=0 if self.device == "cuda" else -1
                )
                # 尝试注入优化后的 session
                try:
                    # funasr-onnx 内部 session 存储在 .model 中
                    if hasattr(self.model, "model"):
                        # 对于已经启动的 session，sess_options 是只读的，
                        # 但我们可以在创建时通过传参或之后修改（如果尚未 init）
                        pass
                except:
                    pass
                    
                self.use_onnx = True
                logger.info(f"初始化 ONNX 模型完成 ({'量化' if is_quantized else '高精度'}模式)")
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

    async def recognize_stream_chunk(self, audio_chunk: Union[bytes, np.ndarray], session_cache: dict,
                                   config: ASRConfig, sample_rate: int = 16000, is_final: bool = False) -> Tuple[ASRResult, bool]:
        """
        流式识别音频块 (优化版：减少冗余计算，针对 SenseVoice 优化)
        """
        if not self.is_loaded:
            await self.load_model()

        try:
            # 1. 统一转换为 float32
            if isinstance(audio_chunk, bytes):
                if audio_chunk:
                    audio_fp32 = AudioProcessor.pcm_to_float32(audio_chunk, sample_rate=sample_rate)
                else:
                    audio_fp32 = np.array([], dtype=np.float32)
            else:
                audio_fp32 = audio_chunk
            
            # 2. 累积原始采样数据
            if "raw_audio_buffer" not in session_cache:
                session_cache["raw_audio_buffer"] = []
                session_cache["total_raw_samples"] = 0
                session_cache["last_recognition_time"] = 0

            if audio_fp32 is not None and len(audio_fp32) > 0:
                session_cache["raw_audio_buffer"].append(audio_fp32)
                session_cache["total_raw_samples"] += len(audio_fp32)

            # 检查是否有可识别内容
            if session_cache["total_raw_samples"] == 0:
                return ASRResult(text="", language=config.language), False

            # 优化：如果不是 final 且距离上次识别不足 300ms，则跳过本次推理
            current_time = time.time()
            if not is_final and (current_time - session_cache.get("last_recognition_time", 0) < 0.3):
                if "last_result" in session_cache:
                    return session_cache["last_result"], False
                return ASRResult(text="", language=config.language), False

            # 3. 合并音频
            combined_raw = np.concatenate(session_cache["raw_audio_buffer"])
            
            # 安全限制：如果一句话超过 30 秒还没检测到 VAD 结束，强制截断
            max_samples = 30 * 16000
            if len(combined_raw) > max_samples:
                combined_raw = combined_raw[-max_samples:]
            
            # 4. 重采样 (如果还没重采样过)
            if sample_rate != 16000:
                logger.info(f"[ASR引擎] 正在重采样: {sample_rate}Hz -> 16000Hz (Kaiser Fast)")
                processed_audio = AudioProcessor.resample_audio(combined_raw, sample_rate, 16000)
            else:
                processed_audio = combined_raw
            
            # 5. 执行识别
            start_infer = time.time()
            logger.info(f"[ASR引擎] 开始SenseVoice推理 - 缓冲: {len(processed_audio)} samples, 目标时长: {len(processed_audio)/16000:.2f}s")
            result = await self._perform_recognition(processed_audio, config)
            infer_time = time.time() - start_infer
            
            if result.text:
                logger.info(f"[ASR引擎] 识别成功 [耗时 {infer_time:.2f}s]: {result.text}")
            else:
                logger.warning(f"[ASR引擎] 识别为空 [耗时 {infer_time:.2f}s]")
            
            # 更新缓存
            session_cache["last_recognition_time"] = current_time
            session_cache["last_result"] = result

            # 如果 VAD 标记为结束，彻底重置缓冲区
            if is_final:
                logger.info(f"[ASR引擎] Session 结束 (Final)，重置缓冲区")
                session_cache["raw_audio_buffer"] = []
                session_cache["total_raw_samples"] = 0
                session_cache["last_result"] = None

            return result, is_final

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
            # 1. 预处理：归一化 (使用 AudioProcessor 的 RMS 归一化)
            # SenseVoice 喜欢在 0.1 到 0.4 之间的 RMS，我们设置目标为 -20dB (约 0.1 RMS)
            rms_orig = np.sqrt(np.mean(audio**2)) if len(audio) > 0 else 0
            audio = AudioProcessor.normalize_audio(audio, target_db=-20.0)
            rms_norm = np.sqrt(np.mean(audio**2)) if len(audio) > 0 else 0
            
            # 2. 计算基本统计量，如果音频极其安静，则跳过
            max_val = np.max(np.abs(audio)) if len(audio) > 0 else 0
            if max_val < 0.005: # 极低能量，可能是静音
                logger.info(f"[ASR引擎] 音频音量过低 ({max_val:.4f} < 0.0050)，跳过本次识别")
                return ASRResult(text="", language=config.language)
            
            logger.info(f"[ASR引擎] 推理音量: 原始RMS={rms_orig:.4f}, 归一化后RMS={rms_norm:.4f}, 峰值={max_val:.4f}")
            
            # 3. 首尾静音填充 (SenseVoice 对突发开始比较敏感)
            # 增加到 200ms 填充，提高开头词识别率
            padding = np.zeros(int(16000 * 0.2), dtype=np.float32)
            audio = np.concatenate([padding, audio, padding])
            
            if self.use_onnx:
                language = config.language if config.language != "auto" else "auto"
                textnorm = "withitn" if config.use_itn else "noitn"
                
                # 执行推理
                logger.info(f"[ASR引擎] 正在调用 ONNX 推理 (funasr-onnx)...")
                results = self.model(audio, language=language, textnorm=textnorm)
                raw_text = results[0] if results and len(results) > 0 else ""
                logger.info(f"[ASR引擎] ONNX 推理原始文本: {raw_text}")
            else:
                # PyTorch 模型逻辑保持不变...
                raw_result = self.model.generate(input=audio, language=config.language, use_itn=config.use_itn)
                raw_text = raw_result[0].get("text", "") if raw_result else ""

            duration = len(audio) / 16000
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
