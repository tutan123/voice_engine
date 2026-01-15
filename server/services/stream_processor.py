import asyncio
import time
import threading
from typing import Dict, Any, Optional, List
import uuid
import numpy as np

try:
    from pysilero import VADIterator
    VAD_AVAILABLE = True
except ImportError:
    VAD_AVAILABLE = False

from ..config import settings
from ..models.request_models import StreamConfig
from ..models.response_models import ASRResult, StreamResponse
from ..utils.logger import get_logger
from .asr_engine import ASREngine

logger = get_logger(__name__)


class StreamSession:
    """流式会话"""

    def __init__(self, session_id: str, config: StreamConfig, asr_engine: ASREngine):
        self.session_id = session_id
        self.config = config
        self.asr_engine = asr_engine
        self.created_time = time.time()
        self.last_activity = time.time()
        self.cache = {}
        self.is_active = True
        self.results_buffer = []
        
        # VAD 相关
        self.vad_iterator = None
        if VAD_AVAILABLE and getattr(config, "vad_enabled", True):
            # 参考 streaming-sensevoice 的配置
            self.vad_iterator = VADIterator(
                threshold=getattr(config, "vad_threshold", 0.5),
                min_silence_duration_ms=getattr(config, "vad_min_silence_duration_ms", 500),
                speech_pad_ms=300
            )
            logger.info(f"会话 {session_id} 已启用 VAD")

    def update_activity(self):
        """更新活动时间"""
        self.last_activity = time.time()

    def is_expired(self) -> bool:
        """检查是否过期"""
        return time.time() - self.last_activity > settings.session_timeout

    def add_result(self, result: ASRResult):
        """添加识别结果"""
        self.results_buffer.append(result)

    def get_latest_result(self) -> Optional[ASRResult]:
        """获取最新结果"""
        return self.results_buffer[-1] if self.results_buffer else None

    def clear_buffer(self):
        """清空缓冲区"""
        self.results_buffer.clear()
        self.cache.clear()


class StreamProcessor:
    """流式处理器"""

    def __init__(self, asr_engine: ASREngine):
        self.asr_engine = asr_engine
        self.sessions: Dict[str, StreamSession] = {}
        self.lock = asyncio.Lock()
        self.cleanup_task = None

        # 启动清理任务
        self._start_cleanup_task()

    def _start_cleanup_task(self):
        """启动会话清理任务"""
        if self.cleanup_task is None:
            self.cleanup_task = asyncio.create_task(self._cleanup_expired_sessions())

    async def _cleanup_expired_sessions(self):
        """清理过期会话"""
        while True:
            try:
                await asyncio.sleep(60)  # 每分钟清理一次

                expired_sessions = []
                async with self.lock:
                    for session_id, session in self.sessions.items():
                        if session.is_expired():
                            expired_sessions.append(session_id)
                            logger.info(f"清理过期会话: {session_id}")

                    for session_id in expired_sessions:
                        del self.sessions[session_id]

                if expired_sessions:
                    logger.info(f"清理了 {len(expired_sessions)} 个过期会话")

            except Exception as e:
                logger.error(f"清理会话时出错: {str(e)}")

    async def create_session(self, config: StreamConfig) -> str:
        """创建新会话"""
        async with self.lock:
            # 检查会话数量限制
            if len(self.sessions) >= settings.max_stream_sessions:
                raise ValueError(f"达到最大会话数量限制: {settings.max_stream_sessions}")

            # 生成会话ID
            session_id = str(uuid.uuid4())

            # 创建会话
            session = StreamSession(session_id, config, self.asr_engine)
            self.sessions[session_id] = session

            logger.info(f"创建流式会话: {session_id}")
            return session_id

    async def process_audio_chunk(self, session_id: str, audio_data: bytes, sample_rate: Optional[int] = None) -> Optional[ASRResult]:
        """处理音频块"""
        # 如果未提供 sample_rate，使用 session 中的配置
        async with self.lock:
            session = self.sessions.get(session_id)
            if not session:
                logger.error(f"[流式处理器] 会话不存在: {session_id}")
                raise ValueError(f"会话不存在: {session_id}")

            if not session.is_active:
                logger.error(f"[流式处理器] 会话已关闭: {session_id}")
                raise ValueError(f"会话已关闭: {session_id}")
            
            # 使用 session 配置中的采样率、通道数和采样宽度
            sr = sample_rate or session.config.sample_rate
            channels = session.config.channels
            sample_width = getattr(session.config, "sample_width", 2)

        # 提升为 INFO 级别，确保用户能看到
        logger.info(f"[流式处理器] 收到数据块: session={session_id[:8]}, size={len(audio_data)} bytes, SR={sr}, CH={channels}, Width={sample_width}")
        
        # 更新活动时间
        session.update_activity()

        try:
            # 1. 预处理：PCM 转换为 float32 并处理立体声/重采样
            from ..utils.audio_utils import AudioProcessor
            
            # 记录原始数据统计
            raw_len = len(audio_data)
            
            # 转换为 float32 并进行初步处理 (立体声转单声道)
            audio_fp32 = AudioProcessor.pcm_to_float32(
                audio_data, 
                sample_rate=sr, 
                channels=channels, 
                sample_width=sample_width
            )
            
            # 打印音频统计信息（仅在有显著能量或间隔打印，避免日志爆炸）
            rms_before = np.sqrt(np.mean(audio_fp32**2)) if len(audio_fp32) > 0 else 0
            peak_before = np.max(np.abs(audio_fp32)) if len(audio_fp32) > 0 else 0
            
            # RMS 归一化 (根据用户需求：用 RMS 归一化代替阈值增益)
            audio_fp32 = AudioProcessor.normalize_audio(audio_fp32)
            
            rms_after = np.sqrt(np.mean(audio_fp32**2)) if len(audio_fp32) > 0 else 0
            
            # 始终打印详细统计，帮助用户排查识别率问题
            logger.info(f"音频采集 [{session_id[:8]}]: 原始字节={raw_len}, 有效采样={len(audio_fp32)}, RMS={rms_before:.4f}->{rms_after:.4f}, Peak={peak_before:.4f}")
            
            # 2. VAD 处理 (如果启用)
            if session.vad_iterator:
                # 确保是 16k，因为 VAD 必须在 16k 下工作
                if sr != 16000:
                    audio_fp32 = AudioProcessor.resample_audio(audio_fp32, sr, 16000)
                
                last_result = None
                
                # 遍历 VAD 迭代器产生的片段
                for speech_dict, speech_samples in session.vad_iterator(audio_fp32):
                    if "start" in speech_dict:
                        logger.info(f"[流式处理器] Session {session_id}: 检测到语音开始，彻底重置状态")
                        session.cache.clear()
                        if hasattr(session.vad_iterator, "reset_states"):
                            session.vad_iterator.reset_states()
                        elif hasattr(session.vad_iterator, "model"):
                            try:
                                session.vad_iterator.model.reset_states()
                            except:
                                pass
                    
                    is_last = "end" in speech_dict
                    if is_last:
                        logger.info(f"[流式处理器] Session {session_id}: 检测到语音结束")

                    # 直接传递 float32 numpy 数组给 recognize_stream_chunk，避免冗余转换
                    result, _ = await self.asr_engine.recognize_stream_chunk(
                        speech_samples, session.cache, session.config, sample_rate=16000, is_final=is_last
                    )
                    
                    if result:
                        if not hasattr(result, "metadata") or result.metadata is None:
                            result.metadata = {}
                        result.metadata["is_vad_end"] = is_last
                        session.add_result(result)
                        last_result = result
                
                return last_result
            else:
                # 3. 原有的普通流式处理 (无 VAD)
                # 先重采样到 16k (SenseVoice 内部通常期望 16k)
                if sr != 16000:
                    audio_fp32 = AudioProcessor.resample_audio(audio_fp32, sr, 16000)
                
                # 直接传递 float32 numpy 数组
                result, is_final = await self.asr_engine.recognize_stream_chunk(
                    audio_fp32, session.cache, session.config, sample_rate=16000
                )
                
                # 添加到结果缓冲区
                session.add_result(result)
                return result

        except Exception as e:
            logger.error(f"[流式处理器] 处理音频块失败 (session: {session_id}): {str(e)}", exc_info=True)
            raise

    async def get_session_result(self, session_id: str) -> Optional[ASRResult]:
        """获取会话最新结果"""
        async with self.lock:
            session = self.sessions.get(session_id)
            if not session:
                return None

        return session.get_latest_result()

    async def end_session(self, session_id: str) -> Optional[ASRResult]:
        """结束会话"""
        async with self.lock:
            session = self.sessions.get(session_id)
            if not session:
                logger.warning(f"[流式处理器] 尝试结束不存在的会话: {session_id}")
                return None

            # 强制执行最后一次识别，确保不漏掉缓冲区里的最后一点尾巴
            try:
                # 发送一个空的 chunk 但标记 is_final=True
                # 这会触发 ASREngine 执行最后一次推理并清空缓冲区
                final_asr_result, _ = await self.asr_engine.recognize_stream_chunk(
                    b"", session.cache, session.config, sample_rate=16000, is_final=True
                )
                if final_asr_result:
                    session.add_result(final_asr_result)
            except Exception as e:
                logger.error(f"[流式处理器] 最后一次识别失败: {str(e)}")

            session.is_active = False
            final_result = session.get_latest_result()

            # 彻底清理
            if session.vad_iterator and hasattr(session.vad_iterator, "reset_states"):
                session.vad_iterator.reset_states()
            
            del self.sessions[session_id]

            logger.info(f"结束流式会话: {session_id}")
            return final_result

    async def get_session_info(self, session_id: str) -> Optional[Dict[str, Any]]:
        """获取会话信息"""
        async with self.lock:
            session = self.sessions.get(session_id)
            if not session:
                return None

        return {
            "session_id": session.session_id,
            "created_time": session.created_time,
            "last_activity": session.last_activity,
            "is_active": session.is_active,
            "buffer_size": len(session.results_buffer),
            "cache_size": len(session.cache)
        }

    async def get_active_sessions_count(self) -> int:
        """获取活跃会话数量"""
        async with self.lock:
            return len([s for s in self.sessions.values() if s.is_active])

    async def force_cleanup_session(self, session_id: str) -> bool:
        """强制清理会话"""
        async with self.lock:
            if session_id in self.sessions:
                del self.sessions[session_id]
                logger.info(f"强制清理会话: {session_id}")
                return True
            return False
