import asyncio
import time
import threading
from typing import Dict, Any, Optional, List
import uuid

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

    async def process_audio_chunk(self, session_id: str, audio_data: bytes) -> Optional[ASRResult]:
        """处理音频块"""
        logger.info(f"[流式处理器] process_audio_chunk - session_id: {session_id}, 音频大小: {len(audio_data)} bytes")
        
        async with self.lock:
            session = self.sessions.get(session_id)
            if not session:
                logger.error(f"[流式处理器] 会话不存在: {session_id}, 当前会话列表: {list(self.sessions.keys())}")
                raise ValueError(f"会话不存在: {session_id}")

            if not session.is_active:
                logger.error(f"[流式处理器] 会话已关闭: {session_id}")
                raise ValueError(f"会话已关闭: {session_id}")

        # 更新活动时间
        session.update_activity()

        try:
            # 识别音频块
            logger.info(f"[流式处理器] 调用ASR引擎识别 - session_id: {session_id}")
            result, is_final = await self.asr_engine.recognize_stream_chunk(
                audio_data, session.cache, session.config
            )
            logger.info(f"[流式处理器] 识别完成 - text: '{result.text}', is_final: {is_final}")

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
        logger.info(f"[流式处理器] end_session - session_id: {session_id}, 当前会话列表: {list(self.sessions.keys())}")
        
        async with self.lock:
            session = self.sessions.get(session_id)
            if not session:
                logger.warning(f"[流式处理器] 尝试结束不存在的会话: {session_id}")
                return None  # 返回 None 而不是抛出异常

            session.is_active = False
            final_result = session.get_latest_result()

            # 清理会话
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
