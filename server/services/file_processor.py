import asyncio
import time
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor
import os

from ..config import settings
from ..models.request_models import ASRConfig
from ..models.response_models import ASRResult
from ..utils.logger import get_logger
from .asr_engine import ASREngine

logger = get_logger(__name__)


class FileProcessor:
    """文件处理器"""

    def __init__(self, asr_engine: ASREngine, max_workers: int = 4):
        self.asr_engine = asr_engine
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="file_processor")
        self.processing_queue = asyncio.Queue()
        self.semaphore = asyncio.Semaphore(max_workers)

    async def process_file(self, file_data: bytes, filename: str, config: ASRConfig) -> ASRResult:
        """
        处理单个文件

        Args:
            file_data: 文件数据
            filename: 文件名
            config: 识别配置

        Returns:
            ASRResult: 识别结果
        """
        # 检查文件大小
        if len(file_data) > settings.max_file_size:
            raise ValueError(f"文件过大: {len(file_data)} bytes, 最大限制: {settings.max_file_size} bytes")

        logger.info(f"开始处理文件: {filename}, 大小: {len(file_data)} bytes")

        start_time = time.time()

        try:
            # 使用线程池执行同步识别
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self.executor,
                self._sync_recognize,
                file_data,
                config
            )

            processing_time = time.time() - start_time
            logger.info(f"文件处理完成: {filename}, 耗时: {processing_time:.2f}s")

            return result

        except Exception as e:
            logger.error(f"文件处理失败: {filename}, 错误: {str(e)}")
            raise

    async def process_batch_files(self, files_data: List[bytes], filenames: List[str],
                                config: ASRConfig) -> List[ASRResult]:
        """
        批量处理文件

        Args:
            files_data: 文件数据列表
            filenames: 文件名列表
            config: 识别配置

        Returns:
            List[ASRResult]: 识别结果列表
        """
        if len(files_data) != len(filenames):
            raise ValueError("文件数据和文件名数量不匹配")

        logger.info(f"开始批量处理 {len(files_data)} 个文件")

        # 创建任务
        tasks = []
        for file_data, filename in zip(files_data, filenames):
            task = asyncio.create_task(
                self.process_file(file_data, filename, config)
            )
            tasks.append(task)

        # 等待所有任务完成
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理结果
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"文件 {filenames[i]} 处理失败: {str(result)}")
                # 返回错误结果而不是抛出异常
                error_result = ASRResult(
                    text="",
                    language=config.language,
                    confidence=0.0,
                    emotion=None,
                    events=[],
                    timestamps=[],
                    processing_time=0.0
                )
                processed_results.append(error_result)
            else:
                processed_results.append(result)

        logger.info(f"批量处理完成: {len(processed_results)} 个文件")
        return processed_results

    def _sync_recognize(self, file_data: bytes, config: ASRConfig) -> ASRResult:
        """同步识别方法（在线程池中执行）"""
        # 创建新的事件循环来运行异步方法
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            result = loop.run_until_complete(
                self.asr_engine.recognize_file(file_data, config)
            )

            return result

        finally:
            loop.close()

    async def get_queue_status(self) -> Dict[str, Any]:
        """获取队列状态"""
        return {
            "queue_size": self.processing_queue.qsize(),
            "active_workers": len(self.executor._threads) - self.executor._shutdown,
            "max_workers": self.executor._max_workers
        }

    async def shutdown(self):
        """关闭处理器"""
        logger.info("关闭文件处理器...")
        self.executor.shutdown(wait=True)
        logger.info("文件处理器已关闭")
