import io
import numpy as np
import librosa
import soundfile as sf
import torchaudio
from typing import Tuple, Optional, Union
import tempfile
import os


class AudioProcessor:
    """音频处理工具类"""

    @staticmethod
    def load_audio_from_bytes(audio_bytes: bytes, sample_rate: int = 16000) -> Tuple[np.ndarray, int]:
        """
        从字节数据加载音频（自动检测格式：WAV文件或纯PCM数据）

        Args:
            audio_bytes: 音频字节数据（WAV文件或int16 PCM格式）
            sample_rate: 采样率（仅用于纯PCM数据）

        Returns:
            Tuple[np.ndarray, int]: (音频数据, 采样率)
        """
        try:
            # 检测是否为WAV文件（WAV文件以"RIFF"开头）
            if len(audio_bytes) >= 4 and audio_bytes[:4] == b'RIFF':
                # 是WAV文件，使用临时文件加载
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                    temp_file.write(audio_bytes)
                    temp_file_path = temp_file.name
                
                try:
                    # 使用librosa加载WAV文件
                    audio, sr = librosa.load(temp_file_path, sr=sample_rate, mono=True)
                    return audio, sr
                finally:
                    # 清理临时文件
                    if os.path.exists(temp_file_path):
                        os.unlink(temp_file_path)
            else:
                # 是纯PCM数据，直接转换
                # 确保字节数是2的倍数（int16 = 2字节）
                if len(audio_bytes) % 2 != 0:
                    # 如果不是2的倍数，截断最后一个字节
                    audio_bytes = audio_bytes[:len(audio_bytes) - 1]
                
                audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
                # 转换为float32，范围[-1, 1]
                audio = audio_int16.astype(np.float32) / 32768.0
                return audio, sample_rate
        except Exception as e:
            raise ValueError(f"Failed to load audio from bytes: {str(e)}")

    @staticmethod
    def load_audio_from_file(file_path: str, sample_rate: int = 16000) -> Tuple[np.ndarray, int]:
        """
        从文件加载音频

        Args:
            file_path: 文件路径
            sample_rate: 目标采样率

        Returns:
            Tuple[np.ndarray, int]: (音频数据, 采样率)
        """
        try:
            audio, sr = librosa.load(file_path, sr=sample_rate, mono=True)
            return audio, sr
        except Exception as e:
            raise ValueError(f"Failed to load audio from file {file_path}: {str(e)}")

    @staticmethod
    def audio_to_bytes(audio: np.ndarray, sample_rate: int, format: str = 'wav') -> bytes:
        """
        将音频数据转换为字节

        Args:
            audio: 音频数据
            sample_rate: 采样率
            format: 输出格式

        Returns:
            bytes: 音频字节数据
        """
        try:
            buffer = io.BytesIO()
            sf.write(buffer, audio, sample_rate, format=format)
            buffer.seek(0)
            return buffer.read()
        except Exception as e:
            raise ValueError(f"Failed to convert audio to bytes: {str(e)}")

    @staticmethod
    def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """
        重采样音频

        Args:
            audio: 音频数据
            orig_sr: 原始采样率
            target_sr: 目标采样率

        Returns:
            np.ndarray: 重采样后的音频数据
        """
        if orig_sr == target_sr:
            return audio

        try:
            # 尝试使用 librosa (通常项目中已有)
            return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
        except Exception as e:
            # 最后的降级方案
            from scipy import signal
            num_samples = int(len(audio) * target_sr / orig_sr)
            return signal.resample(audio, num_samples)

    @staticmethod
    def pcm_to_float32(pcm_data: bytes, sample_rate: int = 16000) -> np.ndarray:
        """
        将原始 PCM (int16) 字节转换为 float32 numpy 数组
        """
        if len(pcm_data) % 2 != 0:
            pcm_data = pcm_data[:len(pcm_data) - 1]
        
        audio_int16 = np.frombuffer(pcm_data, dtype=np.int16)
        return audio_int16.astype(np.float32) / 32768.0

    @staticmethod
    def normalize_audio(audio: np.ndarray) -> np.ndarray:
        """
        音频归一化

        Args:
            audio: 音频数据

        Returns:
            np.ndarray: 归一化后的音频数据
        """
        if len(audio) == 0:
            return audio

        # 计算RMS并归一化到合适的范围
        rms = np.sqrt(np.mean(audio**2))
        if rms > 0:
            audio = audio / (rms * 2)  # 避免过大

        # 确保在[-1, 1]范围内
        audio = np.clip(audio, -1.0, 1.0)

        return audio

    @staticmethod
    def get_audio_info(audio: np.ndarray, sample_rate: int) -> dict:
        """
        获取音频信息

        Args:
            audio: 音频数据
            sample_rate: 采样率

        Returns:
            dict: 音频信息
        """
        duration = len(audio) / sample_rate
        return {
            'duration': duration,
            'samples': len(audio),
            'sample_rate': sample_rate,
            'channels': 1,  # 总是单声道
            'dtype': str(audio.dtype)
        }

    @staticmethod
    def validate_audio_format(audio: np.ndarray, sample_rate: int) -> bool:
        """
        验证音频格式

        Args:
            audio: 音频数据
            sample_rate: 采样率

        Returns:
            bool: 是否有效
        """
        if audio.ndim != 1:
            return False
        if sample_rate < 8000 or sample_rate > 48000:
            return False
        if len(audio) == 0:
            return False
        return True
