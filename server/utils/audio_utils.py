import io
import numpy as np
import librosa
import soundfile as sf
from typing import Tuple, Optional, Union
import tempfile
import os
import wave

try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False


class AudioProcessor:
    """音频处理工具类"""

    @staticmethod
    def load_audio_from_bytes(audio_bytes: bytes, sample_rate: int = 16000, channels: int = 1, sample_width: int = 2) -> Tuple[np.ndarray, int]:
        """
        从字节数据加载音频（支持 WAV, MP3, M4A, WEBM 等多种格式）

        Args:
            audio_bytes: 音频字节数据
            sample_rate: 目标采样率
            channels: 输入通道数（如果是原始PCM数据）
            sample_width: 采样宽度（如果是原始PCM数据）

        Returns:
            Tuple[np.ndarray, int]: (音频数据, 采样率)
        """
        try:
            # 1. 快速处理 WAV 格式 (避免使用临时文件)
            if len(audio_bytes) >= 4 and audio_bytes[:4] == b'RIFF':
                try:
                    with io.BytesIO(audio_bytes) as bio:
                        with sf.SoundFile(bio) as f:
                            audio = f.read(dtype='float32')
                            sr = f.samplerate
                            # 如果是多声道，转单声道
                            if len(audio.shape) > 1:
                                audio = np.mean(audio, axis=1)
                            
                            # 重采样到目标采样率
                            if sr != sample_rate:
                                audio = AudioProcessor.resample_audio(audio, sr, sample_rate)
                            return audio, sample_rate
                except Exception as e:
                    # 如果 soundfile 失败，回退到其他方法
                    pass

            # 2. 处理其他格式 (使用 pydub)
            if PYDUB_AVAILABLE:
                # 检查是否常见压缩格式 (MP3, M4A, WEBM 等通常不以 RIFF 开头)
                # pydub.from_file 可以自动识别
                try:
                    audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes))
                    
                    # 转为单声道
                    if audio_segment.channels > 1:
                        audio_segment = audio_segment.set_channels(1)
                    
                    # 设置采样率
                    if audio_segment.frame_rate != sample_rate:
                        audio_segment = audio_segment.set_frame_rate(sample_rate)
                    
                    # 获取原始数据并转换为 float32
                    samples = np.array(audio_segment.get_array_of_samples())
                    
                    # 根据采样宽度归一化 (pydub 内部存储的是 int)
                    if audio_segment.sample_width == 1: # 8-bit (unsigned)
                        audio = (samples.astype(np.float32) - 128) / 128.0
                    elif audio_segment.sample_width == 2: # 16-bit
                        audio = samples.astype(np.float32) / 32768.0
                    elif audio_segment.sample_width == 4: # 32-bit
                        audio = samples.astype(np.float32) / 2147483648.0
                    else:
                        audio = samples.astype(np.float32) / (2**(8 * audio_segment.sample_width - 1))
                    
                    return audio, sample_rate
                except Exception as e:
                    # 如果 pydub 失败，回退到原始 PCM 处理
                    pass

            # 3. 如果不是文件头，当作原始 PCM 数据处理
            return AudioProcessor.pcm_to_float32(audio_bytes, sample_rate, channels=channels, sample_width=sample_width), sample_rate

        except Exception as e:
            raise ValueError(f"Failed to load audio from bytes: {str(e)}")

    @staticmethod
    def load_audio_from_file(file_path: str, sample_rate: int = 16000) -> Tuple[np.ndarray, int]:
        """
        从文件加载音频
        """
        try:
            # 优先使用 librosa，它对各种格式支持较好
            audio, sr = librosa.load(file_path, sr=sample_rate, mono=True)
            return audio, sr
        except Exception as e:
            # 如果 librosa 失败且 pydub 可用，尝试 pydub
            if PYDUB_AVAILABLE:
                try:
                    with open(file_path, 'rb') as f:
                        return AudioProcessor.load_audio_from_bytes(f.read(), sample_rate)
                except:
                    pass
            raise ValueError(f"Failed to load audio from file {file_path}: {str(e)}")

    @staticmethod
    def audio_to_bytes(audio: np.ndarray, sample_rate: int, format: str = 'wav') -> bytes:
        """
        将音频数据转换为字节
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
        重采样音频，使用 kaiser_fast 优化
        """
        if orig_sr == target_sr:
            return audio

        try:
            # 使用 librosa 的 kaiser_fast 模式
            return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr, res_type='kaiser_fast')
        except Exception as e:
            # 降级方案
            from scipy import signal
            num_samples = int(len(audio) * target_sr / orig_sr)
            return signal.resample(audio, num_samples)

    @staticmethod
    def pcm_to_float32(pcm_data: bytes, sample_rate: int = 16000, channels: int = 1, sample_width: int = 2) -> np.ndarray:
        """
        将原始 PCM 字节转换为 float32 numpy 数组，支持多声道转单声道和不同采样宽度
        
        Args:
            pcm_data: 原始 PCM 字节
            sample_rate: 采样率
            channels: 通道数 (1 为单声道, 2 为立体声)
            sample_width: 采样宽度 (1: 8bit, 2: 16bit, 4: 32bit)
        """
        # 确保字节数对齐
        frame_size = channels * sample_width
        if len(pcm_data) % frame_size != 0:
            pcm_data = pcm_data[:(len(pcm_data) // frame_size) * frame_size]
        
        # 根据采样宽度选择 dtype
        if sample_width == 1:
            # 8-bit 通常是无符号的 PCM (0-255)，中心点在 128
            audio_int = np.frombuffer(pcm_data, dtype=np.uint8).astype(np.float32)
            audio = (audio_int - 128.0) / 128.0
        elif sample_width == 2:
            # 16-bit 有符号
            audio_int = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32)
            audio = audio_int / 32768.0
        elif sample_width == 4:
            # 32-bit 有符号 (int32)
            audio_int = np.frombuffer(pcm_data, dtype=np.int32).astype(np.float32)
            audio = audio_int / 2147483648.0
        else:
            raise ValueError(f"Unsupported sample width: {sample_width}")

        from ..utils.logger import get_logger
        log = get_logger("audio_utils")

        # 处理多声道 (立体声转单声道：左右声道取平均值)
        if channels > 1:
            audio = audio.reshape(-1, channels)
            
            ch_energy = []
            for i in range(channels):
                ch_rms = np.sqrt(np.mean(audio[:, i]**2))
                ch_energy.append(f"CH{i}_RMS={ch_rms:.4f}")
            
            audio_final = np.mean(audio, axis=1)
            final_rms = np.sqrt(np.mean(audio_final**2))
            
            log.info(f"✅ 立体声融合成功: {' | '.join(ch_energy)} -> 融合后RMS={final_rms:.4f}")
            return audio_final
        else:
            rms_val = np.sqrt(np.mean(audio**2)) if len(audio) > 0 else 0
            log.warning(f"⚠️ 当前按单声道处理 (如果实际是立体声，语速会变慢一倍): 采样点={len(audio)}, RMS={rms_val:.4f}")

        return audio

    @staticmethod
    def normalize_audio(audio: np.ndarray, target_db: float = -20.0) -> np.ndarray:
        """
        使用 RMS 归一化代替简单的阈值增益，避免噪声放大
        
        Args:
            audio: 输入音频
            target_db: 目标分贝值 (默认 -20dB)
        """
        if len(audio) == 0:
            return audio

        # 1. 去除直流分量 (DC Offset Removal)
        audio = audio - np.mean(audio)
        
        # 2. 计算当前 RMS
        rms = np.sqrt(np.mean(np.square(audio)))
        if rms < 1e-6:
            return audio

        # 3. 计算目标增益
        # target_rms = 10^(target_db / 20)
        target_rms = 10 ** (target_db / 20.0)
        gain = target_rms / rms
        
        # 4. 限制增益，避免过分放大背景噪声 (防爆音和噪声放大)
        # 如果增益太大 (例如静音片段)，则限制它
        max_gain = 10.0 # 最大允许放大 10 倍
        gain = min(gain, max_gain)
        
        # 5. 应用增益
        audio = audio * gain

        # 6. Peak Limiting (硬削波保护)
        audio = np.clip(audio, -1.0, 1.0)

        return audio

    @staticmethod
    def get_audio_info(audio: np.ndarray, sample_rate: int) -> dict:
        """
        获取音频信息
        """
        duration = len(audio) / sample_rate
        return {
            'duration': duration,
            'samples': len(audio),
            'sample_rate': sample_rate,
            'channels': 1,  # 处理后总是单声道
            'dtype': str(audio.dtype)
        }

    @staticmethod
    def validate_audio_format(audio: np.ndarray, sample_rate: int) -> bool:
        """
        验证音频格式
        """
        if audio.ndim != 1:
            return False
        if sample_rate < 8000 or sample_rate > 48000:
            return False
        if len(audio) == 0:
            return False
        return True
