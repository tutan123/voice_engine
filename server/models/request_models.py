from pydantic import BaseModel, Field
from typing import Optional, List


class ASRConfig(BaseModel):
    """ASR识别配置"""
    language: str = Field(default="auto", description="语言设置: auto, zh, en, yue, ja, ko, nospeech")
    use_itn: bool = Field(default=True, description="是否使用逆文本正则化")
    vad_enabled: bool = Field(default=True, description="是否启用VAD")
    emotion_detection: bool = Field(default=True, description="情感识别")
    event_detection: bool = Field(default=True, description="事件检测")
    batch_size_s: int = Field(default=60, description="动态批处理大小(秒)")
    hotwords: str = Field(default="", description="热词，多个热词用空格分隔")


class StreamConfig(ASRConfig):
    """流式识别配置"""
    chunk_size: int = Field(default=600, description="音频块大小(ms)")
    merge_vad: bool = Field(default=True, description="是否合并VAD片段")
    merge_length_s: int = Field(default=15, description="VAD合并长度(秒)")
    max_single_segment_time: int = Field(default=30000, description="最大单段时长(ms)")
    sample_rate: int = Field(default=16000, description="输入音频采样率")
    channels: int = Field(default=1, description="输入音频通道数")
    sample_width: int = Field(default=2, description="输入音频采样宽度 (1: 8bit, 2: 16bit, 4: 32bit)")
    vad_threshold: float = Field(default=0.5, description="VAD阈值")
    vad_min_silence_duration_ms: int = Field(default=500, description="VAD最小静音时长(ms)")


class RealtimeConfig(StreamConfig):
    """实时识别配置"""
    buffer_size: int = Field(default=5, description="缓冲区大小")
    response_interval: int = Field(default=200, description="响应间隔(ms)")


class AudioUploadRequest(BaseModel):
    """音频文件上传请求"""
    config: ASRConfig = Field(default_factory=ASRConfig, description="识别配置")


class StreamStartRequest(BaseModel):
    """流式会话开始请求"""
    session_id: str = Field(..., description="会话ID")
    config: StreamConfig = Field(default_factory=StreamConfig, description="流式配置")


class StreamAudioRequest(BaseModel):
    """流式音频数据请求"""
    session_id: str = Field(..., description="会话ID")
    audio_data: str = Field(..., description="音频数据 (base64编码)")
    is_final: bool = Field(default=False, description="是否为最后一块数据")


class StreamEndRequest(BaseModel):
    """流式结束请求"""
    session_id: str = Field(..., description="会话ID")