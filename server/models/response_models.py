from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Dict, Any
from datetime import datetime


class Timestamp(BaseModel):
    """时间戳信息"""
    start: float = Field(..., description="开始时间(秒)")
    end: float = Field(..., description="结束时间(秒)")
    text: str = Field(..., description="对应文本")


class ASRResult(BaseModel):
    """ASR识别结果"""
    text: str = Field(..., description="识别文本")
    language: str = Field(..., description="检测到的语言")
    confidence: float = Field(default=0.0, description="置信度")
    emotion: Optional[str] = Field(default=None, description="情感标签")
    events: List[str] = Field(default_factory=list, description="事件标签列表")
    timestamps: List[Timestamp] = Field(default_factory=list, description="时间戳信息")
    processing_time: float = Field(default=0.0, description="处理时间(秒)")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="额外元数据")


class APIResponse(BaseModel):
    """通用API响应"""
    status: str = Field(..., description="响应状态: success, error")
    message: str = Field(..., description="响应消息")
    timestamp: datetime = Field(default_factory=datetime.now, description="响应时间")
    data: Optional[Dict[str, Any]] = Field(default=None, description="响应数据")


class ASRResponse(APIResponse):
    """ASR响应"""
    data: ASRResult = Field(..., description="ASR识别结果")


class StreamResponse(APIResponse):
    """流式响应"""
    session_id: str = Field(..., description="会话ID")
    is_final: bool = Field(default=False, description="是否为最终结果")
    data: ASRResult = Field(..., description="流式识别结果")


class ErrorResponse(APIResponse):
    """错误响应"""
    error_code: str = Field(..., description="错误代码")
    details: Optional[Dict[str, Any]] = Field(default=None, description="错误详情")


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = Field(..., description="服务状态")
    version: str = Field(..., description="版本号")
    uptime: float = Field(..., description="运行时间(秒)")
    model_loaded: bool = Field(..., description="模型加载状态")
    active_sessions: int = Field(default=0, description="活跃会话数")
