import os
from pathlib import Path
from typing import Optional
try:
    from pydantic_settings import BaseSettings
except ImportError:
    from pydantic import BaseSettings


class Settings(BaseSettings):
    """应用配置"""

    # 服务器配置
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    workers: int = int(os.getenv("WORKERS", "1"))

    # 模型配置
    model_path: str = os.getenv("MODEL_PATH", "./models/sensevoice_small")
    vad_model_path: str = os.getenv("VAD_MODEL_PATH", "./models/vad_model")
    device: str = os.getenv("DEVICE", "cpu")
    model_type: str = os.getenv("MODEL_TYPE", "auto")  # auto, high_acc, quantized

    # 音频配置
    sample_rate: int = int(os.getenv("SAMPLE_RATE", "16000"))
    max_audio_length: int = int(os.getenv("MAX_AUDIO_LENGTH", "300"))  # 秒
    max_file_size: int = int(os.getenv("MAX_FILE_SIZE", "100000000"))  # 100MB

    # 流式配置
    max_stream_sessions: int = int(os.getenv("MAX_STREAM_SESSIONS", "10"))
    session_timeout: int = int(os.getenv("SESSION_TIMEOUT", "300"))  # 秒

    # 安全配置
    rate_limit_requests: int = int(os.getenv("RATE_LIMIT", "100"))  # 请求/分钟/IP
    enable_cors: bool = os.getenv("ENABLE_CORS", "true").lower() == "true"

    # 调试配置
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # 前端配置
    frontend_host: str = os.getenv("FRONTEND_HOST", "0.0.0.0")
    frontend_port: int = int(os.getenv("FRONTEND_PORT", "7860"))

    class Config:
        env_file = ".env"
        case_sensitive = False


# 全局配置实例
settings = Settings()


def get_model_paths() -> dict:
    """获取模型路径配置"""
    base_dir = Path(__file__).parent.parent

    # ONNX模型路径（优先级最高）
    # 1. 完整版 ONNX (与闪电说一致)
    high_acc_onnx_sensevoice = base_dir / "models" / "sensevoice-small"
    # 2. 量化版 ONNX
    onnx_sensevoice = base_dir / "models" / "SenseVoiceSmall-onnx"
    
    onnx_vad = base_dir / "models" / "speech_fsmn_vad_zh-cn-16k-common-onnx"

    return {
        "sensevoice_model": Path(settings.model_path),
        "vad_model": Path(settings.vad_model_path),
        "local_sensevoice": base_dir / "models" / "sensevoice_small",
        "local_vad": base_dir / "models" / "vad_model",
        "high_acc_onnx_sensevoice": high_acc_onnx_sensevoice,
        "onnx_sensevoice": onnx_sensevoice,
        "onnx_vad": onnx_vad
    }


def validate_config() -> bool:
    """验证配置"""
    model_paths = get_model_paths()

    # 检查模型路径（按优先级检查：ONNX -> PT模型）
    sensevoice_exists = (
        (model_paths["high_acc_onnx_sensevoice"] / "model.onnx").exists() or
        (model_paths["onnx_sensevoice"] / "model_quant.onnx").exists() or
        (model_paths["sensevoice_model"] / "model.pt").exists() or
        (model_paths["sensevoice_model"] / "model_quant.onnx").exists() or
        (model_paths["local_sensevoice"] / "model.pt").exists() or
        (model_paths["local_sensevoice"] / "model_quant.onnx").exists()
    )

    vad_exists = (
        (model_paths["onnx_vad"] / "model_quant.onnx").exists() or
        (model_paths["vad_model"] / "model.pt").exists() or
        (model_paths["vad_model"] / "model_quant.onnx").exists() or
        (model_paths["local_vad"] / "model.pt").exists() or
        (model_paths["local_vad"] / "model_quant.onnx").exists()
    )

    return sensevoice_exists and vad_exists


def get_cors_origins() -> list:
    """获取CORS允许的源"""
    origins = [
        "http://localhost:3000",
        "http://localhost:5173",  # Vite dev server
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        f"http://{settings.frontend_host}:{settings.frontend_port}",
        f"http://localhost:{settings.frontend_port}",
    ]

    # 添加环境变量中的额外源
    extra_origins = os.getenv("CORS_ORIGINS", "")
    if extra_origins:
        origins.extend(extra_origins.split(","))

    return origins
