#!/usr/bin/env python3
"""
Voice Engine 启动脚本

启动完整的语音识别服务，包括FastAPI后端和Gradio前端
"""

import os
import sys
import time
import subprocess
import signal
import argparse
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from server.config import settings
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def check_dependencies():
    """检查依赖"""
    try:
        import fastapi
        import gradio
        try:
            import funasr_onnx
            logger.info("检测到funasr-onnx，将使用ONNX模型")
        except ImportError:
            try:
                import funasr
                logger.info("检测到funasr，将使用PyTorch模型")
            except ImportError:
                raise ImportError("需要安装funasr-onnx或funasr")
        logger.info("✅ 依赖检查通过")
        return True
    except ImportError as e:
        logger.error(f"❌ 缺少依赖: {e}")
        logger.info("请运行: pip install -r requirements.txt")
        return False


def download_models():
    """下载模型"""
    from scripts.download_models import download_sensevoice_model, download_vad_model

    logger.info("正在检查模型...")
    models_dir = project_root / "models"

    sensevoice_dir = models_dir / "sensevoice_small"
    vad_dir = models_dir / "vad_model"

    need_download = False

    # 检查SenseVoice模型
    if not (sensevoice_dir / "model.pt").exists() and not (sensevoice_dir / "model_quant.onnx").exists():
        need_download = True
        logger.info("未找到SenseVoice模型，需要下载")

    # 检查VAD模型
    if not (vad_dir / "model.pt").exists() and not (vad_dir / "model_quant.onnx").exists():
        need_download = True
        logger.info("未找到VAD模型，需要下载")

    if need_download:
        logger.info("开始下载模型...")
        download_sensevoice_model(str(sensevoice_dir))
        download_vad_model(str(vad_dir))
        logger.info("✅ 模型下载完成")
    else:
        logger.info("✅ 模型已存在，跳过下载")


def start_backend():
    """启动后端服务"""
    logger.info("启动FastAPI后端服务...")

    cmd = [
        sys.executable, "-m", "uvicorn",
        "server.main:app",
        "--host", settings.host,
        "--port", str(settings.port)
    ]

    if settings.debug:
        cmd.append("--reload")

    return subprocess.Popen(cmd, cwd=str(project_root))


def start_frontend():
    """启动前端服务"""
    logger.info("启动Gradio前端服务...")

    cmd = [
        sys.executable, "frontend/app.py"
    ]

    env = os.environ.copy()
    env["FRONTEND_PORT"] = str(settings.frontend_port)

    return subprocess.Popen(cmd, cwd=str(project_root), env=env)


def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description="Voice Engine 启动脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python start.py                    # 使用默认配置（自动选择模型）
  python start.py --model-type auto  # 自动选择模型（默认）
  python start.py --model-type high_acc  # 使用完整版 ONNX 模型（高精度）
  python start.py --model-type quantized  # 使用量化版 ONNX 模型（速度快）
        """
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["auto", "high_acc", "quantized"],
        default=None,
        help="模型类型: auto (自动选择), high_acc (完整版ONNX), quantized (量化版ONNX). 默认: auto"
    )
    
    args = parser.parse_args()
    
    # 如果提供了命令行参数，设置环境变量（优先级最高）
    if args.model_type is not None:
        os.environ["MODEL_TYPE"] = args.model_type
        logger.info(f"通过命令行参数设置模型类型: {args.model_type}")
    
    print("Voice Engine 启动器")
    print("=" * 50)
    
    # 显示当前模型类型配置
    model_type = os.getenv("MODEL_TYPE", "auto")
    print(f"模型类型: {model_type}")
    print("=" * 50)

    # 检查依赖
    if not check_dependencies():
        sys.exit(1)

    # 下载模型
    try:
        download_models()
    except Exception as e:
        logger.error(f"模型下载失败: {e}")
        logger.info("将使用在线模型，性能可能较慢")

    # 启动服务
    processes = []

    try:
        # 启动后端
        backend_process = start_backend()
        processes.append(("FastAPI后端", backend_process))

        # 等待后端启动
        time.sleep(3)

        # 启动前端
        frontend_process = start_frontend()
        processes.append(("Gradio前端", frontend_process))

        print("\n" + "=" * 50)
        print("Voice Engine 已启动!")
        print(f"API文档: http://localhost:{settings.port}/docs")
        print(f"前端界面: http://localhost:{settings.frontend_port}")
        print(f"WebSocket ASR: ws://localhost:{settings.port}/api/v1/realtime")
        print(f"健康检查: http://localhost:{settings.port}/health")
        print("=" * 50)
        print("按 Ctrl+C 停止服务")
        print("=" * 50)

        # 等待用户中断
        try:
            # 保持运行，监控子进程
            while True:
                time.sleep(1)
                # 检查进程是否还在运行
                for name, process in processes:
                    if process.poll() is not None:
                        logger.error(f"{name} 进程异常退出")
                        raise KeyboardInterrupt()

        except KeyboardInterrupt:
            logger.info("正在停止服务...")

        # 停止所有进程
        for name, process in processes:
            try:
                process.terminate()
                process.wait(timeout=5)
                logger.info(f"{name} 已停止")
            except subprocess.TimeoutExpired:
                process.kill()
                logger.info(f"{name} 已强制停止")

        logger.info("所有服务已停止")

    except Exception as e:
        logger.error(f"启动失败: {e}")
        # 清理进程
        for name, process in processes:
            try:
                process.kill()
            except:
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
