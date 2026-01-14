#!/usr/bin/env python3
"""
模型下载脚本

用于下载SenseVoice和VAD模型到本地
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from modelscope import snapshot_download
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_sensevoice_model(local_dir: str = "./models/sensevoice_small"):
    """下载SenseVoice Small模型"""
    try:
        # 检查ONNX模型是否已存在
        script_dir = Path(__file__).parent.parent
        onnx_model = script_dir / "models" / "SenseVoiceSmall-onnx" / "model_quant.onnx"

        if onnx_model.exists():
            logger.info("ONNX SenseVoice模型已存在，跳过下载")
            return True

        logger.info("开始下载SenseVoice Small模型...")

        # 创建目录
        os.makedirs(local_dir, exist_ok=True)

        # 下载模型
        model_path = snapshot_download(
            'iic/SenseVoiceSmall',
            cache_dir=os.path.join(local_dir, '..', 'cache')
        )

        logger.info(f"SenseVoice模型下载完成: {model_path}")
        return True

    except Exception as e:
        logger.error(f"SenseVoice模型下载失败: {str(e)}")
        return False


def download_vad_model(local_dir: str = "./models/vad_model"):
    """下载VAD模型"""
    try:
        # 检查ONNX模型是否已存在
        script_dir = Path(__file__).parent.parent
        onnx_model = script_dir / "models" / "speech_fsmn_vad_zh-cn-16k-common-onnx" / "model_quant.onnx"

        if onnx_model.exists():
            logger.info("ONNX VAD模型已存在，跳过下载")
            return True

        logger.info("开始下载VAD模型...")

        # 创建目录
        os.makedirs(local_dir, exist_ok=True)

        # 下载模型
        model_path = snapshot_download(
            'iic/speech_fsmn_vad_zh-cn-16k-common-pytorch',
            cache_dir=os.path.join(local_dir, '..', 'cache')
        )

        logger.info(f"VAD模型下载完成: {model_path}")
        return True

    except Exception as e:
        logger.error(f"VAD模型下载失败: {str(e)}")
        return False


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="下载Voice Engine模型")
    parser.add_argument(
        "--sensevoice-dir",
        default="./models/sensevoice_small",
        help="SenseVoice模型保存目录"
    )
    parser.add_argument(
        "--vad-dir",
        default="./models/vad_model",
        help="VAD模型保存目录"
    )
    parser.add_argument(
        "--only-sensevoice",
        action="store_true",
        help="只下载SenseVoice模型"
    )
    parser.add_argument(
        "--only-vad",
        action="store_true",
        help="只下载VAD模型"
    )

    args = parser.parse_args()

    success_count = 0
    total_count = 0

    # 下载SenseVoice模型
    if not args.only_vad:
        total_count += 1
        if download_sensevoice_model(args.sensevoice_dir):
            success_count += 1

    # 下载VAD模型
    if not args.only_sensevoice:
        total_count += 1
        if download_vad_model(args.vad_dir):
            success_count += 1

    if success_count == total_count:
        logger.info(f"✅ 所有模型下载完成 ({success_count}/{total_count})")
        return 0
    else:
        logger.error(f"❌ 部分模型下载失败 ({success_count}/{total_count})")
        return 1


if __name__ == "__main__":
    sys.exit(main())
