#!/usr/bin/env python3
"""
基础功能测试脚本
"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    """测试导入"""
    try:
        from app.config import settings
        from app.models.request_models import ASRConfig
        from app.models.response_models import ASRResult
        from app.utils.audio_utils import AudioProcessor
        from app.utils.text_utils import TextProcessor
        print("OK: 导入测试通过")
        return True
    except ImportError as e:
        print(f"ERROR: 导入测试失败: {e}")
        return False

def test_config():
    """测试配置"""
    try:
        from app.config import settings, validate_config
        print(f"OK: 配置加载成功 - 端口: {settings.port}, 设备: {settings.device}")
        return True
    except Exception as e:
        print(f"ERROR: 配置测试失败: {e}")
        return False

def test_models():
    """测试数据模型"""
    try:
        from app.models.request_models import ASRConfig, StreamConfig
        from app.models.response_models import ASRResult, Timestamp

        # 创建测试配置
        config = ASRConfig(language="zh", use_itn=True)
        result = ASRResult(text="测试文本", language="zh", confidence=0.95)

        print("OK: 数据模型测试通过")
        return True
    except Exception as e:
        print(f"ERROR: 数据模型测试失败: {e}")
        return False

def test_utils():
    """测试工具函数"""
    try:
        from app.utils.audio_utils import AudioProcessor
        from app.utils.text_utils import TextProcessor

        # 测试音频处理器
        audio_info = AudioProcessor.get_audio_info([1.0, 2.0, 3.0], 16000)
        assert audio_info['samples'] == 3

        # 测试文本处理器
        clean_text, emotion, events = TextProcessor.format_rich_text("你好<|HAPPY|>")
        assert clean_text == "你好"
        assert emotion == "HAPPY"

        print("OK: 工具函数测试通过")
        return True
    except Exception as e:
        print(f"ERROR: 工具函数测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("Voice Engine 基础测试")
    print("=" * 40)

    tests = [
        ("导入测试", test_imports),
        ("配置测试", test_config),
        ("数据模型测试", test_models),
        ("工具函数测试", test_utils),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"ERROR: {test_name} 失败")
        except Exception as e:
            print(f"ERROR: {test_name} 异常: {e}")

    print("=" * 40)
    if passed == total:
        print(f"SUCCESS: 所有测试通过 ({passed}/{total})")
        return 0
    else:
        print(f"WARNING: 部分测试失败 ({passed}/{total})")
        return 1

if __name__ == "__main__":
    sys.exit(main())
