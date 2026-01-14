#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FastAPI接口测试脚本
测试语音识别服务的各个接口
"""

import requests
import base64
import numpy as np
import time
import sys
import os
from pathlib import Path

# 设置Windows控制台编码为UTF-8
if sys.platform == 'win32':
    os.system('chcp 65001 >nul 2>&1')
    sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None

# API基础URL
API_BASE_URL = "http://localhost:8000/api/v1"


def test_health():
    """测试健康检查接口"""
    print("=" * 50)
    print("测试健康检查接口...")
    try:
        response = requests.get(f"{API_BASE_URL.replace('/api/v1', '')}/health", timeout=5)
        response.raise_for_status()
        data = response.json()
        print(f"✅ 健康检查成功: {data}")
        return True
    except Exception as e:
        print(f"❌ 健康检查失败: {e}")
        return False


def generate_test_audio(duration_seconds=2, sample_rate=16000):
    """生成测试音频数据（正弦波）"""
    t = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds))
    # 生成440Hz的正弦波
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    # 转换为int16
    audio_int16 = (audio * 32767).astype(np.int16)
    # 转换为字节
    return audio_int16.tobytes()


def test_stream_api():
    """测试流式识别API"""
    print("=" * 50)
    print("测试流式识别API...")
    
    try:
        # 1. 开始会话
        print("\n1. 创建流式会话...")
        start_response = requests.post(
            f"{API_BASE_URL}/stream/start",
            json={
                "session_id": "test_session_123",
                "config": {
                    "language": "zh",
                    "use_itn": True,
                    "vad_enabled": True,
                    "emotion_detection": False,
                    "event_detection": False,
                    "chunk_size": 600,
                    "merge_vad": True,
                    "merge_length_s": 15
                }
            },
            timeout=10
        )
        start_response.raise_for_status()
        start_data = start_response.json()
        print(f"✅ 会话创建成功: {start_data}")
        
        session_id = start_data.get("data", {}).get("session_id")
        if not session_id:
            print("❌ 未获取到session_id")
            return False
        
        # 2. 发送音频数据
        print("\n2. 发送音频数据...")
        audio_bytes = generate_test_audio(duration_seconds=1, sample_rate=16000)
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        audio_response = requests.post(
            f"{API_BASE_URL}/stream/audio",
            json={
                "session_id": session_id,
                "audio_data": audio_base64,
                "is_final": False
            },
            timeout=30
        )
        audio_response.raise_for_status()
        audio_data = audio_response.json()
        print(f"✅ 音频数据发送成功: {audio_data.get('status')}")
        
        # 3. 结束会话
        print("\n3. 结束会话...")
        time.sleep(0.5)  # 等待一下
        
        end_response = requests.post(
            f"{API_BASE_URL}/stream/end",
            json={
                "session_id": session_id
            },
            timeout=10
        )
        end_response.raise_for_status()
        end_data = end_response.json()
        print(f"✅ 会话结束成功: {end_data.get('status')}")
        
        if end_data.get("data"):
            result = end_data.get("data", {})
            print(f"   识别结果: {result.get('text', '无')}")
            print(f"   置信度: {result.get('confidence', 0):.2f}")
        
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"❌ 请求失败: {e}")
        if hasattr(e, 'response') and e.response is not None:
            try:
                print(f"   响应内容: {e.response.text}")
            except:
                pass
        return False
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_file_upload():
    """测试文件上传识别"""
    print("=" * 50)
    print("测试文件上传识别...")
    
    try:
        # 生成WAV文件
        import tempfile
        import soundfile as sf
        
        audio_bytes = generate_test_audio(duration_seconds=1, sample_rate=16000)
        # 转换为numpy数组
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_float = audio_int16.astype(np.float32) / 32768.0
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            sf.write(tmp_file.name, audio_float, 16000)
            tmp_path = tmp_file.name
        
        try:
            with open(tmp_path, 'rb') as f:
                files = {'file': ('test.wav', f, 'audio/wav')}
                data = {
                    'language': 'zh',
                    'use_itn': 'true',
                    'vad_enabled': 'true',
                    'emotion_detection': 'false',
                    'event_detection': 'false'
                }
                
                response = requests.post(
                    f"{API_BASE_URL}/asr/file",
                    files=files,
                    data=data,
                    timeout=30
                )
                response.raise_for_status()
                result = response.json()
                print(f"✅ 文件识别成功: {result.get('status')}")
                
                if result.get("data"):
                    asr_result = result.get("data", {})
                    print(f"   识别结果: {asr_result.get('text', '无')}")
                    print(f"   置信度: {asr_result.get('confidence', 0):.2f}")
                
                return True
        finally:
            import os
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
                
    except Exception as e:
        print(f"❌ 文件识别测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("Voice Engine API 测试脚本")
    print("=" * 50)
    
    # 检查服务是否运行
    if not test_health():
        print("\n❌ 服务未运行，请先启动服务: python start.py")
        sys.exit(1)
    
    # 测试流式API
    stream_success = test_stream_api()
    
    # 测试文件上传
    file_success = test_file_upload()
    
    # 总结
    print("\n" + "=" * 50)
    print("测试总结:")
    print(f"  健康检查: ✅")
    print(f"  流式识别: {'✅' if stream_success else '❌'}")
    print(f"  文件识别: {'✅' if file_success else '❌'}")
    print("=" * 50)
    
    if stream_success and file_success:
        print("\n🎉 所有测试通过！")
        return 0
    else:
        print("\n⚠️  部分测试失败，请检查日志")
        return 1


if __name__ == "__main__":
    sys.exit(main())

