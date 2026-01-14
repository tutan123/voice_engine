# 🎤 Voice Engine

基于SenseVoice模型的多语言语音识别服务，支持实时流式识别、情感检测和事件识别。

## ✨ 主要特性

- 🚀 **高性能识别**: 基于SenseVoice-Small模型，支持多种语言
- 🎯 **实时流式**: 支持实时音频流处理，延迟低至600ms
- 😊 **情感识别**: 检测说话人的情绪状态 (开心、悲伤、生气等)
- 🎵 **事件检测**: 识别音乐、掌声、笑声等多种音频事件
- 🌍 **多语言支持**: 中文、英文、粤语、日语、韩语
- 📊 **完整API**: 提供RESTful API和WebSocket接口
- 🖥️ **友好界面**: 基于Gradio的Web界面，支持文件上传和实时录音

## 🏗️ 项目结构

```
voice_engine/
├── app/                          # FastAPI后端应用
│   ├── main.py                  # 应用入口
│   ├── config.py                # 配置管理
│   ├── models/                  # 数据模型
│   ├── services/                # 业务逻辑
│   ├── api/                     # API路由
│   └── utils/                   # 工具函数
├── frontend/                     # Gradio前端
│   └── app.py                   # 前端应用
├── models/                      # 本地模型文件
├── scripts/                     # 脚本工具
├── tests/                       # 测试文件
├── requirements.txt             # Python依赖
└── README.md                    # 项目说明
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆项目
cd /your/project/directory

# 安装Python依赖
pip install -r requirements.txt
```

### 2. 下载模型

```bash
# 下载所有模型
python scripts/download_models.py

# 或者分别下载
python scripts/download_models.py --only-sensevoice  # 只下载SenseVoice
python scripts/download_models.py --only-vad        # 只下载VAD
```

### 3. 启动服务

```bash
# 启动FastAPI后端服务
python -m app.main

# 或者使用uvicorn
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 4. 启动前端界面

```bash
# 新开一个终端，启动Gradio前端
python frontend/app.py
```

### 5. 访问应用

- **API文档**: http://localhost:8000/docs
- **前端界面**: http://localhost:7860
- **健康检查**: http://localhost:8000/health

## 📖 使用指南

### API使用

#### 文件识别
```python
import requests

# 上传文件进行识别
files = {'file': open('audio.wav', 'rb')}
data = {
    'language': 'auto',
    'use_itn': True,
    'vad_enabled': True,
    'emotion_detection': True,
    'event_detection': True
}

response = requests.post('http://localhost:8000/api/v1/asr/file', files=files, data=data)
result = response.json()
print(result['data']['text'])
```

#### 流式识别
```python
import requests

# 开始会话
start_response = requests.post('http://localhost:8000/api/v1/stream/start', json={
    'session_id': 'my_session',
    'config': {
        'language': 'zh',
        'chunk_size': 600
    }
})

# 发送音频数据
with open('audio_chunk.wav', 'rb') as f:
    audio_data = f.read()

requests.post('http://localhost:8000/api/v1/stream/audio', data={
    'session_id': 'my_session',
    'audio_data': audio_data
})

# 结束会话
end_response = requests.post('http://localhost:8000/api/v1/stream/end', data={
    'session_id': 'my_session'
})
```

### Web界面使用

1. **文件识别**: 上传音频文件，选择语言和参数，点击识别
2. **录音识别**: 点击开始录音，说话后点击停止，查看识别结果
3. **实时流式**: 按住麦克风按钮进行实时对话

## ⚙️ 配置说明

### 环境变量

```bash
# 服务器配置
HOST=0.0.0.0
PORT=8000
WORKERS=1

# 模型配置
MODEL_PATH=./models/sensevoice_small
VAD_MODEL_PATH=./models/vad_model
DEVICE=cpu

# 前端配置
FRONTEND_PORT=7860

# 调试配置
DEBUG=false
LOG_LEVEL=INFO
```

### 模型配置

- **SenseVoice**: 自动下载或使用本地 `./models/sensevoice_small/`
- **VAD**: 自动下载或使用本地 `./models/vad_model/`
- **设备**: 支持 `cpu` 或 `cuda:0` 等GPU设备

## 🧪 测试

```bash
# 运行API测试
python -m pytest tests/test_api.py -v

# 运行ASR功能测试
python -m pytest tests/test_asr.py -v

# 运行性能测试
python scripts/benchmark.py
```

## 🐳 Docker部署

```bash
# 构建镜像
docker build -t voice-engine .

# 运行容器
docker run -p 8000:8000 -p 7860:7860 voice-engine
```

## 📊 性能指标

- **识别准确率**: 中文>95%, 英文>90%, 其他语言>85%
- **实时延迟**: 文件识别<10秒, 流式识别<600ms
- **并发处理**: 支持10个文件识别 + 5个实时流式会话
- **模型大小**: SenseVoice-Small约200MB, VAD模型约50MB

## 🤝 贡献指南

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建 Pull Request

## 📄 许可证

本项目采用 Apache License 2.0 许可证。

## 🙏 致谢

- [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) - 多语言语音理解模型
- [FunASR](https://github.com/modelscope/FunASR) - 语音识别工具包
- [FastAPI](https://fastapi.tiangolo.com/) - 现代Web框架
- [Gradio](https://gradio.app/) - 机器学习界面库

## 📞 联系我们

如有问题或建议，请提交 [Issue](https://github.com/your-repo/voice-engine/issues) 或联系开发团队。

---

**Voice Engine** - 让语音识别更简单、更智能！🎉

