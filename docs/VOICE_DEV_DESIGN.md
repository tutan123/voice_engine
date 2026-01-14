# Voice Engine 开发设计文档

## 技术栈选型

### 后端框架
- **FastAPI**: 高性能异步Web框架，支持自动API文档生成
- **Uvicorn**: ASGI服务器，支持异步处理和WebSocket
- **Pydantic**: 数据验证和序列化

### 语音处理
- **FunASR**: 语音识别框架，集成SenseVoice模型
- **SenseVoice-Small**: 主ASR模型 (PyTorch/ONNX)
- **FSMN-VAD**: 语音活动检测模型
- **Torchaudio**: 音频处理库

### 前端界面
- **Gradio**: 快速构建机器学习Web界面
- **WebSocket**: 实时通信支持

### 部署和容器化
- **Docker**: 容器化部署
- **Poetry/Pip**: Python依赖管理
- **NVIDIA Docker**: GPU支持 (可选)

## 项目结构

```
voice_engine/
├── app/                          # 应用主目录
│   ├── __init__.py
│   ├── main.py                  # FastAPI应用入口
│   ├── config.py                # 配置管理
│   ├── models/                  # 数据模型
│   │   ├── __init__.py
│   │   ├── request_models.py    # 请求模型
│   │   └── response_models.py   # 响应模型
│   ├── services/                # 业务逻辑层
│   │   ├── __init__.py
│   │   ├── asr_engine.py        # ASR引擎核心
│   │   ├── vad_processor.py     # VAD处理
│   │   ├── stream_processor.py  # 流式处理
│   │   └── file_processor.py    # 文件处理
│   ├── api/                     # API路由
│   │   ├── __init__.py
│   │   ├── routes/              # 路由定义
│   │   │   ├── __init__.py
│   │   │   ├── asr.py           # ASR相关路由
│   │   │   ├── stream.py        # 流式相关路由
│   │   │   └── websocket.py     # WebSocket路由
│   │   └── dependencies.py      # 依赖注入
│   └── utils/                   # 工具函数
│       ├── __init__.py
│       ├── audio_utils.py       # 音频处理工具
│       ├── text_utils.py        # 文本处理工具
│       └── logger.py            # 日志配置
├── frontend/                     # Gradio前端
│   ├── __init__.py
│   ├── app.py                   # Gradio应用
│   ├── components/              # UI组件
│   │   ├── __init__.py
│   │   ├── file_upload.py       # 文件上传组件
│   │   ├── recorder.py          # 录音组件
│   │   ├── streamer.py          # 流式组件
│   │   └── display.py           # 显示组件
│   └── styles/                  # 样式文件
├── models/                      # 本地模型文件
│   ├── sensevoice_small/        # SenseVoice模型
│   └── vad_model/               # VAD模型
├── tests/                       # 测试文件
│   ├── __init__.py
│   ├── test_api.py              # API测试
│   ├── test_asr.py              # ASR功能测试
│   └── test_stream.py           # 流式测试
├── docs/                        # 文档
│   ├── api.md                   # API文档
│   └── deployment.md            # 部署文档
├── scripts/                     # 脚本
│   ├── download_models.py       # 模型下载脚本
│   ├── setup.py                 # 环境设置脚本
│   └── benchmark.py             # 性能测试脚本
├── requirements.txt             # Python依赖
├── Dockerfile                   # Docker配置
├── docker-compose.yml           # Docker Compose配置
├── pyproject.toml               # Poetry配置
└── README.md                    # 项目说明
```

## 核心模块设计

### ASR引擎模块 (services/asr_engine.py)

```python
class ASREngine:
    def __init__(self, model_path: str, vad_model_path: str, device: str = "cpu"):
        # 初始化SenseVoice模型
        # 初始化VAD模型
        # 配置参数

    async def recognize_file(self, audio_file: bytes, config: ASRConfig) -> ASRResult:
        # 文件识别逻辑
        # VAD处理
        # SenseVoice推理
        # 结果后处理

    async def recognize_stream(self, audio_chunk: bytes, session_id: str) -> ASRResult:
        # 流式识别逻辑
        # 缓存管理
        # 实时推理

    def process_emotion_and_events(self, raw_text: str) -> ProcessedResult:
        # 情感和事件标签处理
        # 文本格式化
```

### 流式处理器 (services/stream_processor.py)

```python
class StreamProcessor:
    def __init__(self, asr_engine: ASREngine):
        self.asr_engine = asr_engine
        self.sessions = {}  # 会话管理

    async def start_session(self, session_id: str, config: StreamConfig):
        # 创建新会话
        # 初始化缓存

    async def process_audio_chunk(self, session_id: str, audio_data: bytes):
        # 处理音频块
        # 累积音频数据
        # 触发识别

    async def end_session(self, session_id: str):
        # 结束会话
        # 清理资源
```

### API路由设计

#### 文件识别路由 (api/routes/asr.py)
```python
@router.post("/file", response_model=ASRResponse)
async def recognize_file(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    use_itn: bool = Form(True),
    vad_enabled: bool = Form(True)
):
    # 文件上传处理
    # 参数验证
    # 调用ASR引擎
    # 返回结果
```

#### 流式识别路由 (api/routes/stream.py)
```python
@router.post("/stream/start")
async def start_stream_session(config: StreamConfig):
    # 创建流式会话

@router.post("/stream/audio")
async def process_stream_audio(session_id: str, audio_data: bytes):
    # 处理流式音频数据

@router.post("/stream/end")
async def end_stream_session(session_id: str):
    # 结束流式会话
```

#### WebSocket路由 (api/routes/websocket.py)
```python
@router.websocket("/realtime")
async def realtime_asr(websocket: WebSocket):
    # WebSocket连接处理
    # 实时音频流处理
    # 双向通信
```

## 数据模型设计

### 请求模型 (models/request_models.py)

```python
class ASRConfig(BaseModel):
    language: str = "auto"
    use_itn: bool = True
    vad_enabled: bool = True
    emotion_detection: bool = True
    event_detection: bool = True
    batch_size_s: int = 60

class StreamConfig(ASRConfig):
    chunk_size: int = 600  # ms
    merge_vad: bool = True
    merge_length_s: int = 15

class RealtimeConfig(StreamConfig):
    buffer_size: int = 5  # 缓冲区大小
    response_interval: int = 200  # 响应间隔(ms)
```

### 响应模型 (models/response_models.py)

```python
class ASRResult(BaseModel):
    text: str
    language: str
    confidence: float
    emotion: Optional[str] = None
    events: List[str] = []
    timestamps: List[Timestamp] = []

class Timestamp(BaseModel):
    start: float
    end: float
    text: str

class APIResponse(BaseModel):
    status: str
    message: str
    data: Optional[Dict] = None

class ASRResponse(APIResponse):
    data: ASRResult
```

## 依赖管理

### Python依赖 (requirements.txt)

```
fastapi==0.104.1
uvicorn[standard]==0.24.0
pydantic==2.5.0
python-multipart==0.0.6

# ASR相关
funasr==1.0.27
modelscope==1.11.0
torch>=2.0.0
torchaudio>=2.0.0
numpy>=1.21.0
librosa>=0.10.0

# 前端
gradio==4.8.0

# 工具库
aiofiles==23.2.1
python-dotenv==1.0.0
loguru==0.7.2
```

### 模型依赖

- **SenseVoice-Small**: 本地模型文件
- **FSMN-VAD**: 语音活动检测模型
- **可选**: ONNX版本以提高推理速度

## 配置管理

### 环境变量配置

```bash
# 服务器配置
HOST=0.0.0.0
PORT=8000
WORKERS=4

# 模型配置
MODEL_PATH=./models/sensevoice_small
VAD_MODEL_PATH=./models/vad_model
DEVICE=cpu  # 或 cuda:0

# 音频配置
SAMPLE_RATE=16000
MAX_AUDIO_LENGTH=300  # 秒

# 安全配置
MAX_FILE_SIZE=100MB
RATE_LIMIT=10  # 请求/分钟
```

## 部署方案

### Docker部署

```dockerfile
FROM python:3.10-slim

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 复制依赖文件
COPY requirements.txt .
COPY pyproject.toml .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY . .

# 创建模型目录
RUN mkdir -p models

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Docker Compose配置

```yaml
version: '3.8'

services:
  voice-engine:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models:ro
      - ./logs:/app/logs
    environment:
      - DEVICE=cpu
    restart: unless-stopped

  gradio-frontend:
    build:
      context: .
      dockerfile: Dockerfile.frontend
    ports:
      - "7860:7860"
    depends_on:
      - voice-engine
    environment:
      - API_URL=http://voice-engine:8000
```

## 性能优化

### 模型优化
- **量化**: 使用ONNX模型进行INT8量化
- **缓存**: 实现模型权重缓存
- **批处理**: 支持动态批处理以提高GPU利用率

### 内存管理
- **音频缓冲**: 流式处理时控制内存使用
- **会话清理**: 自动清理超时的流式会话
- **资源池**: 复用ASR引擎实例

### 并发处理
- **异步处理**: 使用asyncio进行异步处理
- **连接池**: 管理数据库和外部API连接
- **负载均衡**: 支持多实例部署

## 测试策略

### 单元测试
- 模型推理功能测试
- API接口测试
- 数据验证测试

### 集成测试
- 端到端API流程测试
- 前后端集成测试
- 流式处理测试

### 性能测试
- 并发请求测试
- 内存使用测试
- 响应时间测试

### 音频测试数据
- 不同语言的音频样本
- 不同质量的音频文件
- 长音频文件测试
- 实时音频流测试

## 监控和日志

### 日志配置
- 使用loguru进行结构化日志
- 不同级别日志输出到不同文件
- 支持日志轮转和压缩

### 监控指标
- API响应时间
- 识别准确率
- 系统资源使用
- 错误率统计

### 健康检查
- 应用健康状态检查
- 模型加载状态检查
- 依赖服务状态检查

## 开发环境设置

### 本地开发
```bash
# 克隆项目
git clone <repository>
cd voice_engine

# 安装依赖
pip install -r requirements.txt

# 下载模型 (可选)
python scripts/download_models.py

# 运行后端
uvicorn app.main:app --reload

# 运行前端 (新终端)
python frontend/app.py
```

### 开发工具
- **Black**: 代码格式化
- **Flake8**: 代码检查
- **Pytest**: 单元测试
- **Pre-commit**: Git钩子管理

---

本文档详细描述了Voice Engine项目的开发设计，包括技术栈选型、项目结构、核心模块设计、部署方案等内容，为开发团队提供技术实现指导。

