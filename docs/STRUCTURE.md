# Voice Engine 项目结构

## 目录结构

```
voice_engine/
├── server/              # 后端服务代码
│   ├── api/            # API路由
│   ├── models/         # 数据模型
│   ├── services/       # 业务逻辑服务
│   ├── utils/          # 工具函数
│   ├── config.py       # 配置管理
│   └── main.py         # FastAPI应用入口
│
├── frontend/           # 前端代码
│   └── app.py         # Gradio前端应用
│
├── scripts/            # 脚本文件
│   └── download_models.py  # 模型下载脚本
│
├── models/             # 本地模型存储目录
│   ├── sensevoice_small/
│   └── vad_model/
│
├── logs/               # 日志文件
│
├── start.py           # 启动脚本
├── requirements.txt   # Python依赖
└── README.md         # 项目说明
```

## 模型使用

项目优先使用ONNX模型：
1. **外部ONNX模型**（优先级最高）：
   - `../VOICE/SenseVoiceSmall-onnx/model_quant.onnx`
   - `../VOICE/speech_fsmn_vad_zh-cn-16k-common-onnx/model_quant.onnx`

2. **本地ONNX模型**：
   - `models/sensevoice_small/model_quant.onnx`
   - `models/vad_model/model_quant.onnx`

3. **PyTorch模型**（备用）：
   - `models/sensevoice_small/model.pt`
   - `models/vad_model/model.pt`

## 运行环境

使用 `speech` conda环境：
```bash
conda activate speech
cd voice_engine
python start.py
```

## 依赖说明

- **onnxruntime**: ONNX模型推理引擎（funasr-onnx内部使用）
- **funasr-onnx**: ONNX模型封装库（优先使用）
- **funasr**: PyTorch模型库（备用）

## API端点

- API文档: http://localhost:8000/docs
- 前端界面: http://localhost:7860
- 健康检查: http://localhost:8000/health








