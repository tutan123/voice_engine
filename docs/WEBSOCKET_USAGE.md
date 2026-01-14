# ASR WebSocket 服务使用指南 (高性能版)

本项目集成了模型预热、自动重采样和二进制传输技术，提供极速的 ASR 体验。

## 1. 模型预热 (Warmup)
服务启动时会自动执行“模型预热”。它会通过一组模拟数据运行推理，提前初始化 GPU 算子和 CPU 指令集缓存。
*   **效果**：消除“首字延迟”。如果没有预热，第一条语音的识别时间通常会比后续语音慢 1-2 秒。

## 2. 协议优化：跳过 "start" 消息
为了简化对接，我们支持**直接握手后发送数据**：
- **默认配置**：如果你直接发送二进制音频流，服务器将自动创建一个会话，并默认使用 `16000Hz` 采样率。
- **自定义配置**（推荐）：如果你的客户端采样率不是 16k（如 Godot 48k），你仍可以在开始时发送一条 `start` 消息来指定参数。

---

## 3. 浏览器端实现 (JavaScript)

浏览器录音通常使用 `44100Hz` 或 `48000Hz`。建议直接发送二进制 `Int16Array` 数据。

```javascript
const socket = new WebSocket('ws://localhost:8000/api/v1/realtime');

socket.onopen = () => {
    // 1. 发送配置 (可选，但推荐指定采样率)
    socket.send(JSON.stringify({
        "type": "start",
        "config": {
            "sample_rate": 44100, // 浏览器常用采样率
            "language": "zh"
        }
    }));
};

// 2. 发送二进制音频块 (高性能)
function sendAudioChunk(pcmBuffer) {
    // pcmBuffer 应该是 Int16 格式的 ArrayBuffer
    if (socket.readyState === WebSocket.OPEN) {
        socket.send(pcmBuffer); 
    }
}

socket.onmessage = (event) => {
    const response = JSON.parse(event.data);
    if (response.status === "result") {
        console.log("识别结果:", response.text);
    }
};
```

---

## 4. Godot 客户端实现 (GDScript)

在 Godot 中，为了性能，我们**强烈建议**使用二进制方式发送音频，而不是 Base64 编码的 JSON。

### 修改 `asr_websocket_client.gd`：

```gdscript
# 高性能二进制发送
func send_audio_binary(audio_data: PackedByteArray) -> void:
    if not is_connected or session_id == "":
        return
    
    # 直接发送二进制包，不包装成 JSON
    socket.send_binary(audio_data)

# 如果需要指定 48000Hz 采样率
func start_session_godot() -> void:
    var message = {
        "type": "start",
        "config": {
            "sample_rate": 48000, # Godot 默认通常是 48k
            "language": "zh"
        }
    }
    _send_json(message)
```

---

## 5. 常见问题 (FAQ)

### Q: 为什么直接 handshake 就能用？
A: 服务器在接收到第一个二进制包时，如果发现当前连接没有活跃会话，会自动以默认参数（16000Hz, 自动语言识别）创建一个会话。

### Q: 采样率填错了会怎样？
A: 如果你发送的是 48k 音频但没告诉服务器，识别结果会变成“快进”效果（语速极快或乱码）。通过 `start` 消息明确告诉服务器 `"sample_rate": 48000`，后端会自动完成重采样。

### Q: 怎么知道服务已经准备好了？
A: 当你启动项目看到控制台打印 `[ASREngine] 模型预热完成` 后，服务即进入最佳响应状态。
