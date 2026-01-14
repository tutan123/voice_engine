# 语音引擎加速技术介绍 (ASR Acceleration Techniques)

本项目参考了“闪电说” (Shandianshuo) 等高效语音输入法的实现，集成了以下核心加速技术，确保语音转文字（ASR）的极速响应：

## 1. 模型量化 (Quantization)
*   **INT8 量化**: 我们使用了 SenseVoiceSmall 的 ONNX 量化版本 (`model_quant.onnx`)。
*   **原理**: 将模型权重从 FP32（32位浮点数）压缩为 INT8（8位整数）。这不仅减少了模型大小（约 75%），还利用现代 CPU 的 SIMD 指令集（如 AVX-512, AMX）大幅提升了计算速度。
*   **效果**: 在普通 CPU 上，推理速度通常能提升 3-4 倍，同时精度损失极小。

## 2. ONNX Runtime 推理优化
*   **计算图优化**: ONNX Runtime 对推理计算图进行了常量折叠、算子融合（如 Conv + ReLU 融合）等优化。
*   **本地并行执行**: 通过设置 `intra_op_num_threads` 和 `inter_op_num_threads`，充分利用多核 CPU。
*   **内存重用**: 推理引擎会自动优化内存分配，减少实时处理中的垃圾回收 (GC) 抖动。

## 3. 实时流式处理 (Streaming Architecture)
*   **分片预测 (Chunk-based Inference)**: 不需要等待用户说完整个句子，音频以小块 (Chunks) 形式发送到后端。
*   **上下文保留**: 模型能够在处理当前分片时保留之前的状态，实现增量识别。
*   **WebSocket 双工通信**: 使用低延迟的 WebSocket 协议，实现音频数据上传和文字结果下发的并发处理。

## 4. 自动采样率匹配 (Auto-Resampling)
*   **高效重采样**: 针对不同客户端（如 Godot 48000Hz, Chrome 44100Hz）自动检测并使用高效算法（如 `soxr` 或 `librosa`）将其重采样至模型要求的 16000Hz。
*   **前端处理**: 尽量在数据进入推理引擎前完成归一化处理，减少模型负担。

## 5. 静音检测与过滤 (VAD)
*   **FSMN-VAD**: 集成了高效的 FSMN 语音活动检测模型。
*   **原理**: 自动识别并过滤静音片段，只对有意义的语音进行 ASR 推理，极大减少了无效计算。

## 6. 异步服务架构
*   **FastAPI + Python Asyncio**: 后端采用异步架构，能够同时处理多个并发连接，而不会阻塞主线程。
*   **非阻塞推理**: ASR 推理任务运行在独立的线程池中，确保 Web 服务的响应能力。
