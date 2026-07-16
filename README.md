# video-dub

把任意视频（英文/日文）自动翻译配音到中文。本地跑，voice clone 走本地 ComfyUI workflow kit。

## 快速开始

### 第一次使用（双击安装）

1. 双击 `install.bat`
   - 自动建 venv，装 torch + whisperx + ollama-client + PySide6
   - 首次装会下载 torch (~800MB)，需要几分钟

2. 编辑 `.env`
   - 填 `HF_ENDPOINT=https://hf-mirror.com`（中国用户加速模型下载）
   - 可选：填 `HF_TOKEN`（用于说话人聚类）

3. 启动 ComfyUI（用于 TTS/voice clone）

### 日常使用

- **GUI**：双击 `video-dub.bat`
- **命令行**：
  ```cmd
  video-dub.cmd --input video.mp4 --target-lang zh
  video-dub.cmd --input video.mp4 --target-lang zh --dry-run
  video-dub.cmd --input video.mp4 --resume
  ```

输出落在 `outputs/<job-id>/out.mp4`。

## 依赖

- **ffmpeg**：必须 PATH 中有。`choco install ffmpeg` 或 https://www.gyan.dev/ffmpeg/builds/
- **Ollama**：本地跑翻译模型。https://ollama.com/download
- **ComfyUI**：本地 TTS 服务，默认 8188 端口

## 配置

`configs/default.yaml` 改模型、采样率、对齐容差等参数。

## 详细文档

见 [CLAUDE.md](./CLAUDE.md)。