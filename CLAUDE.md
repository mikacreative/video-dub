# video-dub

把任意视频（英文/日文）自动翻译配音到中文的本地工具链。

不做口型对齐。只做时值匹配 + 高质量 voice clone + remux。

## 链路

```
video.mp4
  → ffmpeg 拆音轨
  → WhisperX ASR + 说话人聚类 + 时间戳
  → 翻译（中）
  → ComfyUI TTS workflow（voice clone，按句生成 wav）
  → 时长对齐（变速 + silence padding）
  → ffmpeg remux（新音轨 + 原视频流 + 新字幕）
  → out.mp4
```

## 目录约定

| 目录 | 用途 | 入 git |
|---|---|---|
| `pipeline/` | 主流程编排（CLI 入口） | ✓ |
| `asr/` | 语音识别 + 说话人聚类 | ✓ |
| `translate/` | 翻译（GPT 或本地模型） | ✓ |
| `tts/` | 调 ComfyUI `/prompt` API，按句提交 voice clone | ✓ |
| `align/` | 时长对齐、silence padding、变速 | ✓ |
| `mux/` | ffmpeg remux + 字幕烧录 | ✓ |
| `configs/` | 配置文件（语言对、模型路径、API 端点） | ✓ |
| `scripts/` | 一次性脚本、调试用 | ✓ |
| `inputs/` | 原始视频输入 | ✗ gitignore |
| `outputs/` | 输出视频 | ✗ gitignore |
| `refs/` | voice clone 参考音频 | ✗ gitignore |

中间产物（拆出的 wav、句子 wav、对齐后的 wav、字幕 srt）默认落 `outputs/<job-id>/`，job 结束不自动清理，方便排查。

## 命名规范

- 模块小写蛇形：`asr/whisperx_runner.py`
- Job ID 用 8 位短 hash：`outputs/a1b2c3d4/`
- 中间文件名固定：`01_source.wav`、`02_segments.json`、`03_translated.json`、`04_tts/`、`05_aligned.wav`、`06_subs.srt`、`out.mp4`

## 技术栈

- Python 3.11+，依赖管理用 `uv`（见下）
- 视频/音频：ffmpeg（必须 PATH 可用）
- ASR：WhisperX（说话人聚类走 pyannote）
- 翻译：默认 GPT-4o-mini，可换本地模型
- TTS：本地 ComfyUI workflow kit，HTTP 调 `/prompt`
- 时长对齐：ffmpeg `atempo` 链 + sox（atempo 单次限制 0.5–2.0，超出链式）

## 开发规范

- 不在代码里写死路径，全部走 `configs/default.yaml`
- API key 走 `.env`，不进 git
- 中间产物格式优先 JSON，便于重跑单步
- 每一步独立可执行：`python -m video_dub.asr.whisperx_runner outputs/a1b2c3d4`
- 改完跑 `python -m video_dub.pipeline.run --dry-run inputs/test.mp4` 做端到端冒烟

## 依赖与运行

```bash
cd D:\Mikawang\Github\video-dub
# 双击 install.bat 自动做这些：
uv sync --extra runtime --extra gui

# 命令行跑：
uv run python -m video_dub.pipeline.run --input inputs/test.mp4 --target-lang zh

# GUI（双击 video-dub.bat）：
uv run python -m video_dub.gui
```

启动脚本：
- `install.bat` — 首次安装（建 venv + 装依赖）
- `video-dub.bat` — 启动 GUI
- `video-dub.cmd` — CLI 入口

`.env` 必需：
```
OPENAI_API_KEY=...          # 可选（用 ollama 时不需要）
COMFYUI_URL=http://127.0.0.1:8188
WHISPERX_DEVICE=cpu         # cpu / cuda（无 GPU 自动降级）
HF_ENDPOINT=https://hf-mirror.com   # 中国用户镜像
HF_TOKEN=                   # 可选，说话人聚类需要
PYANNOTE_MODEL=pyannote/speaker-diarization-3.1
```

## 验证清单

每改一处必须跑：

1. `python -m video_dub.pipeline.run --dry-run` — 流程跑通，无 ComfyUI 也能跑（用 mock TTS）
2. 真 ComfyUI 跑一个 10 秒短样本，目测：
   - 时值对齐误差 < 200ms
   - 说话人音色一致
   - 字幕时间戳和音频对得上

## 红线（不要做）

- 不删 `inputs/` `outputs/` `refs/` 里的用户文件
- 不 commit `.env`、API key、参考音频
- 不动 ComfyUI workflow kit 本身，要改在 `tts/workflows/` 下放本地副本
- 不自动 push / publish / 部署