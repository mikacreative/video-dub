# video-dub

把英文 / 日文视频自动翻译配音成中文的本地工具链。全流程在本机跑，不依赖云服务。

输入一个 `.mp4`，输出一个中文配音的 `.mp4`：中文人声替换原声、保留背景音乐和环境声、
多个说话人配不同音色、字幕时间戳对齐、成品响度归一到网络视频标准。

## 它做什么，不做什么

- **做**：语音识别 → 翻译 → voice clone 配音 → 时长对齐 → 保留 BGM 混音 → 封装成片。
- **不做口型对齐**。只做时值匹配（把配音变速塞进原句的时间窗）+ 高质量音色克隆。
  嘴型和配音不严格同步，但时间点对得上。

## 效果

- **多说话人**：自动聚类原片说话人，按每人原声基频判性别，男女分配不同音色。
- **保背景声**：只替换人声，原片 BGM / 环境声分离后保留铺底，说话间隙不会变成死寂。
- **时值对齐**：翻译时按每句时长算字数预算，配音再变速微调，逐句误差 < 200ms。
- **可断点续跑**：中间产物按步落盘，改一步不用从头跑；反向转写自检会抓出念错的句子。

## 链路

```
video.mp4
  → ffmpeg 拆音轨（16k 供识别 / 原始版供分离）
  → faster-whisper 识别 + pyannote 说话人聚类 + 时间戳
  → 翻译（Ollama 本地模型 / OpenAI），带时长预算
  → ComfyUI Qwen3-TTS voice clone，逐句生成
  → 反向转写自检（whisper 转回文字比对，念错的点名）
  → 时长对齐（atempo 变速 + 静音补齐）
  → MelBandRoFormer 分离人声/伴奏，保留伴奏
  → ffmpeg 混音（配音 + BGM）+ 响度归一 + remux + 字幕
  → out.mp4
```

## 前置条件

video-dub 不打包 AI 模型和服务，而是调用你本机已安装的成熟工具。以下依赖需要自备：

| 依赖 | 用途 | 说明 |
|---|---|---|
| **ffmpeg** | 音视频处理 | 必须在系统 PATH。[下载](https://www.gyan.dev/ffmpeg/builds/) |
| **faster-whisper-large-v3** | 语音识别 | 约 2.9GB，下载到 `models/`（不在 repo 里） |
| **ComfyUI** | TTS + 人声分离 | 本地服务，默认 `127.0.0.1:8189`。需装 Qwen3-TTS 和 MelBandRoFormer 节点 |
| **Ollama** | 翻译 | 本地服务 `127.0.0.1:11434`，`ollama serve` 启动并拉取配置里的模型 |
| **HF token**（可选） | 说话人聚类 | 不设则跳过聚类、全部用默认音色。见 `.env.example` |

**GUI 提供环境配置向导**：首次启动（无 `.env`）会自动弹出，也可随时从菜单「工具 → 环境检查」打开。向导会逐项检测、给出下载链接或命令，并支持一键编辑 `.env`。

## 安装

```bash
# clone 后双击 install.bat（或在 cmd 里运行）
install.bat
```

它会建虚拟环境、装依赖（首次下载 torch 等约 2GB）、从 `.env.example` 生成 `.env`、检查 ffmpeg。

装完后打开 GUI，按环境配置向导的提示逐项补齐：把 `faster-whisper-large-v3` 模型下到 `models/`，启动 ComfyUI 和 Ollama，按需填 `HF_TOKEN`。

## 运行

```bash
# 命令行（主路径）
uv run python -m video_dub.pipeline.run --input inputs/your_video.mp4 --target-lang zh --source-lang en

# 常用参数
--source-lang ja        # 源语言：en / ja / auto
--dry-run               # 不调真实模型，用 mock 数据跑通流程（验证环境）
--no-resume             # 强制重跑所有步骤（默认会跳过已完成的）
--skip-preflight        # 跳过启动自检（不建议）
```

GUI 入口：双击 `video-dub.bat`。ASR 识别说话人后会自动弹出音色分配面板；
首次启动或需要补依赖时，从菜单「工具 → 环境检查」打开配置向导。

## 输出

成品和所有中间产物落在 `outputs/<job-id>/`：

| 文件 | 内容 |
|---|---|
| `out.mp4` | 成品：中文配音 + BGM + 字幕 |
| `02_segments_raw.json` | 识别结果（含说话人、时间戳） |
| `03_translated.json` | 翻译结果 |
| `04_tts/` | 逐句配音 wav |
| `05_aligned.wav` / `05_bgm.wav` | 对齐后的配音轨 / 分离出的背景声 |
| `06_subs.srt` | 中文字幕 |
| `qa_report.json` | 反向转写自检报告（哪几句念得不准） |

中间产物不自动清理，方便排查和单步重跑。

## 配置

所有可调参数在 `configs/default.yaml`，关键几项：

- `translate.engine` — `ollama`（本地，默认）或 `openai`
- `translate.chars_per_second` — 中文口播语速，决定每句字数预算（默认 4.5）
- `asr.diarize` — 是否说话人聚类（需 HF_TOKEN）
- `tts.male_voice` / `tts.speakers` — 音色分配：检测为男声自动用 male_voice，可按说话人手动覆盖
- `separate.enabled` — 是否分离保留 BGM（关掉则整轨替换，间隙静音）

参考音色的 `ref_audio` 和 `ref_text` **必须精确对应**（音频的逐字稿），否则 TTS 会静默产出静音。
命令行 `--ref-audio` 必须和 `--ref-text` 同时给。

## 故障排查

启动自检覆盖大部分环境问题。运行中若报错，常见几类：

- **TTS 输出静音** → `ref_text` 不是 `ref_audio` 的精确逐字稿，或参考音频含大段静音
- **翻译失败** → Ollama 没起，或配置的模型没拉取
- **聚类跳过** → `HF_TOKEN` 没设，或没接受 pyannote 的三个 gated 仓库条款

## 开发

模块划分、命名规范、红线约定见 [CLAUDE.md](CLAUDE.md)。剩余开发计划见 [docs/ROADMAP.md](docs/ROADMAP.md)。

```bash
uv run pytest tests/                                    # 单元测试
uv run python scripts/regression.py outputs/<job-id>   # 成品质量回归验收
```
