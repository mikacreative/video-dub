# Roadmap：到「一键可用」

目标定义：新机器 clone → `install.bat` → 双击 GUI → 拖入视频 → 出片。
出的片要能直接给人看：没有截断的句子、没有死寂的背景、多说话人音色分明。

验收一律跑两支入库的回归样本：
- `inputs/en_brand_history.mp4`（83s 英文旁白、宽立体声、16 句）
- `inputs/ja_interview_44s.mp4`（44s 日语街访、多说话人、居中连续背景声）

进度记号：`[ ]` 未动 / `[~]` 部分 / `[x]` 完成并验收。

---

## M1 成品质量线（当前最刺眼的伤）

- [ ] **翻译带时长预算**。每句把 `end-start` 换算成目标字数（中文口播约 4-5 字/秒）
      写进翻译 prompt；超预算的句子要求译短。
      现状：en 样本 13 句里 5 句被 align 拦腰砍断（最多丢 3.55s 的话）。
- [ ] **超budget协商回环**。TTS 生成后实测时长仍超预算 1.5x 的段，
      带着实测值回翻译重译一次（只重译超标段，最多一轮）。
- [ ] **反向转写 QA**。TTS 完成后用 whisper 把每段 wav 转回文字与应念文本比对，
      相似度 < 0.90 的段报警（多字/漏字/念错都能抓到；「就」字缺陷就是这么发现的）。
- 验收：en 样本 0 句截断；全段反向转写相似度 ≥ 0.90；时值误差保持 < 200ms。

## M2 背景声与立体声

- [ ] **人声分离**。用 kit 的 `MelBandRoFormerSampler`（已在 8189 注册，
      输出 `['vocals','instruments']`）把原音轨拆开，instruments 保留。
      注意它是音乐分离模型，对街访的环境声效果要实测，不行再评估 Demucs。
- [ ] **立体声总线**。instruments（立体声）+ 配音（单声道居中）混音；
      align 内部总线从 16k mono 升到 44.1k/48k stereo，16k 只留给 ASR。
- [ ] **响度归一**。成品过 ffmpeg `loudnorm`（EBU R128，-16 LUFS 网络视频标准）。
- [ ] **去掉 mux 的 `-shortest`**。它的作用是掩盖上游长度错误，上游已经有
      clamp_to_media 兜底，不再需要它遮丑。
- 验收：ja 样本说话间隙背景声连续（-60dB 检测 0 静音段）；en 样本 BGM 可辨；
      成品响度 -16±1 LUFS。

## M3 多说话人（线已接好，等聚类跑起来）

- [x] speaker → VoicePack 映射 + 加载时校验（基频验证 226Hz/82Hz）。
- [x] **HF token + pyannote 聚类真跑**。踩坑记录：pyannote 3.x 与 hub 1.x 冲突
      → 升 pyannote 4 + torch 2.13 + 去掉从未 import 过的 whisperx 依赖；
      gated 下载必须直连（hub 1.x 校验资源来源，hf-mirror 被拒）；
      需接受第 3 个 gated 仓库 speaker-diarization-community-1；
      torchcodec DLL 问题用内存 waveform 直喂绕开。
- [x] **聚类质量评估**。ja 街访 44s：3 个说话人，主轮换边界与 ASR 内容吻合，
      backchannel 碎片被重叠时长投票自然压掉。CPU 聚类 15s。
- [ ] **GUI 音色分配界面**。聚类跑完列出说话人（各带一段原声试听），
      用户为每人挑音色，而不是手改 yaml。
- 验收（已过）：ja 样本全链路，成品各说话人段基频 235.3 / 81.9 / 247.4 Hz，
      男女声在成品里客观可分；时值误差最大 17.4ms，0/21 超标。

## M4 一键可用壳

- [ ] **启动自检**。GUI 启动时检查：ffmpeg 在 PATH、ComfyUI 可达、Ollama 可达、
      whisper 模型存在、音色包完整；缺什么在界面上说清楚怎么补，
      而不是跑到中途抛异常。
- [ ] **错误翻译成人话**。把今晚遇到过的每种失败（翻译服务没起、TTS 静音、
      参考音频缺失）映射成带解决办法的提示。
- [ ] **install.bat 补全**。加 ffmpeg 检测；模型下载引导（faster-whisper 2.9GB
      不在 repo 里）；`.env` 从 example 自动生成。
- [ ] **打包验证**。video_dub.spec（PyInstaller）在干净机器上真跑一遍，
      或明确放弃打包路线、只走 clone+install。
- 验收：一台没碰过这个项目的 Windows 机器，按 README 从零到出片 ≤ 30 分钟
      （不含模型下载时间），全程不需要看代码。

## M5 工程护栏（穿插在各里程碑做，不排在最后）

- [ ] **单元测试**。最起码：`_atempo_chain`（今晚它反着传都没人知道）、
      `clamp_to_media`、`parse_json_array`、`voice_for` 回落逻辑。
- [ ] **回归脚本**。`scripts/regression.py` 跑两支样本，断言：0 截断、
      时值误差 < 200ms、反向转写相似度、片长吻合。M1-M3 每项验收直接调它。
- [ ] **CI**（可选）。GitHub Actions 跑单测（回归脚本要 ComfyUI，本地跑）。

---

## 顺序与理由

M1 → M2 → M3 → M4，M5 穿插。

- M1 在最前：句子被砍断是**内容错误**，比音质、音色问题都严重；
  且它不依赖任何外部条件，现在就能动。
- M2 在 M3 前：背景死寂影响每一支片子，多说话人只影响多人片。
- M4 在最后：壳的打磨只有在里子稳了之后才有意义——今晚的教训就是
  「日志说完成」和「真的完成」是两回事，先让质量可信，再谈一键。

## 待办：HF token（需要 Mika 本人，约 5 分钟）

pyannote 说话人聚类模型是 gated，需要 HF 账号接受条款。账号注册和 token
创建我不能代办（涉及账号创建与凭据操作）：

1. https://huggingface.co/join 注册（或已有账号直接登录）
2. 依次打开下面两页，各点一次 "Agree and access repository"：
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
3. https://huggingface.co/settings/tokens → Create new token →
   类型选 **Read** → 复制 token（`hf_` 开头）
4. 把 token 发我，或自己填进 `.env` 的 `HF_TOKEN=`

之后的事（填 .env、下载模型、开 diarize、街访样本实测、聚类质量评估）都归我。
