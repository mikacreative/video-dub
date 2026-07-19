# Roadmap：到「一键可用」

目标：新机器 clone → `install.bat` → 拖入视频 → 出片，成品能直接给人看
（无截断句、无死寂背景、多说话人音色分明）。

验收跑两支入库回归样本 + `scripts/regression.py`：
- `inputs/en_brand_history.mp4`（83s 英文旁白、宽立体声）
- `inputs/ja_interview_44s.mp4`（44s 日语街访、多说话人、连续背景声）

> 已完成项只列结论，实现细节和踩坑记录在对应 git commit message 里，不在此复述。

---

## 已完成

- **M1 成品质量线**：翻译带时长预算 + 碎片合并 + 性别自动配音色 + 反向转写 QA。
  截断 ja 16/21→0、en 5/13→0；时值误差 < 21ms；QA 相似度 ja 0.93 / en 0.90。
- **M2 背景声/立体声**：MelBandRoFormer 分离保 BGM + 48k 立体声总线 + loudnorm。
  成品 0 死寂段、立体声宽度还原、响度 -16 LUFS。
- **M3 多说话人**：pyannote 4 聚类 + 按基频判性别自动配音色。ja 3 说话人音色可分。
- **M4 一键壳（CLI 路径）**：启动自检（preflight）+ CLI/GUI 共用装配（job.py）
  + install.bat 补全。
- **M5 护栏**：44 个单测 + 回归脚本 + GUI worker 集成测试。

## 剩余

- [x] **GUI 音色分配界面**。聚类跑完列出说话人（各带原声试听），用户点选音色，
      替代手改 yaml。已实现：`video_dub/gui/speaker_voice_dialog.py` + 两阶段 worker。
- [x] **GUI 环境配置向导**。首次启动自动检测依赖，可视化指引配置 ffmpeg/模型/ComfyUI/
      Ollama/HF_TOKEN，支持编辑 `.env`。已实现：`video_dub/gui/env_wizard.py`。
- [ ] **GUI 真实点击测试**。已用 `scripts/smoke_gui.py` 跑通 dry-run 端到端，但真实
      可视化界面（非 patch）的点击冒烟仍待在有显示的环境下补一次。
- [ ] **PyInstaller 打包验证**。`video_dub.spec` 在干净机器上真跑，或明确放弃
      打包、只走 clone+install。达标后 M4「30 分钟从零出片」验收才算全过。
- [ ] **超预算协商回环**。TTS 实测时长超 1.5x 才回翻译重译。两支样本 0 触发，
      等真实超标素材出现再做。
- [ ] **CI**（可选）。GitHub Actions 跑单测（回归脚本要 ComfyUI，只能本地跑）。
