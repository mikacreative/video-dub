"""video-dub 本地 GUI（PySide6）。

布局：
┌─ 输入区 ──────────────────────────────────┐
│ 输入视频：  [_______________] [浏览]      │
│ 目标语言：  [zh ▼]    源语言：[auto ▼]   │
│ □ Dry-run                                │
│              [ 开始 ]                     │
├─ 进度 ────────────────────────────────────┤
│ [████████░░░░░░░░░░░░░░░░░░░░░░░] 25%   │
│ 当前步骤：翻译                            │
├─ 日志 ────────────────────────────────────┤
│ [多行只读文本]                            │
├─ 输出 ────────────────────────────────────┤
│ out.mp4: ...             [打开文件夹]    │
└───────────────────────────────────────────┘

后台线程跑 pipeline，通过 Signal/Slot 把 progress/log 传回 UI。
ASR 完成后会弹出说话人音色分配对话框，用户确认后再继续 TTS。
"""

from __future__ import annotations

import sys
import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QFont, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QFileDialog, QComboBox, QCheckBox,
    QProgressBar, QPlainTextEdit, QGroupBox, QMessageBox, QDialog,
)

from video_dub.config import resolve_path, load_config, TTSConfig, VoicePack
from video_dub.gui.env_wizard import EnvWizardDialog
from video_dub.gui.speaker_voice_dialog import SpeakerVoiceDialog
from video_dub.pipeline.job import build_job_context, preflight
from video_dub.pipeline.orchestrator import JobContext, run_job_from_asr, step_asr, step_extract_audio
from video_dub.preflight import run_preflight
from video_dub.types import Segments
from video_dub.voice_clone.runner import build_original_voice_mapping


# ---------- 后台 worker ----------


class PipelineWorker(QObject):
    progress = Signal(str, float)   # (step, percent)
    log = Signal(str)              # 单行日志
    finished = Signal(str)         # 输出视频路径
    error = Signal(str)            # 错误信息
    request_voice_assignment = Signal(Segments, Path, TTSConfig, dict)  # ASR 后请求音色分配

    def __init__(self, ctx: JobContext):
        super().__init__()
        self.ctx = ctx
        self._voice_mapping: dict[str, VoicePack] | None = None
        self._voice_event = threading.Event()

    def set_voice_mapping(self, mapping: dict[str, VoicePack] | None) -> None:
        self._voice_mapping = mapping
        self._voice_event.set()

    def run(self) -> None:
        # 把 JobContext 的回调接到 Signal
        self.ctx.on_progress = lambda step, pct: self.progress.emit(step, pct)
        self.ctx.on_log = lambda msg: self.log.emit(msg)
        try:
            # 启动自检：缺 ffmpeg/服务/模型时在这里就停，不跑到中途才炸。
            # 放在 worker 线程里跑，避免自检的网络探测卡住 UI。
            report, ok = preflight(self.ctx.config, need_services=not self.ctx.dry_run)
            self.log.emit("启动自检：\n" + report)
            if not ok:
                self.error.emit("前置条件未满足（见日志），修复后重试。")
                return

            # 阶段 1：提取音轨 + ASR（说话人聚类在这里完成）
            step_extract_audio(self.ctx)
            segs = step_asr(self.ctx)

            # 尝试为每个说话人提取原声参考音。
            # 用 16k mono 的 source_audio（ASR/聚类实际用的那份），而不是
            # 保留原始声道数的 source_audio_full；VR/立体声素材的原始声道
            # 布局 downmix 后容易电平异常，导致参考音被静音检测刷掉。
            original_refs = build_original_voice_mapping(
                self.ctx.paths.source_audio,
                segs, self.ctx.paths.job_dir, self.ctx,
            )

            # 阶段 2：弹出音色分配面板（主线程 UI）
            self._voice_event.clear()
            self._voice_mapping = None
            self.request_voice_assignment.emit(segs, self.ctx.paths.source_audio, self.ctx.config.tts, original_refs)
            self._voice_event.wait()

            if self._voice_mapping is None:
                self.error.emit("用户取消了音色分配。")
                return

            # 把用户选择写回配置，TTS 会按 voice_for 命中
            for spk, pack in self._voice_mapping.items():
                self.ctx.config.tts.speakers[spk] = pack
            if self._voice_mapping:
                self.log.emit("[gui] 说话人音色映射:\n" + "\n".join(
                    f"  {spk} -> {pack.ref_audio}" for spk, pack in self._voice_mapping.items()
                ))

            # 阶段 3：从 ASR 结果继续跑后续流程
            out = run_job_from_asr(self.ctx, segs)
            self.finished.emit(str(out))
        except Exception:
            self.error.emit(traceback.format_exc())


# ---------- 主窗口 ----------


LANG_OPTIONS = [
    ("中文（简体）", "zh"),
    ("中文（繁体）", "zh-tw"),
    ("英语", "en"),
    ("日语", "ja"),
    ("韩语", "ko"),
]

SOURCE_LANG_OPTIONS = [
    ("自动", "auto"),
    ("英语", "en"),
    ("日语", "ja"),
    ("韩语", "ko"),
]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("video-dub")
        self.setMinimumSize(720, 680)

        self.worker: PipelineWorker | None = None
        self.thread: QThread | None = None
        self.last_output: Path | None = None
        self.config = load_config()

        self._build_ui()
        self._build_menu()
        self._check_first_run()

    # ---------- UI 构建 ----------

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.setContentsMargins(16, 16, 16, 16)
        v.setSpacing(12)

        v.addWidget(self._build_input_group())
        v.addWidget(self._build_progress_group())
        v.addWidget(self._build_log_group(), stretch=1)
        v.addWidget(self._build_output_group())

    def _build_input_group(self) -> QGroupBox:
        box = QGroupBox("输入")
        layout = QVBoxLayout(box)
        layout.setSpacing(8)

        # 输入视频
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("输入视频："))
        self.input_video_edit = QLineEdit()
        self.input_video_edit.setPlaceholderText("选择要翻译配音的视频文件...")
        row1.addWidget(self.input_video_edit, stretch=1)
        btn_browse_video = QPushButton("浏览...")
        btn_browse_video.clicked.connect(self._browse_video)
        row1.addWidget(btn_browse_video)
        layout.addLayout(row1)

        # 音色说明：默认按性别自动匹配，可在 ASR 后弹窗中逐说话人覆盖。
        hint = QLabel("音色：ASR 识别说话人后弹出分配面板；默认按性别自动匹配。")
        hint.setStyleSheet("color: gray;")
        layout.addWidget(hint)

        # 环境状态提示
        self.env_status_label = QLabel("环境状态：未检测")
        self.env_status_label.setStyleSheet("color: gray;")
        layout.addWidget(self.env_status_label)

        # 语言
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("目标语言："))
        self.target_lang_combo = QComboBox()
        for label, code in LANG_OPTIONS:
            self.target_lang_combo.addItem(label, code)
        row3.addWidget(self.target_lang_combo)
        row3.addSpacing(20)
        row3.addWidget(QLabel("源语言："))
        self.source_lang_combo = QComboBox()
        for label, code in SOURCE_LANG_OPTIONS:
            self.source_lang_combo.addItem(label, code)
        row3.addWidget(self.source_lang_combo)
        row3.addStretch(1)
        layout.addLayout(row3)

        # dry-run
        self.dry_run_check = QCheckBox("Dry-run（不调 ComfyUI / faster-whisper / Ollama，用 mock 数据）")
        layout.addWidget(self.dry_run_check)

        # 开始按钮
        self.btn_start = QPushButton("开始")
        self.btn_start.setMinimumHeight(36)
        font = QFont()
        font.setBold(True)
        self.btn_start.setFont(font)
        self.btn_start.clicked.connect(self._start_pipeline)
        layout.addWidget(self.btn_start)

        return box

    def _build_progress_group(self) -> QGroupBox:
        box = QGroupBox("进度")
        layout = QVBoxLayout(box)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.step_label = QLabel("等待开始")
        layout.addWidget(self.step_label)

        return box

    def _build_log_group(self) -> QGroupBox:
        box = QGroupBox("日志")
        layout = QVBoxLayout(box)

        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        self.log_edit.setFont(mono)
        self.log_edit.setMaximumBlockCount(2000)
        layout.addWidget(self.log_edit)

        return box

    def _build_output_group(self) -> QGroupBox:
        box = QGroupBox("输出")
        layout = QHBoxLayout(box)

        self.output_label = QLabel("（未生成）")
        self.output_label.setWordWrap(True)
        layout.addWidget(self.output_label, stretch=1)

        self.btn_open = QPushButton("打开输出文件夹")
        self.btn_open.setEnabled(False)
        self.btn_open.clicked.connect(self._open_output_dir)
        layout.addWidget(self.btn_open)

        return box

    # ---------- 槽 ----------

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频",
            str(resolve_path("inputs")),
            "视频文件 (*.mp4 *.mkv *.mov *.webm);;所有文件 (*.*)",
        )
        if path:
            self.input_video_edit.setText(path)

    def _start_pipeline(self) -> None:
        video = self.input_video_edit.text().strip()
        if not video or not Path(video).exists():
            QMessageBox.warning(self, "缺少输入", "请选择有效的视频文件")
            return

        # 和 CLI 走同一个装配函数：dry-run 独立目录、preflight、音色包配对
        # 都由它统一处理，GUI 不再自己拼一份而漂移。
        ctx = build_job_context(
            video,
            target_lang=self.target_lang_combo.currentData(),
            source_lang=self.source_lang_combo.currentData(),
            dry_run=self.dry_run_check.isChecked(),
            resume=True,
        )

        # UI 状态
        self.btn_start.setEnabled(False)
        self.progress_bar.setValue(0)
        self.step_label.setText("启动中...")
        self.log_edit.clear()
        self.btn_open.setEnabled(False)
        self.output_label.setText("（生成中）")

        # 后台线程
        self.thread = QThread(self)
        self.worker = PipelineWorker(ctx)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._on_progress)
        self.worker.log.connect(self._on_log)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        # ASR 后弹音色分配面板：worker 用 Event 阻塞，等主线程 UI 返回后再继续
        self.worker.request_voice_assignment.connect(self._on_request_voice_assignment)
        self.worker.finished.connect(self.thread.quit)
        self.worker.error.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)

        self.thread.start()

    def _on_request_voice_assignment(
        self, segs: Segments, source_audio: Path, tts: TTSConfig, original_refs: dict
    ) -> None:
        """ASR 完成后在主线程弹音色分配对话框。"""
        if self.worker is None:
            return
        dialog = SpeakerVoiceDialog(
            segs,
            source_audio,
            self.worker.ctx.paths.job_dir,
            tts.default_voice(),
            tts.male_voice,
            original_refs=original_refs,
            parent=self,
        )
        if dialog.exec() == QDialog.Accepted:
            self.worker.set_voice_mapping(dialog.get_mapping())
        else:
            self.worker.set_voice_mapping(None)

    def _on_progress(self, step: str, pct: float) -> None:
        self.progress_bar.setValue(int(pct * 100))
        self.step_label.setText(f"[{step}] {int(pct * 100)}%")

    def _on_log(self, msg: str) -> None:
        self.log_edit.appendPlainText(msg)

    def _on_finished(self, out_path: str) -> None:
        self.last_output = Path(out_path)
        self.output_label.setText(str(out_path))
        self.btn_open.setEnabled(True)
        self.btn_start.setEnabled(True)
        self.step_label.setText("完成")
        self.progress_bar.setValue(100)
        QMessageBox.information(self, "完成", f"输出已生成:\n{out_path}")

    def _on_error(self, err: str) -> None:
        self.log_edit.appendPlainText("\n" + err)
        self.btn_start.setEnabled(True)
        self.step_label.setText("失败")
        QMessageBox.critical(self, "失败", err.split("\n")[-2] if "\n" in err else err)

    def _open_output_dir(self) -> None:
        if self.last_output and self.last_output.exists():
            QDesktopServices.openUrl(self.last_output.parent.as_uri())

    def _build_menu(self) -> None:
        """菜单栏：环境检查入口。"""
        menu = self.menuBar()
        tools_menu = menu.addMenu("工具")
        action_env = tools_menu.addAction("环境检查")
        action_env.triggered.connect(lambda: self._show_env_wizard(first_run=False))

    def _check_first_run(self) -> None:
        """首次启动（无 .env）时自动弹出环境向导。"""
        if not resolve_path(".env").exists():
            self._show_env_wizard(first_run=True)
        else:
            self._update_env_status()

    def _show_env_wizard(self, *, first_run: bool = False) -> None:
        """显示环境配置向导。"""
        checks = run_preflight(self.config, need_services=True)
        dialog = EnvWizardDialog(self.config, checks, first_run=first_run, parent=self)
        dialog.exec()
        self._update_env_status()

    def _update_env_status(self) -> None:
        """更新主界面环境状态标签。"""
        checks = run_preflight(self.config, need_services=True)
        _, hard_fail = preflight(self.config, need_services=True)
        failed = [c.name for c in checks if not c.ok]
        if not failed:
            self.env_status_label.setText("环境状态：已就绪")
            self.env_status_label.setStyleSheet("color: green;")
        elif hard_fail:
            self.env_status_label.setText(f"环境状态：硬性依赖未满足：{', '.join(failed)}")
            self.env_status_label.setStyleSheet("color: red;")
        else:
            self.env_status_label.setText(f"环境状态：可选项未就绪：{', '.join(failed)}")
            self.env_status_label.setStyleSheet("color: orange;")

    def _on_preflight_failed(self) -> None:
        """worker 启动自检失败后弹出向导。"""
        self.btn_start.setEnabled(True)
        self.step_label.setText("环境未就绪")
        self._show_env_wizard(first_run=False)


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
