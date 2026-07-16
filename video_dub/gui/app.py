"""video-dub 本地 GUI（PySide6）。

布局：
┌─ 输入区 ──────────────────────────────────┐
│ 输入视频：  [_______________] [浏览]      │
│ 参考音频：  [_______________] [浏览]      │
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
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal, Qt
from PySide6.QtGui import QFont, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QFileDialog, QComboBox, QCheckBox,
    QProgressBar, QPlainTextEdit, QGroupBox, QMessageBox,
)

from video_dub.config import load_config, resolve_path
from video_dub.pipeline.orchestrator import JobContext, run_job
from video_dub.types import JobPaths
from video_dub.utils import job_id_for


# ---------- 后台 worker ----------


class PipelineWorker(QObject):
    progress = Signal(str, float)   # (step, percent)
    log = Signal(str)              # 单行日志
    finished = Signal(str)         # 输出视频路径
    error = Signal(str)            # 错误信息

    def __init__(self, ctx: JobContext):
        super().__init__()
        self.ctx = ctx

    def run(self) -> None:
        # 把 JobContext 的回调接到 Signal
        self.ctx.on_progress = lambda step, pct: self.progress.emit(step, pct)
        self.ctx.on_log = lambda msg: self.log.emit(msg)
        try:
            out = run_job(self.ctx)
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
        self.setMinimumSize(720, 640)

        self.worker: PipelineWorker | None = None
        self.thread: QThread | None = None
        self.last_output: Path | None = None

        self._build_ui()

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

        # 参考音频
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("参考音频："))
        self.ref_audio_edit = QLineEdit()
        self.ref_audio_edit.setPlaceholderText("用于 voice clone 的参考音频（refs/ 目录下选）")
        row2.addWidget(self.ref_audio_edit, stretch=1)
        btn_browse_ref = QPushButton("浏览...")
        btn_browse_ref.clicked.connect(self._browse_ref)
        row2.addWidget(btn_browse_ref)
        layout.addLayout(row2)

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
        self.dry_run_check = QCheckBox("Dry-run（不调 ComfyUI / WhisperX，用 mock 数据）")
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

    def _browse_ref(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择参考音频",
            str(resolve_path("refs")),
            "音频文件 (*.wav *.mp3 *.flac);;所有文件 (*.*)",
        )
        if path:
            self.ref_audio_edit.setText(path)

    def _start_pipeline(self) -> None:
        video = self.input_video_edit.text().strip()
        if not video or not Path(video).exists():
            QMessageBox.warning(self, "缺少输入", "请选择有效的视频文件")
            return

        # 构建 JobContext
        config = load_config()
        config.translate.target_lang = self.target_lang_combo.currentData()
        config.translate.source_lang = self.source_lang_combo.currentData()

        ref_audio = self.ref_audio_edit.text().strip()
        if ref_audio:
            config.tts.ref_audio = ref_audio

        is_dry = self.dry_run_check.isChecked()
        output_root = resolve_path("outputs")
        job_id = job_id_for(Path(video))
        job_dir = output_root / job_id
        paths = JobPaths.create(job_dir=job_dir, source_video=Path(video).resolve())

        ctx = JobContext(paths=paths, config=config, dry_run=is_dry, resume=True)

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
        self.worker.finished.connect(self.thread.quit)
        self.worker.error.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)

        self.thread.start()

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


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())