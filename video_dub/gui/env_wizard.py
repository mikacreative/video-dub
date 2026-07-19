"""环境配置向导对话框。

首次启动或用户主动打开时，把 preflight 的每一项自检结果可视化：
- 状态图标 + 名称 + 说明
- 失败时给出可操作按钮（打开下载页、打开文件夹、编辑 .env、测试连接）
- 一键重新检测

不替用户下载大文件，只指路、验证、编辑配置。
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QMessageBox, QTextEdit,
)

from video_dub.config import AppConfig, resolve_path
from video_dub.preflight import Check, run_preflight, format_report


class _CheckRow(QWidget):
    """单个自检项的可视化行。"""

    def __init__(self, check: Check, cfg: AppConfig, parent: "EnvWizardDialog"):
        super().__init__(parent)
        self.check = check
        self.cfg = cfg
        self.wizard = parent
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(12)

        # 状态图标
        if self.check.ok:
            icon = "✅"
        elif self.check.kind == "soft":
            icon = "⚠️"
        else:
            icon = "❌"
        self.icon_label = QLabel(icon)
        self.icon_label.setStyleSheet("font-size: 18px;")
        layout.addWidget(self.icon_label)

        # 名称 + 说明
        info = QVBoxLayout()
        name = QLabel(f"<b>{self.check.name}</b>")
        name.setTextFormat(Qt.TextFormat.RichText)
        info.addWidget(name)
        detail = QLabel(self.check.detail)
        detail.setWordWrap(True)
        detail.setStyleSheet("color: gray;")
        info.addWidget(detail)
        layout.addLayout(info, stretch=2)

        # 操作按钮
        self.btn_layout = QHBoxLayout()
        self.btn_layout.setSpacing(6)
        self._add_action_buttons()
        layout.addLayout(self.btn_layout)

    def _add_action_buttons(self) -> None:
        if self.check.ok:
            btn = QPushButton("测试")
            btn.clicked.connect(self._recheck)
            self.btn_layout.addWidget(btn)
            return

        if self.check.help_url:
            btn = QPushButton("打开帮助")
            btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self.check.help_url)))
            self.btn_layout.addWidget(btn)

        if self.check.name == "whisper 模型":
            btn = QPushButton("打开 models 文件夹")
            btn.clicked.connect(self._open_models_dir)
            self.btn_layout.addWidget(btn)

        if self.check.name in ("ComfyUI", "翻译(Ollama)"):
            btn = QPushButton("测试连接")
            btn.clicked.connect(self._recheck)
            self.btn_layout.addWidget(btn)

        if self.check.name == "说话人聚类":
            btn = QPushButton("编辑 .env")
            btn.clicked.connect(self._open_env)
            self.btn_layout.addWidget(btn)

        if self.check.name == "翻译(OpenAI)":
            btn = QPushButton("编辑 .env")
            btn.clicked.connect(self._open_env)
            self.btn_layout.addWidget(btn)

    def _recheck(self) -> None:
        """重新检测这一项，并刷新向导。"""
        self.wizard.recheck(self.check.name)

    def _open_models_dir(self) -> None:
        p = resolve_path("models")
        p.mkdir(parents=True, exist_ok=True)
        self._open_in_explorer(p)

    def _open_env(self) -> None:
        env_path = resolve_path(".env")
        if not env_path.exists():
            example = resolve_path(".env.example")
            if example.exists():
                env_path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        self._open_in_explorer(env_path)

    @staticmethod
    def _open_in_explorer(path: Path) -> None:
        """在文件管理器中打开文件或文件夹。"""
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select," if path.is_file() else "", str(path)])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class EnvWizardDialog(QDialog):
    """环境配置向导主对话框。"""

    def __init__(self, cfg: AppConfig, checks: list[Check], *, first_run: bool = False, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.checks = checks
        self.first_run = first_run
        self.rows: list[_CheckRow] = []

        self.setWindowTitle("环境配置向导" if first_run else "环境检查")
        self.setMinimumSize(720, 480)
        self._build_ui()
        self._refresh_rows()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # 顶部说明
        title = QLabel("<h2>运行前需要这些外部依赖</h2>")
        title.setTextFormat(Qt.TextFormat.RichText)
        root.addWidget(title)

        intro = QLabel(
            "video-dub 不打包 AI 模型和服务，而是调用你本机已安装的成熟工具。"
            "请按下面提示逐项配置；配好后点击「重新检测」。"
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: gray;")
        root.addWidget(intro)

        # 报告文本区
        self.report_edit = QTextEdit()
        self.report_edit.setReadOnly(True)
        self.report_edit.setMaximumHeight(100)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        self.report_edit.setFont(mono)
        root.addWidget(self.report_edit)

        # 滚动区域放检查项
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.scroll_content = QWidget()
        self.scroll_layout = QVBoxLayout(self.scroll_content)
        self.scroll_layout.setSpacing(8)
        self.scroll_layout.addStretch(1)
        scroll.setWidget(self.scroll_content)
        root.addWidget(scroll, stretch=1)

        # 底部按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)

        self.btn_recheck = QPushButton("🔄 重新检测")
        self.btn_recheck.clicked.connect(self._run_full_recheck)
        btn_layout.addWidget(self.btn_recheck)

        self.btn_env = QPushButton("编辑 .env")
        self.btn_env.clicked.connect(self._open_env_file)
        btn_layout.addWidget(self.btn_env)

        self.btn_skip = QPushButton("跳过")
        self.btn_skip.clicked.connect(self._on_skip)
        btn_layout.addWidget(self.btn_skip)

        self.btn_start = QPushButton("开始用 ▶")
        self.btn_start.setDefault(True)
        self.btn_start.clicked.connect(self.accept)
        btn_layout.addWidget(self.btn_start)

        root.addLayout(btn_layout)

    def _refresh_rows(self) -> None:
        """根据当前 checks 刷新列表。"""
        # 清空旧行
        while self.scroll_layout.count():
            item = self.scroll_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.rows.clear()

        report, hard_fail = format_report(self.checks)
        self.report_edit.setText(report)

        for check in self.checks:
            row = _CheckRow(check, self.cfg, self)
            self.rows.append(row)
            self.scroll_layout.addWidget(row)

        self.scroll_layout.addStretch(1)

        # 有硬失败时，「开始用」变灰；首次运行也允许跳过
        self.btn_start.setEnabled(not hard_fail)
        if hard_fail:
            self.btn_start.setToolTip("还有硬性依赖未满足，修复或跳过后才能开始")
        else:
            self.btn_start.setToolTip("所有硬性依赖已就绪")

    def _run_full_recheck(self) -> None:
        """重新跑完整 preflight。"""
        self.btn_recheck.setEnabled(False)
        self.btn_recheck.setText("检测中...")
        try:
            # 在 dry-run 场景下 need_services=False，正常跑时 True
            # 向导里始终按真实服务检测，让用户看到真实状态
            self.checks = run_preflight(self.cfg, need_services=True)
        finally:
            self.btn_recheck.setEnabled(True)
            self.btn_recheck.setText("🔄 重新检测")
        self._refresh_rows()

    def recheck(self, name: str) -> None:
        """重新检测某一项（尽量只改该项，避免全量 HTTP 等待）。"""
        from video_dub.preflight import (
            check_ffmpeg, check_whisper_model, check_voices,
            check_diarize, check_comfyui, check_translate,
        )
        mapping = {
            "ffmpeg": check_ffmpeg,
            "whisper 模型": lambda cfg: check_whisper_model(cfg),
            "音色包": lambda cfg: check_voices(cfg),
            "说话人聚类": lambda cfg: check_diarize(cfg),
            "ComfyUI": lambda cfg: check_comfyui(cfg),
            "翻译(Ollama)": lambda cfg: check_translate(cfg),
            "翻译(OpenAI)": lambda cfg: check_translate(cfg),
        }
        func = mapping.get(name)
        if func is None:
            self._run_full_recheck()
            return

        # 替换对应项
        new_checks: list[Check] = []
        for c in self.checks:
            if c.name == name:
                new_checks.append(func(self.cfg))
            else:
                new_checks.append(c)
        self.checks = new_checks
        self._refresh_rows()

    def _open_env_file(self) -> None:
        env_path = resolve_path(".env")
        if not env_path.exists():
            example = resolve_path(".env.example")
            if example.exists():
                env_path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        _CheckRow._open_in_explorer(env_path)

    def _on_skip(self) -> None:
        """跳过向导：非首次运行时提示风险。"""
        _, hard_fail = format_report(self.checks)
        if hard_fail:
            reply = QMessageBox.warning(
                self, "依赖未满足",
                "还有硬性依赖未配置，跳过后「开始」按钮会失败。\n"
                "建议先按向导修好，或进入主界面后再从菜单打开本向导。",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            )
            if reply != QMessageBox.StandardButton.Ok:
                return
        self.reject()

    def has_hard_failure(self) -> bool:
        _, hard_fail = format_report(self.checks)
        return hard_fail
