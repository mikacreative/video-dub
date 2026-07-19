"""说话人音色分配对话框。

ASR/聚类完成后弹出：
- 列出所有检测到的说话人
- 每个说话人可试听原声片段
- 为每个说话人选择音色：默认女声 / 男声（如有） / 自定义
- 返回 speaker -> VoicePack 映射
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QFont
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QLineEdit, QTextEdit,
    QFileDialog, QScrollArea, QMessageBox, QGroupBox,
)

from video_dub.config import VoicePack, resolve_path
from video_dub.types import Segment, Segments
from video_dub.utils import extract_speaker_preview


class _SpeakerRow(QWidget):
    """单个说话人的一行配置。"""

    VOICE_DEFAULT = "default"
    VOICE_MALE = "male"
    VOICE_CUSTOM = "custom"
    VOICE_ORIGINAL = "original"

    def __init__(
        self,
        speaker: str,
        gender: str | None,
        segments: list[Segment],
        preview_path: Path,
        default_voice: VoicePack,
        male_voice: VoicePack | None,
        original_ref: VoicePack | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.speaker = speaker
        self.gender = gender
        self.segments = segments
        self.preview_path = preview_path
        self.default_voice = default_voice
        self.male_voice = male_voice
        self.original_ref = original_ref

        self._player = QMediaPlayer(self)
        self._audio_output = QAudioOutput(self)
        self._player.setAudioOutput(self._audio_output)
        self._player.playbackStateChanged.connect(self._on_playback_state_changed)

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)

        # 左侧：说话人信息
        info_layout = QVBoxLayout()
        gender_symbol = {"male": "♂", "female": "♀", None: "?"}.get(self.gender, "?")
        dur = sum(s.end - s.start for s in self.segments)
        self.name_label = QLabel(
            f"<b>{self.speaker}</b> {gender_symbol}<br>"
            f"<span style='color:gray'>{len(self.segments)} 段 / {dur:.1f}s</span>"
        )
        self.name_label.setTextFormat(Qt.TextFormat.RichText)
        info_layout.addWidget(self.name_label)
        layout.addLayout(info_layout)

        # 试听按钮
        self.btn_play = QPushButton("▶ 试听原声")
        self.btn_play.setFixedWidth(110)
        self.btn_play.clicked.connect(self._toggle_play)
        layout.addWidget(self.btn_play)

        # 音色选择
        self.voice_combo = QComboBox()
        if self.original_ref is not None:
            self.voice_combo.addItem("原声克隆", self.VOICE_ORIGINAL)
        self.voice_combo.addItem("默认女声", self.VOICE_DEFAULT)
        if self.male_voice is not None:
            self.voice_combo.addItem("男声", self.VOICE_MALE)
        self.voice_combo.addItem("自定义", self.VOICE_CUSTOM)
        # 有原声参考时默认选原声克隆
        if self.original_ref is not None:
            self.voice_combo.setCurrentIndex(0)
        self.voice_combo.currentIndexChanged.connect(self._on_voice_type_changed)
        layout.addWidget(self.voice_combo)

        # 自定义音色输入
        custom_box = QGroupBox("自定义音色")
        custom_layout = QVBoxLayout(custom_box)
        custom_layout.setContentsMargins(6, 6, 6, 6)
        custom_layout.setSpacing(4)

        audio_layout = QHBoxLayout()
        self.ref_audio_edit = QLineEdit()
        self.ref_audio_edit.setPlaceholderText("参考音频路径...")
        audio_layout.addWidget(self.ref_audio_edit)
        self.btn_browse_audio = QPushButton("浏览...")
        self.btn_browse_audio.clicked.connect(self._browse_audio)
        audio_layout.addWidget(self.btn_browse_audio)
        custom_layout.addLayout(audio_layout)

        self.ref_text_edit = QTextEdit()
        self.ref_text_edit.setPlaceholderText("参考音频的精确逐字稿...")
        self.ref_text_edit.setMaximumHeight(80)
        mono = QFont("Microsoft YaHei UI")
        mono.setPointSize(9)
        self.ref_text_edit.setFont(mono)
        custom_layout.addWidget(self.ref_text_edit)

        layout.addWidget(custom_box, stretch=2)
        self.custom_box = custom_box
        self._on_voice_type_changed()

    def _on_voice_type_changed(self) -> None:
        is_custom = self.voice_combo.currentData() == self.VOICE_CUSTOM
        self.custom_box.setEnabled(is_custom)
        # 视觉反馈：非自定义时把输入框置灰
        self.ref_audio_edit.setEnabled(is_custom)
        self.ref_text_edit.setEnabled(is_custom)
        self.btn_browse_audio.setEnabled(is_custom)

    def _browse_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择参考音频",
            str(resolve_path("refs")),
            "音频文件 (*.wav *.mp3 *.m4a *.flac);;所有文件 (*.*)",
        )
        if path:
            self.ref_audio_edit.setText(path)

    def _toggle_play(self) -> None:
        if self._player.playbackState() == QMediaPlayer.PlayingState:
            self._player.stop()
            return
        if not self.preview_path.exists():
            QMessageBox.warning(self, "试听缺失", f"找不到试听文件：{self.preview_path}")
            return
        self._player.setSource(QUrl.fromLocalFile(str(self.preview_path)))
        self._player.play()

    def _on_playback_state_changed(self, state) -> None:
        if state == QMediaPlayer.PlayingState:
            self.btn_play.setText("⏹ 停止")
        else:
            self.btn_play.setText("▶ 试听原声")

    def stop_audio(self) -> None:
        self._player.stop()

    def validate(self) -> tuple[bool, str]:
        """校验当前行。返回 (ok, error_message)。"""
        vtype = self.voice_combo.currentData()
        if vtype in (self.VOICE_DEFAULT, self.VOICE_MALE, self.VOICE_ORIGINAL):
            return True, ""
        audio = self.ref_audio_edit.text().strip()
        if not audio:
            return False, f"{self.speaker}: 自定义音色需要参考音频"
        p = Path(audio)
        if not p.is_absolute():
            p = resolve_path(audio)
        if not p.exists():
            return False, f"{self.speaker}: 参考音频不存在：{p}"
        text = self.ref_text_edit.toPlainText().strip()
        if not text:
            return False, f"{self.speaker}: 自定义音色需要精确逐字稿 ref_text"
        return True, ""

    def get_voice(self) -> VoicePack | None:
        """返回选中的 VoicePack；默认返回 None（让 voice_for 回落）。

        手动指定「男声」或「原声克隆」时必须返回对应 VoicePack，否则 TTS 会按检测
        到的性别回落到默认音色——GUI 手动覆盖的意图就丢了。
        """
        vtype = self.voice_combo.currentData()
        if vtype == self.VOICE_DEFAULT:
            return None
        if vtype == self.VOICE_MALE and self.male_voice is not None:
            return self.male_voice
        if vtype == self.VOICE_ORIGINAL and self.original_ref is not None:
            return self.original_ref
        # 自定义
        audio = self.ref_audio_edit.text().strip()
        p = Path(audio)
        if not p.is_absolute():
            p = resolve_path(audio)
        return VoicePack(ref_audio=str(p), ref_text=self.ref_text_edit.toPlainText().strip())


class SpeakerVoiceDialog(QDialog):
    """说话人音色分配主对话框。"""

    def __init__(
        self,
        segments: Segments,
        source_audio: Path,
        preview_dir: Path,
        default_voice: VoicePack,
        male_voice: VoicePack | None,
        original_refs: dict[str, VoicePack] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("说话人音色分配")
        self.setMinimumSize(760, 360)

        self.segments = segments
        self.source_audio = source_audio
        self.preview_dir = preview_dir
        self.default_voice = default_voice
        self.male_voice = male_voice
        self.original_refs = original_refs or {}
        self.rows: list[_SpeakerRow] = []

        self._build_ui()
        self._generate_previews()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        header = QLabel(
            "已为视频识别出以下说话人。可为每位说话人指定配音音色；"
            "不指定则按性别自动匹配默认/男声音色。"
        )
        header.setWordWrap(True)
        root.addWidget(header)

        # 滚动区域放说话人行
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_content = QWidget()
        self.scroll_layout = QVBoxLayout(self.scroll_content)
        self.scroll_layout.setSpacing(10)
        self.scroll_layout.addStretch(1)
        scroll.setWidget(self.scroll_content)
        root.addWidget(scroll, stretch=1)

        # 按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(self.btn_cancel)
        self.btn_ok = QPushButton("确认并继续配音")
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self._on_ok)
        btn_layout.addWidget(self.btn_ok)
        root.addLayout(btn_layout)

        self._populate_rows()

    def _group_by_speaker(self) -> tuple[dict[str, list[Segment]], list[Segment]]:
        """返回（有标签说话人 -> 片段，无标签片段列表）。"""
        by_speaker: dict[str, list[Segment]] = {}
        unlabeled: list[Segment] = []
        for seg in self.segments.segments:
            if seg.speaker is None:
                unlabeled.append(seg)
            else:
                by_speaker.setdefault(seg.speaker, []).append(seg)
        return by_speaker, unlabeled

    def _populate_rows(self) -> None:
        # 清空占位 stretch
        while self.scroll_layout.count():
            item = self.scroll_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.rows.clear()

        by_speaker, unlabeled = self._group_by_speaker()

        if not by_speaker and not unlabeled:
            self.scroll_layout.addWidget(
                QLabel("未识别到任何语音段。")
            )

        if unlabeled:
            note = QLabel(
                f"注意：{len(unlabeled)} 段未识别到说话人，将使用默认女声。"
            )
            note.setStyleSheet("color: gray;")
            self.scroll_layout.addWidget(note)

        for spk in sorted(by_speaker.keys()):
            segs = by_speaker[spk]
            preview_path = self.preview_dir / f"preview_{spk}.wav"
            gender = self.segments.speaker_genders.get(spk)
            original_ref = self.original_refs.get(spk)
            row = _SpeakerRow(
                speaker=spk,
                gender=gender,
                segments=segs,
                preview_path=preview_path,
                default_voice=self.default_voice,
                male_voice=self.male_voice,
                original_ref=original_ref,
            )
            self.rows.append(row)
            self.scroll_layout.addWidget(row)

        self.scroll_layout.addStretch(1)

    def _generate_previews(self) -> None:
        if not self.source_audio.exists():
            return
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        by_speaker, _ = self._group_by_speaker()
        for spk, segs in by_speaker.items():
            preview_path = self.preview_dir / f"preview_{spk}.wav"
            try:
                extract_speaker_preview(self.source_audio, preview_path, segs)
            except Exception as e:
                # 试听生成失败不阻断流程，按钮会自己检测到文件不存在
                print(f"[gui] 生成 {spk} 试听失败: {e}")

    def _on_ok(self) -> None:
        for row in self.rows:
            ok, err = row.validate()
            if not ok:
                QMessageBox.warning(self, "音色配置不完整", err)
                return
        self.accept()

    def closeEvent(self, event) -> None:
        for row in self.rows:
            row.stop_audio()
        super().closeEvent(event)

    def get_mapping(self) -> dict[str, VoicePack]:
        """返回 speaker -> VoicePack 映射。"""
        mapping: dict[str, VoicePack] = {}
        for row in self.rows:
            voice = row.get_voice()
            if voice is not None:
                mapping[row.speaker] = voice
        return mapping
