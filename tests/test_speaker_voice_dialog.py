"""说话人音色分配对话框的单元测试（不启真实 UI 事件循环）。"""
from __future__ import annotations

import wave as wavemod
from pathlib import Path

import pytest

from video_dub.config import VoicePack
from video_dub.gui.speaker_voice_dialog import _SpeakerRow, SpeakerVoiceDialog
from video_dub.types import Segment, Segments


@pytest.fixture(scope="module")
def qapp():
    """提供 QApplication 实例。"""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication(["test"])
    yield app


def _write_silence_wav(path: Path, duration_s: float = 1.0, sr: int = 16000) -> None:
    n = int(duration_s * sr)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wavemod.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * n)


def test_default_voice_mapping_is_empty(qapp, tmp_path: Path):
    segs = Segments(
        language="en",
        segments=[
            Segment(id=0, start=0.0, end=1.0, text="Hello", speaker="SPK_00"),
        ],
        speaker_genders={"SPK_00": "male"},
    )
    default_voice = VoicePack(ref_audio="refs/default.wav", ref_text="default text")
    male_voice = VoicePack(ref_audio="refs/male.wav", ref_text="male text")
    dialog = SpeakerVoiceDialog(
        segs, tmp_path / "source.wav", tmp_path, default_voice, male_voice
    )
    # 默认选中「默认女声」，get_mapping 返回空（让 voice_for 回落）
    assert dialog.get_mapping() == {}


def test_male_voice_mapping(qapp, tmp_path: Path):
    """手动选男声必须返回 male_voice，不能返回 None 让 gender 回落。"""
    segs = Segments(
        language="en",
        segments=[
            Segment(id=0, start=0.0, end=1.0, text="Hello", speaker="SPK_00"),
        ],
        speaker_genders={"SPK_00": "female"},  # 检测为女，但用户手动选男
    )
    default_voice = VoicePack(ref_audio="refs/default.wav", ref_text="default text")
    male_voice = VoicePack(ref_audio="refs/male.wav", ref_text="male text")
    dialog = SpeakerVoiceDialog(
        segs, tmp_path / "source.wav", tmp_path, default_voice, male_voice
    )
    row = dialog.rows[0]
    row.voice_combo.setCurrentIndex(row.voice_combo.findData(_SpeakerRow.VOICE_MALE))
    mapping = dialog.get_mapping()
    assert mapping == {"SPK_00": male_voice}


def test_custom_voice_mapping(qapp, tmp_path: Path):
    audio = tmp_path / "custom.wav"
    _write_silence_wav(audio)
    segs = Segments(
        language="en",
        segments=[
            Segment(id=0, start=0.0, end=1.0, text="Hello", speaker="SPK_00"),
        ],
    )
    default_voice = VoicePack(ref_audio="refs/default.wav", ref_text="default text")
    dialog = SpeakerVoiceDialog(segs, audio, tmp_path, default_voice, None)

    row = dialog.rows[0]
    row.voice_combo.setCurrentIndex(row.voice_combo.findData(_SpeakerRow.VOICE_CUSTOM))
    row.ref_audio_edit.setText(str(audio))
    row.ref_text_edit.setPlainText("custom ref text")

    mapping = dialog.get_mapping()
    assert "SPK_00" in mapping
    assert mapping["SPK_00"].ref_audio == str(audio.resolve())
    assert mapping["SPK_00"].ref_text == "custom ref text"


def test_validation_rejects_empty_ref_text(qapp, tmp_path: Path):
    audio = tmp_path / "custom.wav"
    _write_silence_wav(audio)
    segs = Segments(
        language="en",
        segments=[
            Segment(id=0, start=0.0, end=1.0, text="Hello", speaker="SPK_00"),
        ],
    )
    default_voice = VoicePack(ref_audio="refs/default.wav", ref_text="default text")
    dialog = SpeakerVoiceDialog(segs, audio, tmp_path, default_voice, None)

    row = dialog.rows[0]
    row.voice_combo.setCurrentIndex(row.voice_combo.findData(_SpeakerRow.VOICE_CUSTOM))
    row.ref_audio_edit.setText(str(audio))
    row.ref_text_edit.setPlainText("")

    ok, err = row.validate()
    assert not ok
    assert "ref_text" in err


def test_validation_rejects_missing_audio(qapp, tmp_path: Path):
    segs = Segments(
        language="en",
        segments=[
            Segment(id=0, start=0.0, end=1.0, text="Hello", speaker="SPK_00"),
        ],
    )
    default_voice = VoicePack(ref_audio="refs/default.wav", ref_text="default text")
    dialog = SpeakerVoiceDialog(segs, tmp_path / "source.wav", tmp_path, default_voice, None)

    row = dialog.rows[0]
    row.voice_combo.setCurrentIndex(row.voice_combo.findData(_SpeakerRow.VOICE_CUSTOM))
    row.ref_audio_edit.setText("nonexistent.wav")
    row.ref_text_edit.setPlainText("text")

    ok, err = row.validate()
    assert not ok
    assert "不存在" in err


def test_original_voice_mapping(qapp, tmp_path: Path):
    """选「原声克隆」必须返回 original_ref VoicePack。"""
    original = VoicePack(ref_audio="refs/original.wav", ref_text="original text")
    segs = Segments(
        language="en",
        segments=[
            Segment(id=0, start=0.0, end=1.0, text="Hello", speaker="SPK_00"),
        ],
    )
    default_voice = VoicePack(ref_audio="refs/default.wav", ref_text="default text")
    dialog = SpeakerVoiceDialog(
        segs, tmp_path / "source.wav", tmp_path, default_voice, None,
        original_refs={"SPK_00": original},
    )
    # 有原声参考时默认选「原声克隆」
    assert dialog.rows[0].voice_combo.currentData() == _SpeakerRow.VOICE_ORIGINAL
    mapping = dialog.get_mapping()
    assert mapping == {"SPK_00": original}


def test_unlabeled_segments_shown_as_note(qapp, tmp_path: Path):
    segs = Segments(
        language="en",
        segments=[
            Segment(id=0, start=0.0, end=1.0, text="Hello", speaker=None),
            Segment(id=1, start=2.0, end=3.0, text="World", speaker="SPK_00"),
        ],
    )
    default_voice = VoicePack(ref_audio="refs/default.wav", ref_text="default text")
    dialog = SpeakerVoiceDialog(segs, tmp_path / "source.wav", tmp_path, default_voice, None)

    # 只有 SPK_00 一行可配置
    assert len(dialog.rows) == 1
    assert dialog.rows[0].speaker == "SPK_00"
