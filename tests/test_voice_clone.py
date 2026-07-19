"""原声克隆参考音提取与评估测试。"""
from __future__ import annotations

import math
import wave as wavemod
from pathlib import Path

import pytest

from video_dub.config import VoicePack
from video_dub.types import Segment, Segments
from video_dub.voice_clone.evaluator import (
    evaluate_reference,
)
from video_dub.voice_clone.extractor import extract_speaker_references
from video_dub.voice_clone.runner import build_original_voice_mapping


def _write_tone_wav(path: Path, duration_s: float, freq: float, sr: int = 16000) -> None:
    n = int(duration_s * sr)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wavemod.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            v = int(32767 * 0.5 * math.sin(2 * math.pi * freq * i / sr))
            frames.extend(v.to_bytes(2, "little", signed=True))
        w.writeframes(bytes(frames))


def _write_silence_wav(path: Path, duration_s: float, sr: int = 16000) -> None:
    n = int(duration_s * sr)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wavemod.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * n)


def _has_ffmpeg() -> bool:
    import shutil
    return shutil.which("ffmpeg") is not None


def test_evaluate_reference_too_short(tmp_path: Path):
    src = tmp_path / "short.wav"
    _write_tone_wav(src, 1.0, 440.0)
    seg = Segment(id=0, start=0.0, end=1.0, text="a")
    ok, reason = evaluate_reference(seg, src)
    assert not ok
    assert "太短" in reason


def test_evaluate_reference_good(tmp_path: Path):
    src = tmp_path / "good.wav"
    _write_tone_wav(src, 5.0, 440.0)
    seg = Segment(id=0, start=0.0, end=5.0, text="a")
    ok, reason = evaluate_reference(seg, src)
    assert ok
    assert "可用" in reason


def test_evaluate_reference_too_silent(tmp_path: Path):
    src = tmp_path / "silent.wav"
    _write_silence_wav(src, 5.0)
    seg = Segment(id=0, start=0.0, end=5.0, text="a")
    ok, reason = evaluate_reference(seg, src)
    assert not ok
    assert "音量过低" in reason or "静音占比" in reason


def test_extract_speaker_references(tmp_path: Path):
    if not _has_ffmpeg():
        pytest.skip("ffmpeg 不在 PATH")

    src = tmp_path / "source.wav"
    _write_tone_wav(src, 10.0, 440.0)

    segs = Segments(
        language="en",
        segments=[
            Segment(id=0, start=0.0, end=5.0, text="Hello world", speaker="SPK_00"),
            Segment(id=1, start=5.0, end=10.0, text="Goodbye", speaker="SPK_00"),
        ],
    )
    refs = extract_speaker_references(src, segs, tmp_path / "refs", MagicMockCtx())
    assert "SPK_00" in refs
    path, text, status = refs["SPK_00"]
    assert status == "可用"
    assert path.exists()
    assert "Hello world" in text or "Goodbye" in text


def test_build_original_voice_mapping(tmp_path: Path):
    if not _has_ffmpeg():
        pytest.skip("ffmpeg 不在 PATH")

    src = tmp_path / "source.wav"
    _write_tone_wav(src, 5.0, 440.0)

    segs = Segments(
        language="en",
        segments=[
            Segment(id=0, start=0.0, end=5.0, text="Hello world", speaker="SPK_00"),
        ],
    )
    mapping = build_original_voice_mapping(src, segs, tmp_path / "job", MagicMockCtx())
    assert "SPK_00" in mapping
    assert isinstance(mapping["SPK_00"], VoicePack)
    assert mapping["SPK_00"].ref_text == "Hello world"
    assert Path(mapping["SPK_00"].ref_audio).exists()


class MagicMockCtx:
    def log(self, msg: str) -> None:
        pass
