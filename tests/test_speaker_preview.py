"""说话人试听片段切分工具测试。"""
from __future__ import annotations

import math
import wave as wavemod
from pathlib import Path

import pytest

from video_dub.types import Segment
from video_dub.utils import extract_speaker_preview


def _write_tone_wav(path: Path, duration_s: float, freq: float, sr: int = 16000) -> None:
    """写一段正弦波测试 wav。"""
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


def _wav_duration(path: Path) -> float:
    with wavemod.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def _has_ffmpeg() -> bool:
    import shutil
    return shutil.which("ffmpeg") is not None


def test_extract_speaker_preview_concat_segments(tmp_path: Path):
    if not _has_ffmpeg():
        pytest.skip("ffmpeg 不在 PATH")

    src = tmp_path / "source.wav"
    _write_tone_wav(src, 10.0, 440.0)

    segments = [
        Segment(id=0, start=1.0, end=2.0, text="a", speaker="SPK_00"),
        Segment(id=1, start=4.0, end=5.0, text="b", speaker="SPK_00"),
    ]
    out = tmp_path / "preview.wav"
    extract_speaker_preview(src, out, segments, max_total_s=8.0, gap_s=0.3)

    assert out.exists()
    dur = _wav_duration(out)
    # 两段 1s + 中间 0.3s 静音 = 2.3s，允许 ffmpeg 精度误差
    assert dur == pytest.approx(2.3, abs=0.1)


def test_extract_speaker_preview_respects_max_total(tmp_path: Path):
    if not _has_ffmpeg():
        pytest.skip("ffmpeg 不在 PATH")

    src = tmp_path / "source.wav"
    _write_tone_wav(src, 20.0, 440.0)

    segments = [
        Segment(id=0, start=0.0, end=5.0, text="a", speaker="SPK_00"),
        Segment(id=1, start=6.0, end=11.0, text="b", speaker="SPK_00"),
    ]
    out = tmp_path / "preview.wav"
    extract_speaker_preview(src, out, segments, max_total_s=3.0, gap_s=0.2)

    assert out.exists()
    dur = _wav_duration(out)
    # 取第一段前 3s，不拼接第二段
    assert dur <= 3.2


def test_extract_speaker_preview_empty_segments(tmp_path: Path):
    src = tmp_path / "source.wav"
    _write_tone_wav(src, 2.0, 440.0)
    out = tmp_path / "preview.wav"
    extract_speaker_preview(src, out, [], max_total_s=8.0)

    assert out.exists()
    # 无片段时生成 0.5s 静音占位
    assert _wav_duration(out) == pytest.approx(0.5, abs=0.05)
