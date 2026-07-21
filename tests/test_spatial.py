"""spatial 模块单元测试。"""

import math
import wave
from pathlib import Path

import numpy as np
import pytest

from video_dub.config import SpatialConfig
from video_dub.spatial.detect import probe_spatial_format
from video_dub.spatial.decoder import decode_ambisonics_to_binaural, ensure_binaural_working_track
from video_dub.spatial.localizer import estimate_segment_azimuth, estimate_speaker_locations
from video_dub.spatial.panner import spatialize_mono_to_binaural, batch_spatialize
from video_dub.types import Segment, Segments


def _write_wav(path: Path, data: np.ndarray, sr: int = 48000, channels: int = 1) -> None:
    """写测试 wav。data 形状：(n_samples,) 或 (n_samples, channels)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if data.ndim == 1:
        data = data.reshape(-1, 1).repeat(channels, axis=1)
    pcm16 = (data * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())


def test_probe_spatial_format_stereo(tmp_path: Path) -> None:
    p = tmp_path / "stereo.wav"
    _write_wav(p, np.zeros(4800, dtype=np.float32), channels=2)
    cfg = SpatialConfig(spatial_format="auto")
    assert probe_spatial_format(p, cfg) == "stereo"


def test_probe_spatial_format_override(tmp_path: Path) -> None:
    p = tmp_path / "stereo.wav"
    _write_wav(p, np.zeros(4800, dtype=np.float32), channels=2)
    cfg = SpatialConfig(spatial_format="binaural")
    assert probe_spatial_format(p, cfg) == "binaural"


def test_decode_ambisonics_to_binaural(tmp_path: Path) -> None:
    src = tmp_path / "ambi.wav"
    dst = tmp_path / "binaural.wav"
    # 4 声道：W=1, Y=0, Z=0, X=0（正前方）
    t = np.linspace(0, 0.1, 4800, dtype=np.float32)
    data = np.column_stack([np.ones_like(t), np.zeros_like(t), np.zeros_like(t), np.zeros_like(t)])
    _write_wav(src, data, channels=4)
    decode_ambisonics_to_binaural(src, dst, SpatialConfig())
    assert dst.exists()
    with wave.open(str(dst), "rb") as w:
        assert w.getnchannels() == 2
        assert w.getframerate() == 48000


def test_ensure_binaural_working_track_stereo(tmp_path: Path) -> None:
    src = tmp_path / "full.wav"
    dst = tmp_path / "binaural.wav"
    _write_wav(src, np.zeros(4800, dtype=np.float32), channels=2)
    out = ensure_binaural_working_track(src, dst, "stereo", SpatialConfig())
    assert out == dst
    with wave.open(str(dst), "rb") as w:
        assert w.getnchannels() == 2


def test_spatialize_mono_center(tmp_path: Path) -> None:
    src = tmp_path / "mono.wav"
    dst = tmp_path / "binaural.wav"
    _write_wav(src, np.random.randn(4800).astype(np.float32) * 0.1, channels=1)
    spatialize_mono_to_binaural(src, dst, azimuth_deg=0.0)
    assert dst.exists()
    with wave.open(str(dst), "rb") as w:
        assert w.getnchannels() == 2
        n = w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
        stereo = data.reshape(-1, 2)
        # 居中时左右耳应几乎一致
        assert np.allclose(stereo[:, 0], stereo[:, 1], atol=0.01)


def test_spatialize_mono_right(tmp_path: Path) -> None:
    src = tmp_path / "mono.wav"
    dst = tmp_path / "binaural.wav"
    _write_wav(src, np.random.randn(4800).astype(np.float32) * 0.1, channels=1)
    spatialize_mono_to_binaural(src, dst, azimuth_deg=60.0)
    with wave.open(str(dst), "rb") as w:
        n = w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
        stereo = data.reshape(-1, 2)
        # 右侧声源：右耳振幅应大于左耳
        rms_l = np.sqrt(np.mean(stereo[:, 0] ** 2))
        rms_r = np.sqrt(np.mean(stereo[:, 1] ** 2))
        assert rms_r > rms_l


def test_batch_spatialize(tmp_path: Path) -> None:
    srcs = []
    for i in range(3):
        p = tmp_path / f"seg_{i:04d}.wav"
        _write_wav(p, np.random.randn(4800).astype(np.float32) * 0.1, channels=1)
        srcs.append(p)
    out_dir = tmp_path / "out"
    locations = {0: (-30.0, 0.9), 1: (0.0, 0.9), 2: (30.0, 0.9)}
    outs = batch_spatialize(srcs, locations, out_dir)
    assert len(outs) == 3
    assert all(p.exists() for p in outs)


def test_estimate_segment_azimuth() -> None:
    sr = 48000
    dur = 0.5
    n = int(sr * dur)
    t = np.arange(n) / sr
    # 生成正弦，右耳延迟 10 样本（约 +30°）
    signal = np.sin(2 * np.pi * 440 * t).astype(np.float32) * 0.5
    delay = 10
    left = np.concatenate([signal, np.zeros(delay)])
    right = np.concatenate([np.zeros(delay), signal])
    loc = estimate_segment_azimuth(left, right, sr, 0.0, dur + delay / sr)
    assert loc is not None
    assert loc.azimuth_deg > 10  # 应该在右侧
    assert loc.confidence > 0.5


def test_estimate_speaker_locations(tmp_path: Path) -> None:
    sr = 48000
    n = sr
    t = np.arange(n) / sr
    signal = np.sin(2 * np.pi * 440 * t).astype(np.float32) * 0.5
    stereo = np.column_stack([signal, signal])
    p = tmp_path / "binaural.wav"
    _write_wav(p, stereo, channels=2)
    segs = Segments(segments=[
        Segment(id=0, start=0.0, end=0.5, text="hello"),
    ])
    locs = estimate_speaker_locations(p, segs, SpatialConfig())
    assert len(locs) == 1
    assert locs[0].seg_id == 0
