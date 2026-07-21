"""说话人方位估计：从 Binaural 音轨估计每段语音的水平方位角。

MVP 只输出 azimuth（左右方位），不估计 elevation。
方法：GCC-PHAT 估计 ITD（耳间时间差）+ ILD（耳间电平差）辅助。
"""

from __future__ import annotations

import json
import math
import wave
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from video_dub.config import SpatialConfig
from video_dub.types import Segments


@dataclass
class SegmentLocation:
    seg_id: int
    azimuth_deg: float      # 正 = 右，负 = 左，0 = 正前方
    confidence: float       # 0-1，互相关峰值归一化
    itd_samples: float      # 估计的耳间样本差
    ild_db: float           # 右耳相对左耳的电平差


# 人耳参数
_EAR_DISTANCE_M = 0.18       # 耳间距（米）
_SPEED_OF_SOUND = 343.0      # 声速（m/s）
_MAX_ITD_S = _EAR_DISTANCE_M / _SPEED_OF_SOUND  # 约 0.000525 s


def _read_stereo_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
    if ch == 1:
        # 单声道：左右一样
        return np.column_stack([data, data]), sr
    if ch == 2:
        return data.reshape(-1, 2), sr
    # 多声道取前两路
    return data.reshape(-1, ch)[:, :2], sr


def _gcc_phat(sig: np.ndarray, ref: np.ndarray, max_tau: int) -> tuple[float, float]:
    """GCC-PHAT 互相关。返回 (延迟样本数, 峰值置信度)。"""
    n = len(sig) + len(ref)
    nfft = 1 << (n - 1).bit_length()
    SIG = np.fft.rfft(sig, n=nfft)
    REF = np.fft.rfft(ref, n=nfft)
    R = SIG * np.conj(REF)
    R /= np.abs(R) + 1e-10
    cc = np.fft.irfft(R, n=nfft)
    max_shift = min(nfft // 2, max_tau)
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift + 1]))
    shift = int(np.argmax(cc)) - max_shift
    confidence = float(np.max(cc) / (np.mean(cc) + 1e-10))
    return float(shift), min(confidence, 1.0)


def estimate_segment_azimuth(
    left: np.ndarray,
    right: np.ndarray,
    sr: int,
    start_s: float,
    end_s: float,
) -> SegmentLocation | None:
    """估计单段语音的方位角。返回 None 表示段太短或无效。"""
    s0 = max(0, int(start_s * sr))
    s1 = min(len(left), int(end_s * sr))
    if s1 - s0 < sr // 10:  # 短于 100ms 不估计
        return None

    l = left[s0:s1]
    r = right[s0:s1]

    # ILD：右耳相对左耳的电平差
    rms_l = float(np.sqrt(np.mean(l ** 2)))
    rms_r = float(np.sqrt(np.mean(r ** 2)))
    ild_db = 20.0 * math.log10((rms_r + 1e-10) / (rms_l + 1e-10))

    # GCC-PHAT：正 shift 表示右耳领先（声源在右）
    max_tau = int(_MAX_ITD_S * sr) + 2
    shift, confidence = _gcc_phat(r, l, max_tau)

    # ITD → 方位角：sin(θ) = shift * c / (d * sr)
    sin_theta = (shift * _SPEED_OF_SOUND) / (_EAR_DISTANCE_M * sr)
    sin_theta = max(-1.0, min(1.0, sin_theta))
    azimuth = math.degrees(math.asin(sin_theta))

    # ILD 辅助：如果 ILD 与 ITD 符号矛盾，降低置信度
    if (ild_db > 1.5 and azimuth < -5) or (ild_db < -1.5 and azimuth > 5):
        confidence *= 0.5

    return SegmentLocation(
        seg_id=-1,
        azimuth_deg=round(azimuth, 1),
        confidence=round(confidence, 3),
        itd_samples=round(shift, 2),
        ild_db=round(ild_db, 2),
    )


def estimate_speaker_locations(
    binaural_audio: Path,
    segs: Segments,
    cfg: SpatialConfig,
) -> list[SegmentLocation]:
    """为每个 ASR 段估计方位角，返回 SegmentLocation 列表。"""
    stereo, sr = _read_stereo_wav(binaural_audio)
    left = stereo[:, 0]
    right = stereo[:, 1]

    locations: list[SegmentLocation] = []
    for seg in segs.segments:
        loc = estimate_segment_azimuth(left, right, sr, seg.start, seg.end)
        if loc is None:
            continue
        loc.seg_id = seg.id
        locations.append(loc)
    return locations


def write_spatial_report(locations: list[SegmentLocation], out: Path) -> None:
    """把方位估计结果写入 JSON。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(loc) for loc in locations]
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
