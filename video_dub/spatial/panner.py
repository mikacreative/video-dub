"""单声道语音空间化：用 ITD/ILD 把 TTS 输出渲染到指定方位。

MVP 简化：只处理水平方位（azimuth），忽略 elevation。
方法：耳间时间差（ITD）+ 耳间电平差（ILD）。
"""

from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import numpy as np

from video_dub.utils import require_ffmpeg


# 与 localizer 保持一致的耳部参数
_EAR_DISTANCE_M = 0.18
_SPEED_OF_SOUND = 343.0
_MAX_ITD_S = _EAR_DISTANCE_M / _SPEED_OF_SOUND  # 约 0.525 ms


def _azimuth_to_itd_ild(azimuth_deg: float, sr: int) -> tuple[float, float]:
    """方位角 → (ITD 样本数, ILD 右耳增益)。正 azimuth = 声源在右。"""
    azimuth_deg = max(-90.0, min(90.0, azimuth_deg))
    sin_theta = math.sin(math.radians(azimuth_deg))
    # ITD：声源在右时，右耳先听到（右耳延迟小，左耳延迟大）
    itd_samples = sin_theta * _MAX_ITD_S * sr
    # ILD：声源在右时，右耳更响。用 sin/cos 定律，最大 ±6dB
    # 右耳增益 = cos(θ - 45°)/√2，左耳增益 = cos(θ + 45°)/√2
    # 简化为：右耳相对增益 = 10^(azimuth/60)
    ild_right = 10.0 ** (azimuth_deg / 60.0)
    return float(itd_samples), float(ild_right)


def spatialize_mono_to_binaural(
    src_mono: Path,
    dst_binaural: Path,
    azimuth_deg: float,
    sr: int = 48000,
) -> None:
    """把单声道 wav 渲染成指定方位的 Binaural 立体声。

    用 numpy 直接操作样本，避免 ffmpeg 滤镜在样本级延迟上的不精确。
    """
    with wave.open(str(src_mono), "rb") as w:
        src_sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        # 意外多声道：取第一路
        data = data.reshape(-1, ch)[:, 0]

    # 重采样到目标 sr（简单线性插值，TTS 输出通常是 24k，48k 上采样）
    if src_sr != sr:
        ratio = sr / src_sr
        new_len = int(len(data) * ratio)
        x_old = np.arange(len(data))
        x_new = np.linspace(0, len(data) - 1, new_len)
        data = np.interp(x_new, x_old, data).astype(np.float32)

    itd, ild_right = _azimuth_to_itd_ild(azimuth_deg, sr)
    ild_left = 1.0 / ild_right

    # 应用 ITD：正 itd 表示右耳领先（左耳需要延迟 itd 样本）
    delay_left = max(0, int(round(itd)))
    delay_right = max(0, int(round(-itd)))

    # 预分配
    total = len(data) + max(delay_left, delay_right)
    left = np.zeros(total, dtype=np.float32)
    right = np.zeros(total, dtype=np.float32)

    left[delay_left:delay_left + len(data)] = data * ild_left
    right[delay_right:delay_right + len(data)] = data * ild_right

    # 裁剪到统一长度
    out_len = min(len(left), len(right))
    left = left[:out_len]
    right = right[:out_len]

    # 防止 clipping
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1.0)
    if peak > 0.95:
        left /= peak
        right /= peak

    stereo = np.column_stack([left, right]).reshape(-1)
    pcm16 = (stereo * 32767.0).astype("<i2")

    dst_binaural.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst_binaural), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def batch_spatialize(
    mono_wavs: list[Path],
    locations: dict[int, tuple[float, float]],
    out_dir: Path,
    default_azimuth: float = 0.0,
    min_confidence: float = 0.3,
) -> list[Path]:
    """批量把单声道 wav 按方位渲染为 Binaural。

    locations: {seg_id: (azimuth_deg, confidence)}
    置信度不足或缺失的段用 default_azimuth（居中）。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    outs: list[Path] = []
    for p in mono_wavs:
        # 从文件名 seg_NNNN.wav 提取 seg_id
        stem = p.stem
        try:
            seg_id = int(stem.split("_")[1])
        except (IndexError, ValueError):
            seg_id = -1
        az, conf = locations.get(seg_id, (default_azimuth, 0.0))
        if conf < min_confidence:
            az = default_azimuth
        out = out_dir / f"{stem}_binaural.wav"
        spatialize_mono_to_binaural(p, out, az)
        outs.append(out)
    return outs
