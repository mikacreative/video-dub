"""参考音频质量评估。

判断某个说话人的片段是否适合作为 TTS voice clone 的参考音。
太短的、音量太低的、静音占比过高的都不适合。
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from video_dub.types import Segment
from video_dub.utils import probe_max_volume_db


MIN_REF_DURATION_S = 3.0
MAX_REF_DURATION_S = 15.0
MIN_PEAK_DB = -30.0
MAX_SILENCE_RATIO = 0.4


def evaluate_reference(seg: Segment, audio_path: Path) -> tuple[bool, str]:
    """评估某段原声是否适合作为 voice clone 参考。

    返回 (是否可用, 原因)。原因用于 GUI 显示，如「片段太短」。
    """
    dur = seg.end - seg.start
    if dur < MIN_REF_DURATION_S:
        return False, f"片段太短（{dur:.1f}s < {MIN_REF_DURATION_S}s）"

    if not audio_path.exists():
        return False, "参考音频不存在"

    peak = probe_max_volume_db(audio_path)
    if peak < MIN_PEAK_DB:
        return False, f"音量过低（峰值 {peak:.1f} dB）"

    # 静音占比：如果大片段都是静音，说明没有有效语音
    silence_ratio = _measure_silence_ratio(audio_path)
    if silence_ratio > MAX_SILENCE_RATIO:
        return False, f"静音占比过高（{silence_ratio:.0%}）"

    if dur > MAX_REF_DURATION_S:
        return True, f"可用（取前 {MAX_REF_DURATION_S:.0f}s）"
    return True, "可用"


def _measure_silence_ratio(path: Path, threshold: float = 0.02, window_s: float = 0.05) -> float:
    """测量音频中静音窗口的占比。"""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0

    if len(data) == 0:
        return 1.0

    win = max(1, int(sr * window_s))
    n_windows = len(data) // win
    if n_windows == 0:
        return 1.0

    silent = 0
    for i in range(n_windows):
        frame = data[i * win:(i + 1) * win]
        rms = float(np.sqrt(np.mean(frame ** 2)))
        if rms < threshold:
            silent += 1
    return silent / n_windows
