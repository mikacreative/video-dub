"""参考音频质量评估。

判断某个说话人的片段是否适合作为 TTS voice clone 的参考音。

长视频场景下，说话片段可能被 BGM、环境噪音、停顿打断，因此：
1. 静音占比阈值分三级：严格(0.4)、普通(0.6)、宽松(0.8)
2. 增加语音密度评估：即使静音占比高，如果有足够的语音片段，也可以接受
3. 增加分级评估：可用/可用(质量一般)/不可用
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from video_dub.types import Segment


MIN_REF_DURATION_S = 3.0
MAX_REF_DURATION_S = 15.0
MIN_PEAK_DB = -35.0


MAX_SILENCE_RATIO_STRICT = 0.4
MAX_SILENCE_RATIO_NORMAL = 0.6
MAX_SILENCE_RATIO_RELAXED = 0.8

MIN_VOICE_FRAGMENTS = 3
MIN_VOICE_DURATION_S = 2.0


def evaluate_reference(seg: Segment, audio_path: Path, strict: bool = False) -> tuple[bool, str]:
    """评估某段原声是否适合作为 voice clone 参考。

    返回 (是否可用, 原因)。原因用于 GUI 显示，如「片段太短」。

    strict=True 使用严格标准（用于短视频），False 使用宽松标准（用于长视频）。
    """
    dur = seg.end - seg.start
    if dur < MIN_REF_DURATION_S:
        return False, f"片段太短（{dur:.1f}s < {MIN_REF_DURATION_S}s）"

    if not audio_path.exists():
        return False, "参考音频不存在"

    peak = _probe_max_volume_db_direct(audio_path)
    if peak < MIN_PEAK_DB:
        return False, f"音量过低（峰值 {peak:.1f} dB）"

    silence_ratio = _measure_silence_ratio(audio_path)
    voice_fragments, total_voice_dur = _measure_voice_activity(audio_path)

    max_silence = MAX_SILENCE_RATIO_STRICT if strict else MAX_SILENCE_RATIO_RELAXED

    if silence_ratio <= MAX_SILENCE_RATIO_STRICT:
        status = "可用"
    elif silence_ratio <= MAX_SILENCE_RATIO_NORMAL:
        status = f"可用（静音占比 {silence_ratio:.0%}）"
    elif silence_ratio <= max_silence:
        if voice_fragments >= MIN_VOICE_FRAGMENTS and total_voice_dur >= MIN_VOICE_DURATION_S:
            status = f"可用（语音稀疏，静音占比 {silence_ratio:.0%}）"
        else:
            return False, f"静音占比过高（{silence_ratio:.0%}）且语音片段过少"
    else:
        return False, f"静音占比过高（{silence_ratio:.0%}）"

    if dur > MAX_REF_DURATION_S:
        status = f"{status}（取前 {MAX_REF_DURATION_S:.0f}s）"
    return True, status


def _probe_max_volume_db_direct(path: Path) -> float:
    """直接读取 WAV 文件计算峰值电平（dBFS）。

    避免调用 ffmpeg，提高测试稳定性。
    """
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0

    if len(data) == 0:
        return float("-inf")

    max_val = float(np.max(np.abs(data)))
    if max_val == 0:
        return float("-inf")

    return 20 * np.log10(max_val)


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


def _measure_voice_activity(
    path: Path,
    threshold: float = 0.02,
    frame_ms: float = 30.0,
    hop_ms: float = 10.0,
    min_voice_ms: float = 300.0,
    merge_gap_ms: float = 500.0,
) -> tuple[int, float]:
    """测量音频中的语音片段数量和总语音时长。"""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0

    if len(data) == 0:
        return 0, 0.0

    frame = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    min_voice_frames = max(1, int(sr * min_voice_ms / 1000))
    merge_gap_frames = int(sr * merge_gap_ms / 1000)

    voice_frames: list[tuple[int, int]] = []
    for i in range(0, len(data) - frame + 1, hop):
        chunk = data[i:i + frame]
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        if rms >= threshold:
            voice_frames.append((i, i + frame))

    if not voice_frames:
        return 0, 0.0

    merged: list[list[int]] = [[voice_frames[0][0], voice_frames[0][1]]]
    for start, end in voice_frames[1:]:
        if start - merged[-1][1] <= merge_gap_frames:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    filtered = [(s, e) for s, e in merged if e - s >= min_voice_frames]
    total_dur = sum(e - s for s, e in filtered) / sr

    return len(filtered), total_dur
