"""从原视频提取说话人参考音频。

为每个聚类出的说话人，找出最长、最干净的连续片段，切出来作为 TTS voice clone
的参考音。ref_text 直接复用该段的 ASR 转写。

长视频处理策略：
1. 跨 segment 合并：把同一个说话人的多个短片段合并成一个更长的参考音
2. 多策略尝试：VAD 抓连续语音段、RMS 抓能量密集窗口、跨段拼接
3. 宽松评估：对长视频使用更宽松的静音占比阈值
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from video_dub.pipeline.orchestrator import JobContext
from video_dub.types import Segment, Segments
from video_dub.utils import require_ffmpeg, run_ffmpeg
from video_dub.voice_clone.evaluator import MAX_REF_DURATION_S, MIN_REF_DURATION_S, evaluate_reference


def _cut_segment_pure_python(
    source_audio: Path,
    output_path: Path,
    start: float,
    end: float,
    target_sr: int,
) -> None:
    """纯 Python 实现的音频切割（不依赖 ffmpeg）。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(source_audio), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0

    if ch > 1:
        data = data.reshape(-1, ch)[:, 0]

    s0 = max(0, int(start * sr))
    s1 = min(len(data), int(end * sr))
    segment = data[s0:s1]

    if sr != target_sr:
        from scipy.signal import resample
        segment = resample(segment, int(len(segment) * target_sr / sr))

    segment = (segment * 32767).astype("<i2")

    with wave.open(str(output_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(target_sr)
        w.writeframes(segment.tobytes())


def _cut_segment(
    source_audio: Path,
    output_path: Path,
    start: float,
    end: float,
    sample_rate: int,
) -> None:
    """从 source_audio 切出指定时间段。强制单声道，避免 VR/立体声素材的声道
    布局导致某一声道语音过弱，从而让静音检测误判。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        require_ffmpeg()
        run_ffmpeg([
            "-i", str(source_audio),
            "-ss", str(start),
            "-t", str(end - start),
            "-acodec", "pcm_s16le",
            "-ar", str(sample_rate),
            "-ac", "1",
            str(output_path),
        ])
    except Exception:
        _cut_segment_pure_python(source_audio, output_path, start, end, sample_rate)


def _probe_wav_sample_rate(path: Path) -> int:
    with wave.open(str(path), "rb") as w:
        return w.getframerate()


def _read_mono_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch)[:, 0]
    return data, sr


def _detect_voice_activity(
    samples: np.ndarray,
    sr: int,
    seg_start: float,
    seg_end: float,
    frame_ms: float = 30.0,
    hop_ms: float = 10.0,
    energy_threshold: float = 0.015,
    min_voice_s: float = 0.3,
    merge_gap_s: float = 0.5,
) -> list[tuple[float, float]]:
    """在 segment 内部做简易 VAD，返回 [(voice_start, voice_end), ...]。

    用短时能量检测语音帧，合并成连续语音段。阈值 0.015 略低于
    `_measure_silence_ratio` 的 0.02，确保能抓到轻语音但过滤纯 BGM/底噪。
    """
    s0 = max(0, int(seg_start * sr))
    s1 = min(len(samples), int(seg_end * sr))
    if s1 <= s0:
        return []

    frame = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    segment = samples[s0:s1]

    # 1. 逐帧能量检测
    voice_frames: list[tuple[float, float]] = []
    for i in range(0, len(segment) - frame + 1, hop):
        chunk = segment[i:i + frame]
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        if rms >= energy_threshold:
            t0 = (s0 + i) / sr
            t1 = (s0 + i + frame) / sr
            voice_frames.append((t0, t1))

    if not voice_frames:
        return []

    # 2. 合并相邻帧为连续段
    merged: list[list[float]] = [[voice_frames[0][0], voice_frames[0][1]]]
    for t0, t1 in voice_frames[1:]:
        if t0 - merged[-1][1] <= merge_gap_s:
            merged[-1][1] = t1
        else:
            merged.append([t0, t1])

    # 3. 过滤太短的段
    return [(a, b) for a, b in merged if b - a >= min_voice_s]


def _pick_best_voice_window(
    voice_regions: list[tuple[float, float]],
    min_s: float = MIN_REF_DURATION_S,
    max_s: float = MAX_REF_DURATION_S,
    merge_gap_s: float = 5.0,
) -> tuple[float, float] | None:
    """从 VAD 语音段里挑一个最适合做参考音的窗口。

    优先选长度在 [min_s, max_s] 内的最长段；没有则把相邻段拼到 min_s。
    merge_gap_s 放宽到 5s：说话人可能每句都很短，中间隔几秒喘息/BGM，
    不拼起来永远凑不够 min_s。
    """
    if not voice_regions:
        return None

    # 单段长度足够的，取最长者
    long_enough = [r for r in voice_regions if r[1] - r[0] >= min_s]
    if long_enough:
        best = max(long_enough, key=lambda r: r[1] - r[0])
        end = min(best[1], best[0] + max_s)
        return best[0], end

    # 单段不够，把相邻段拼起来（间隔 < merge_gap_s 视为连续语境）
    merged: list[list[float]] = [[voice_regions[0][0], voice_regions[0][1]]]
    for a, b in voice_regions[1:]:
        if a - merged[-1][1] < merge_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    long_enough = [r for r in merged if r[1] - r[0] >= min_s]
    if long_enough:
        best = max(long_enough, key=lambda r: r[1] - r[0])
        end = min(best[1], best[0] + max_s)
        return best[0], end

    return None


def _find_best_windows(
    samples: np.ndarray,
    sr: int,
    seg_start: float,
    seg_end: float,
    window_s: float = MAX_REF_DURATION_S,
    step_s: float = 1.0,
    top_n: int = 3,
) -> list[tuple[float, float, float]]:
    """在长 segment 内部滑动搜索，按 RMS 降序返回前 top_n 个候选窗口。"""
    seg_dur = seg_end - seg_start
    if seg_dur <= window_s:
        return [(seg_start, seg_end, 0.0)]

    s0 = max(0, int(seg_start * sr))
    s1 = min(len(samples), int(seg_end * sr))
    if s1 - s0 < int(window_s * sr):
        return []

    win = int(window_s * sr)
    step = max(1, int(step_s * sr))
    candidates: list[tuple[float, float, float]] = []

    for start in range(s0, s1 - win + 1, step):
        frame = samples[start:start + win]
        rms = float(np.sqrt(np.mean(frame ** 2)))
        w_start = start / sr
        w_end = min(w_start + window_s, seg_end)
        candidates.append((w_start, w_end, rms))

    candidates.sort(key=lambda x: x[2], reverse=True)
    picked: list[tuple[float, float, float]] = []
    for cand in candidates:
        overlapped = False
        for p in picked:
            overlap = min(cand[1], p[1]) - max(cand[0], p[0])
            if overlap > window_s * 0.5:
                overlapped = True
                break
        if not overlapped:
            picked.append(cand)
        if len(picked) >= top_n:
            break
    return picked


def _merge_short_segments(
    speaker_segs: list[Segment],
    max_gap_s: float = 3.0,
    max_total_dur_s: float = MAX_REF_DURATION_S,
) -> list[tuple[float, float, str]]:
    """把同一个说话人的多个短片段合并成候选参考区间。

    返回 [(merged_start, merged_end, merged_text), ...]，按合并后时长降序排列。
    """
    if not speaker_segs:
        return []

    sorted_segs = sorted(speaker_segs, key=lambda s: s.start)

    merged_groups: list[tuple[float, float, list[str]]] = [
        (sorted_segs[0].start, sorted_segs[0].end, [sorted_segs[0].text])
    ]

    for seg in sorted_segs[1:]:
        last_start, last_end, last_texts = merged_groups[-1]
        gap = seg.start - last_end
        if gap <= max_gap_s and (seg.end - last_start) <= max_total_dur_s:
            merged_groups[-1] = (last_start, seg.end, last_texts + [seg.text])
        else:
            merged_groups.append((seg.start, seg.end, [seg.text]))

    result = [
        (start, end, " ".join(texts).strip())
        for start, end, texts in merged_groups
        if end - start >= MIN_REF_DURATION_S
    ]

    return sorted(result, key=lambda x: x[1] - x[0], reverse=True)


def extract_speaker_references(
    source_audio: Path,
    segs: Segments,
    output_dir: Path,
    ctx: JobContext,
) -> dict[str, tuple[Path, str, str]]:
    """为每个说话人提取参考音频。

    返回 {speaker: (ref_audio_path, ref_text, status)}。
    status 是「可用」或失败原因，用于 GUI 显示。

    长视频处理策略：
    1. 单段策略：尝试每个 segment 的原始片段和内部搜索的窗口
    2. 合并策略：把多个短 segment 合并成更长的参考音
    3. 宽松评估：使用宽松的静音占比阈值
    """
    by_speaker: dict[str, list[Segment]] = {}
    for seg in segs.segments:
        if seg.speaker is not None:
            by_speaker.setdefault(seg.speaker, []).append(seg)

    if not by_speaker:
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    sr = _probe_wav_sample_rate(source_audio) if source_audio.exists() else 16000

    # 整轨读入内存，供长 segment 滑动搜窗口用（16k mono 17 分钟约 32MB，可接受）
    samples, _ = _read_mono_wav(source_audio) if source_audio.exists() else (np.array([]), sr)

    result: dict[str, tuple[Path, str, str]] = {}
    for spk, speaker_segs in sorted(by_speaker.items()):
        best: tuple[Path, str, str] | None = None

        # 策略 1：尝试单个 segment（按时长降序）
        ctx.log(f"[voice_clone] {spk}: 尝试单段策略（{len(speaker_segs)} 个片段）")
        candidates = sorted(speaker_segs, key=lambda s: s.end - s.start, reverse=True)
        for cand in candidates:
            windows: list[tuple[float, float]] = []
            if cand.end - cand.start > MAX_REF_DURATION_S and len(samples) > 0:
                voice_regions = _detect_voice_activity(
                    samples, sr, cand.start, cand.end,
                )
                picked = _pick_best_voice_window(voice_regions)
                if picked is not None:
                    windows.append(picked)
                for w_start, w_end, _ in _find_best_windows(
                    samples, sr, cand.start, cand.end,
                ):
                    windows.append((w_start, w_end))
            if not windows:
                windows = [(cand.start, cand.end)]

            for w_start, w_end in windows:
                ref_path = output_dir / f"ref_{spk}_seg{cand.id:04d}.wav"
                _cut_segment(source_audio, ref_path, w_start, w_end, sr)
                ok, reason = evaluate_reference(cand, ref_path, strict=False)
                if ok:
                    best = (ref_path, cand.text.strip(), reason)
                    ctx.log(f"[voice_clone] {spk}: 单段策略成功 -> {reason}")
                    break
                ref_path.unlink(missing_ok=True)
            if best is not None:
                break

        # 策略 2：跨段合并（如果单段策略失败）
        if best is None:
            ctx.log(f"[voice_clone] {spk}: 单段策略失败，尝试跨段合并策略")
            merged_segs = _merge_short_segments(speaker_segs)
            for m_start, m_end, m_text in merged_segs:
                ref_path = output_dir / f"ref_{spk}_merged.wav"
                _cut_segment(source_audio, ref_path, m_start, m_end, sr)
                dummy_seg = Segment(id=0, start=m_start, end=m_end, text=m_text)
                ok, reason = evaluate_reference(dummy_seg, ref_path, strict=False)
                if ok:
                    best = (ref_path, m_text, reason)
                    ctx.log(f"[voice_clone] {spk}: 跨段合并成功 -> {reason}")
                    break
                ref_path.unlink(missing_ok=True)

        # 策略 3：宽松 VAD 搜索（如果前两种策略都失败）
        if best is None and len(samples) > 0:
            ctx.log(f"[voice_clone] {spk}: 尝试宽松 VAD 搜索")
            all_regions = []
            for seg in speaker_segs:
                regions = _detect_voice_activity(
                    samples, sr, seg.start, seg.end,
                    energy_threshold=0.008,
                    min_voice_s=0.2,
                )
                all_regions.extend(regions)

            if all_regions:
                all_regions.sort(key=lambda r: r[0])
                picked = _pick_best_voice_window(all_regions, min_s=MIN_REF_DURATION_S)
                if picked is not None:
                    w_start, w_end = picked
                    ref_path = output_dir / f"ref_{spk}_vad.wav"
                    _cut_segment(source_audio, ref_path, w_start, w_end, sr)
                    dummy_seg = Segment(id=0, start=w_start, end=w_end, text="(VAD detected)")
                    ok, reason = evaluate_reference(dummy_seg, ref_path, strict=False)
                    if ok:
                        best = (ref_path, "参考音频", reason)
                        ctx.log(f"[voice_clone] {spk}: 宽松 VAD 搜索成功 -> {reason}")

        if best is not None:
            result[spk] = best
            ctx.log(f"[voice_clone] {spk}: 参考音 {best[0].name}（{len(best[1])} 字）")
        else:
            fallback = output_dir / f"ref_{spk}_unavailable.wav"
            first_seg = sorted(speaker_segs, key=lambda s: s.end - s.start, reverse=True)[0]
            _cut_segment(source_audio, fallback, first_seg.start, first_seg.end, sr)
            _, reason = evaluate_reference(first_seg, fallback, strict=False)
            result[spk] = (fallback, first_seg.text.strip(), reason)
            ctx.log(f"[voice_clone] {spk}: 无可用参考音（{reason}），回落默认音色")

    return result
