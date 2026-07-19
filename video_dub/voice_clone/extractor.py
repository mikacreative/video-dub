"""从原视频提取说话人参考音频。

为每个聚类出的说话人，找出最长、最干净的连续片段，切出来作为 TTS voice clone
的参考音。ref_text 直接复用该段的 ASR 转写。
"""

from __future__ import annotations

import wave
from pathlib import Path

from video_dub.pipeline.orchestrator import JobContext
from video_dub.types import Segment, Segments
from video_dub.utils import require_ffmpeg, run_ffmpeg
from video_dub.voice_clone.evaluator import MAX_REF_DURATION_S, evaluate_reference


def _cut_segment(
    source_audio: Path,
    output_path: Path,
    start: float,
    end: float,
    sample_rate: int,
) -> None:
    """从 source_audio 切出指定时间段。"""
    require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg([
        "-i", str(source_audio),
        "-ss", str(start),
        "-t", str(end - start),
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", "1",
        str(output_path),
    ])


def _probe_wav_sample_rate(path: Path) -> int:
    with wave.open(str(path), "rb") as w:
        return w.getframerate()


def extract_speaker_references(
    source_audio: Path,
    segs: Segments,
    output_dir: Path,
    ctx: JobContext,
) -> dict[str, tuple[Path, str, str]]:
    """为每个说话人提取参考音频。

    返回 {speaker: (ref_audio_path, ref_text, status)}。
    status 是「可用」或失败原因，用于 GUI 显示。
    """
    by_speaker: dict[str, list[Segment]] = {}
    for seg in segs.segments:
        if seg.speaker is not None:
            by_speaker.setdefault(seg.speaker, []).append(seg)

    if not by_speaker:
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    sr = _probe_wav_sample_rate(source_audio) if source_audio.exists() else 16000

    result: dict[str, tuple[Path, str, str]] = {}
    for spk, speaker_segs in sorted(by_speaker.items()):
        # 按时长降序，先尝试最长的片段
        candidates = sorted(speaker_segs, key=lambda s: s.end - s.start, reverse=True)
        best: tuple[Path, str, str] | None = None

        for cand in candidates:
            ref_path = output_dir / f"ref_{spk}_{cand.id:04d}.wav"
            _cut_segment(source_audio, ref_path, cand.start, cand.end, sr)
            ok, reason = evaluate_reference(cand, ref_path)
            if ok:
                # 超过上限则裁剪
                if cand.end - cand.start > MAX_REF_DURATION_S:
                    trimmed_path = output_dir / f"ref_{spk}_{cand.id:04d}_trimmed.wav"
                    _cut_segment(
                        source_audio, trimmed_path, cand.start,
                        cand.start + MAX_REF_DURATION_S, sr,
                    )
                    ref_path.unlink(missing_ok=True)
                    ref_path = trimmed_path
                best = (ref_path, cand.text.strip(), "可用")
                break
            ref_path.unlink(missing_ok=True)

        if best is not None:
            result[spk] = best
            ctx.log(f"[voice_clone] {spk}: 参考音 {best[0].name}（{len(best[1])} 字）")
        else:
            # 没有可用片段，用第一个片段的路径占位，状态写明原因
            fallback = output_dir / f"ref_{spk}_unavailable.wav"
            _cut_segment(source_audio, fallback, candidates[0].start, candidates[0].end, sr)
            _, reason = evaluate_reference(candidates[0], fallback)
            result[spk] = (fallback, candidates[0].text.strip(), reason)
            ctx.log(f"[voice_clone] {spk}: 无可用参考音（{reason}），回落默认音色")

    return result
