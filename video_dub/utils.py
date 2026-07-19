"""通用工具。"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import wave as wavemod
from pathlib import Path

from video_dub.types import Segment


def short_hash(text: str, length: int = 8) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:length]


def job_id_for(video_path: Path) -> str:
    """基于视频绝对路径 + mtime 生成稳定 job id。"""
    key = f"{video_path.resolve()}|{video_path.stat().st_mtime}"
    return short_hash(key)


def require_ffmpeg() -> str:
    """检查 ffmpeg 在 PATH 里。返回路径。"""
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError(
            "ffmpeg 不在 PATH 中。请先安装 ffmpeg 并加入系统 PATH。"
            "Windows: choco install ffmpeg 或 https://www.gyan.dev/ffmpeg/builds/"
        )
    return path


def require_ffprobe() -> str:
    path = shutil.which("ffprobe")
    if not path:
        raise RuntimeError("ffprobe 不在 PATH 中（ffmpeg 同源包）。")
    return path


def run_ffmpeg(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    """跑 ffmpeg，安静模式（-hide_banner -loglevel error）。"""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def estimate_f0_median(samples, sr: int) -> float:
    """自相关法估计基频中位数（Hz）。samples 为归一化 float 单声道数组。

    只统计有声帧（RMS>0.05），无声或估不出返回 0。
    用途：按说话人原声判性别（成年女声约 165-255Hz，男声约 85-155Hz）。
    """
    import numpy as np
    x = samples / (abs(samples).max() or 1.0)
    vals = []
    win = int(sr * 0.04)
    for i in range(0, len(x) - win, win // 2):
        frame = x[i:i + win]
        if (frame ** 2).mean() ** 0.5 < 0.05:
            continue
        frame = frame - frame.mean()
        corr = np.correlate(frame, frame, "full")[win - 1:]
        lo, hi = int(sr / 400), int(sr / 70)
        if hi >= len(corr):
            continue
        k = int(np.argmax(corr[lo:hi])) + lo
        if corr[k] > 0.3 * corr[0]:
            vals.append(sr / k)
    return float(np.median(vals)) if vals else 0.0


def probe_max_volume_db(path: Path) -> float:
    """用 ffmpeg volumedetect 拿峰值电平（dBFS）。纯静音返回 -inf。"""
    require_ffmpeg()
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
        check=False, capture_output=True, text=True,
    )
    # volumedetect 统计信息走 stderr
    for line in out.stderr.splitlines():
        if "max_volume:" in line:
            return float(line.split("max_volume:")[1].strip().split()[0])
    return float("-inf")


def probe_duration(path: Path) -> float:
    """用 ffprobe 拿时长（秒）。"""
    ffprobe = require_ffprobe()
    out = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    return float(out.stdout.strip())


def _write_silence_wav(path: Path, duration_s: float, sample_rate: int) -> None:
    """写一段单声道 PCM 静音 wav。"""
    n = max(1, int(duration_s * sample_rate))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wavemod.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x00\x00" * n)


def _probe_wav_sample_rate(path: Path) -> int:
    """读取 wav 采样率。"""
    with wavemod.open(str(path), "rb") as w:
        return w.getframerate()


def extract_speaker_preview(
    source_audio: Path,
    output_path: Path,
    segments: list[Segment],
    max_total_s: float = 8.0,
    gap_s: float = 0.3,
) -> None:
    """从 source_audio 切出指定说话人的片段并拼成一段试听文件。

    每个片段之间插 gap_s 静音，总时长不超过 max_total_s。用于 GUI 说话人
    音色分配面板的「▶ 试听原声」功能。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not segments:
        sr = _probe_wav_sample_rate(source_audio) if source_audio.exists() else 16000
        _write_silence_wav(output_path, 0.5, sr)
        return

    require_ffmpeg()

    segments = sorted(segments, key=lambda s: s.start)
    sr = _probe_wav_sample_rate(source_audio)

    temp_dir = output_path.parent / f".preview_tmp_{output_path.stem}"
    temp_dir.mkdir(parents=True, exist_ok=True)

    try:
        gap_path = temp_dir / "gap.wav"
        _write_silence_wav(gap_path, gap_s, sr)

        clip_paths: list[Path] = []
        total = 0.0
        for seg in segments:
            dur = seg.end - seg.start
            if total + dur > max_total_s:
                dur = max(0.0, max_total_s - total)
                if dur < 0.2:
                    break
            clip_path = temp_dir / f"clip_{len(clip_paths):04d}.wav"
            run_ffmpeg([
                "-i", str(source_audio),
                "-ss", str(seg.start),
                "-t", str(dur),
                "-acodec", "pcm_s16le",
                "-ar", str(sr),
                "-ac", "1",
                str(clip_path),
            ])
            clip_paths.append(clip_path)
            total += dur
            if total >= max_total_s:
                break

        if not clip_paths:
            _write_silence_wav(output_path, 0.5, sr)
            return

        list_path = temp_dir / "concat.txt"
        lines: list[str] = []
        for i, clip in enumerate(clip_paths):
            if i > 0:
                lines.append(f"file '{gap_path.resolve()}'")
            lines.append(f"file '{clip.resolve()}'")
        list_path.write_text("\n".join(lines), encoding="utf-8")

        run_ffmpeg([
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_path),
            "-acodec", "pcm_s16le",
            str(output_path),
        ])
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
