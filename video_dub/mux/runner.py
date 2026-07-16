"""ffmpeg remux：新音轨 + 原视频流 + 可选字幕。

两种字幕模式：
- burn_subs=false（默认）：把 srt 作为软字幕封装进 mp4（mov_text codec）
- burn_subs=true：把字幕烧进视频画面（subtitles 滤镜），需要重新编码视频，慢
"""

from __future__ import annotations

from pathlib import Path

from video_dub.pipeline.orchestrator import JobContext
from video_dub.utils import run_ffmpeg


def run_mux(ctx: JobContext) -> Path:
    cfg = ctx.config.mux
    src_video = ctx.paths.source_video
    new_audio = ctx.paths.aligned_audio
    srt = ctx.paths.subtitle_srt
    out = ctx.paths.output_video

    if not src_video.exists():
        raise FileNotFoundError(f"原视频不存在: {src_video}")
    if not new_audio.exists():
        raise FileNotFoundError(f"新音轨不存在: {new_audio}")

    has_subs = srt.exists() and srt.stat().st_size > 0
    burn = cfg.burn_subs and has_subs
    soft_subs = (not cfg.burn_subs) and has_subs

    # ffmpeg 8.1 要求所有 -i 在前，所有 -map 在后。先收集输入。
    inputs: list[str] = [
        "-i", str(src_video),  # input 0
        "-i", str(new_audio),  # input 1
    ]
    if soft_subs:
        inputs.extend(["-i", str(srt)])  # input 2

    # 然后收集 maps
    maps: list[str] = ["-map", "0:v:0", "-map", "1:a:0"]
    if soft_subs:
        maps.extend(["-map", "2:s?"])

    # 编码选项
    encoders: list[str] = ["-c:a", cfg.audio_codec, "-b:a", cfg.audio_bitrate,
                          "-ar", "48000", "-ac", "2"]
    if soft_subs:
        encoders.extend(["-c:s", "mov_text"])

    # 视频编码
    if burn:
        # 烧字幕：需要 libx264 重新编码
        vf = f"subtitles={srt.as_posix()}"
        video_enc = ["-c:v", "libx264", "-preset", "fast", "-crf", "20", "-vf", vf]
    else:
        video_enc = ["-c:v", cfg.video_codec]

    # 元数据
    meta: list[str] = ["-metadata:s:a:0", "language=zho"]
    if soft_subs:
        meta.extend(["-metadata:s:s:0", "language=zho"])

    args = [
        *inputs,
        *maps,
        *video_enc,
        *encoders,
        *meta,
        "-movflags", "+faststart",
        "-shortest",
        str(out),
    ]
    run_ffmpeg(args)
    return out