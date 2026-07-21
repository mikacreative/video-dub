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
    voice = ctx.paths.aligned_audio
    bgm = ctx.paths.bgm_audio
    srt = ctx.paths.subtitle_srt
    out = ctx.paths.output_video

    if not src_video.exists():
        raise FileNotFoundError(f"原视频不存在: {src_video}")
    if not voice.exists():
        raise FileNotFoundError(f"配音音轨不存在: {voice}")
    has_bgm = (
        ctx.config.separate.enabled
        and bgm.exists()
        and bgm.stat().st_size > 0
    )

    has_subs = srt.exists() and srt.stat().st_size > 0
    burn = cfg.burn_subs and has_subs
    soft_subs = (not cfg.burn_subs) and has_subs

    # ffmpeg 8.1 要求所有 -i 在前，所有 -map 在后。先收集输入。
    inputs: list[str] = [
        "-i", str(src_video),  # input 0
        "-i", str(voice),      # input 1: 配音人声（mono）
    ]
    if has_bgm:
        inputs.extend(["-i", str(bgm)])  # input 2: 分离出的伴奏/环境声（立体声）
    srt_idx = len(inputs) // 2
    if soft_subs:
        inputs.extend(["-i", str(srt)])

    # 音频总线：人声轨已是 Binaural 立体声（M7 空间化后），直接采样率匹配；
    # 有 BGM 就叠上（BGM 保持原电平），最后过 EBU R128 响度归一
    # （-16 LUFS 是网络视频通行标准）。
    filters = ["[1:a]aresample=48000,aformat=channel_layouts=stereo[voice]"]
    if has_bgm:
        filters.append("[2:a]aresample=48000,aformat=channel_layouts=stereo[bgm]")
        filters.append("[voice][bgm]amix=inputs=2:duration=longest"
                       ":dropout_transition=0:normalize=0[mixed]")
        mixed = "[mixed]"
    else:
        mixed = "[voice]"
    filters.append(f"{mixed}loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[aout]")
    filter_complex = ";".join(filters)

    maps: list[str] = ["-map", "0:v:0", "-map", "[aout]"]
    if soft_subs:
        maps.extend(["-map", f"{srt_idx}:s?"])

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

    # 不用 -shortest：它靠截断掩盖上游长度错误（曾把 29s 超长音轨"修"没了）。
    # 音轨长度由 align 的 clamp + BGM 原生长度共同保证 ≈ 视频长度。
    args = [
        *inputs,
        "-filter_complex", filter_complex,
        *maps,
        *video_enc,
        *encoders,
        *meta,
        "-movflags", "+faststart",
        str(out),
    ]
    run_ffmpeg(args)
    return out
