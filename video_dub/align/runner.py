"""时长对齐 + silence padding + 拼接 + 字幕生成。

策略：
1. 每段 wav：
   - 测 wav 实际时长 gen_dur
   - 目标时长 target_dur = seg.end - seg.start
   - ratio = target / gen
   - 如果 ratio 在 [max_compress, max_stretch] 内：用 atempo 链式变速到 target
   - 否则：保留原 wav，按需裁掉/补静音到 target_dur（避免段间 overlap）
2. 每段 wav 前面用 silence pad 到 seg.start 时间戳
3. concat demuxer 拼所有段到 05_aligned.wav
4. 末尾补静音到视频总时长
5. 同时写 SRT 字幕

中间产物落 outputs/<job>/_aligned/ 和 _timed/，方便排查。
"""

from __future__ import annotations

import shutil
import wave
from pathlib import Path

from video_dub.config import AlignConfig
from video_dub.pipeline.orchestrator import JobContext
from video_dub.types import Segments
from video_dub.utils import probe_duration, require_ffmpeg, run_ffmpeg


# 配音人声轨的总线采样率。16k 是 ASR 的规格，不是成品的规格——
# TTS 原生 24k，压到 16k 是白白丢音质；48k 与成品编码一致。
SAMPLE_RATE = 48000


# ---------- 工具 ----------


def _probe_channels(path: Path) -> int:
    """探测 wav 声道数。"""
    import wave as wavemod
    with wavemod.open(str(path), "rb") as w:
        return w.getnchannels()


def _atempo_chain(tempo: float) -> str:
    """ffmpeg atempo 单次限制 0.5–2.0，超出链式拼接。

    注意 tempo 是「速度倍率」不是「时长比」：atempo=2.0 让音频快一倍、时长减半
    （实测 10.0s -> 5.01s）。要把 gen_dur 变成 target_dur，倍率 = gen_dur/target_dur。
    """
    filters: list[str] = []
    r = tempo
    while r > 2.0:
        filters.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        filters.append("atempo=0.5")
        r *= 2.0
    filters.append(f"atempo={r:.4f}")
    return ",".join(filters)


def _fmt_srt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:
        ms = 0
        s += 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _write_srt(segs: Segments, path: Path) -> None:
    lines: list[str] = []
    for i, seg in enumerate(segs.segments, 1):
        lines.append(str(i))
        lines.append(f"{_fmt_srt_ts(seg.start)} --> {_fmt_srt_ts(seg.end)}")
        lines.append(seg.translated_text or seg.text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _silence_wav(path: Path, duration_s: float, channels: int = 1) -> None:
    """生成一段指定时长的静音 wav。"""
    n_samples = max(1, int(duration_s * SAMPLE_RATE))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"\x00\x00" * n_samples * channels)


def _mix_at_timestamps(
    parts: list[Path],
    segs: Segments,
    out: Path,
    total_dur_s: float,
    cfg: AlignConfig,
    channels: int = 1,
) -> None:
    """把多个 wav 按 seg.start 时间戳偏移后用 amix 累加，截断到 total_dur_s。

    每段 wav 时长应 = seg.end - seg.start。amix 非活跃段贡献 0，重叠部分不叠加。
    dropout_transition=0 防止渐变。
    """
    if not parts:
        raise ValueError("no wavs to mix")

    inputs: list[str] = []
    filters: list[str] = []
    fade_s = cfg.fade_ms / 1000.0
    for i, (seg, p) in enumerate(zip(segs.segments, parts)):
        inputs.extend(["-i", str(p)])
        delay_ms = int(round(seg.start * 1000))
        seg_dur = seg.end - seg.start
        # 每段首尾加淡入淡出，消掉 TTS abrupt start/end 在拼接处的咔哒声
        if fade_s > 0 and seg_dur > fade_s * 2:
            fade = (
                f"afade=t=in:st=0:d={fade_s:.3f},"
                f"afade=t=out:st={max(0, seg_dur - fade_s):.3f}:d={fade_s:.3f},"
            )
        else:
            fade = ""
        filters.append(
            f"[{i}:a]aresample={SAMPLE_RATE},{fade}adelay={delay_ms}|{delay_ms}[a{i}]"
        )

    mix_inputs = "".join(f"[a{i}]" for i in range(len(parts)))
    filters.append(
        f"{mix_inputs}amix=inputs={len(parts)}:duration=longest"
        f":dropout_transition=0:normalize=0[mix];"
        f"[mix]apad,atrim=0:{total_dur_s:.3f}[out]"
    )
    filter_complex = ";\n".join(filters)

    run_ffmpeg([
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-ar", str(SAMPLE_RATE),
        "-ac", str(channels),
        "-c:a", "pcm_s16le",
        str(out),
    ])


# ---------- 单段处理 ----------


def _align_one_segment(
    seg, wav_in: Path, wav_out: Path, cfg: AlignConfig, ctx: JobContext | None = None,
) -> tuple[float, bool]:
    """把单段 wav 对齐到 seg.start..seg.end 区间。返回 (最终时长, 是否截断)。"""
    target_dur = max(0.1, seg.end - seg.start)

    if not wav_in.exists() or wav_in.stat().st_size == 0:
        # wav 异常，直接写静音
        _silence_wav(wav_out, target_dur, channels=2)
        return target_dur, False

    # 先裁掉 TTS 输出的首尾静音再算时长比：TTS 经常慢起 + 尾部留白，
    # 实测 4 个字的「就是这样。」生成了 3.12s——不裁的话会被误判为
    # 超出变速能力而遭截断。只裁边缘（各留 50ms），不动句中停顿。
    trimmed = wav_out.with_suffix(".trim.wav")
    run_ffmpeg([
        "-i", str(wav_in),
        "-af",
        "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05,"
        "areverse,"
        "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05,"
        "areverse",
        "-c:a", "pcm_s16le",
        str(trimmed),
    ])
    if trimmed.exists() and trimmed.stat().st_size > 1024:
        wav_in = trimmed

    gen_dur = probe_duration(wav_in)
    if gen_dur <= 0:
        _silence_wav(wav_out, target_dur, channels=_probe_channels(wav_in))
        return target_dur, False

    # ratio 是时长比（目标/生成）：>1 表示要拉长，<1 表示要缩短。
    ratio = target_dur / gen_dur

    if cfg.max_compress_ratio <= ratio <= cfg.max_stretch_ratio:
        # 变速到目标。atempo 收的是速度倍率，是时长比的倒数——
        # 这里曾经直接把 ratio 传进去，导致该加速的段反而被拉长
        # （实测 13 段里 10 段超 200ms 容差，最差 4778ms）。
        chain = _atempo_chain(gen_dur / target_dur)
        run_ffmpeg([
            "-i", str(wav_in),
            "-filter:a", chain,
            "-ar", str(SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            str(wav_out),
        ])
        return target_dur, False
    elif gen_dur > target_dur:
        # 太长且超出变速能力：裁到 target_dur。这是有损操作——句尾被剪掉。
        # 正常情况下翻译的时长预算应该避免走到这里；走到了就大声报出来。
        if ctx is not None:
            ctx.log(
                f"[align] !! seg {seg.id} 截断: 生成 {gen_dur:.2f}s > 预算 {target_dur:.2f}s"
                f"（超出变速上限），剪掉 {gen_dur - target_dur:.2f}s 的尾部。"
                f" 文本: {(seg.translated_text or seg.text)[:30]}"
            )
        run_ffmpeg([
            "-i", str(wav_in),
            "-t", f"{target_dur:.3f}",
            "-ar", str(SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            str(wav_out),
        ])
        return target_dur, True  # 截断发生
    else:
        # 太短：补静音到 target_dur
        silence = wav_out.with_suffix(".silence.wav")
        _silence_wav(silence, target_dur - gen_dur, channels=_probe_channels(wav_in))
        run_ffmpeg([
            "-i", str(wav_in),
            "-i", str(silence),
            "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1[out]",
            "-map", "[out]",
            "-ar", str(SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            str(wav_out),
        ])
        silence.unlink(missing_ok=True)
        return target_dur, False


# ---------- 入口 ----------


def run_align(wavs: list[Path], segs: Segments, ctx: JobContext) -> Path:
    n = len(segs.segments)
    if n != len(wavs):
        raise ValueError(f"wavs 数 ({len(wavs)}) 和 segments 数 ({n}) 不匹配")

    require_ffmpeg()
    cfg = ctx.config.align

    align_dir = ctx.paths.job_dir / "_aligned"
    align_dir.mkdir(exist_ok=True)

    total_dur = segs.total_duration() + cfg.silence_pad_ms / 1000.0

    # 1. 每段：变速或裁剪到 target_dur
    aligned_wavs: list[Path] = []
    truncated: list[int] = []
    for seg, wav in zip(segs.segments, wavs):
        out = align_dir / f"seg_{seg.id:04d}.wav"
        _, was_cut = _align_one_segment(seg, wav, out, cfg, ctx)
        if was_cut:
            truncated.append(seg.id)
        out.with_suffix(".trim.wav").unlink(missing_ok=True)
        aligned_wavs.append(out)

    # 截断真相只有 align 知道（它做的决策），写成 report 供回归脚本消费，
    # 不让回归脚本用原始 TTS wav 重算——那会把裁静音后能塞进的段误判为截断。
    import json as _json
    (ctx.paths.job_dir / "align_report.json").write_text(
        _json.dumps({"truncated": truncated, "total": len(segs.segments)},
                    ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. 按 seg.start 时间戳 amix 拼起来，截断到 total_dur
    channels = _probe_channels(aligned_wavs[0]) if aligned_wavs else 1
    _mix_at_timestamps(aligned_wavs, segs, ctx.paths.aligned_audio, total_dur,
                       cfg=cfg, channels=channels)

    # 3. SRT 字幕
    _write_srt(segs, ctx.paths.subtitle_srt)

    ctx.log(f"[align] 总时长 {total_dur:.2f}s，{n} 段")
    return ctx.paths.aligned_audio


# ---------- dry-run ----------


def dry_run_align(wavs: list[Path], segs: Segments, ctx: JobContext) -> Path:
    """Dry-run：复用 run_align 但跳过变速（直接保留 wav）。"""
    # 用一个更宽容的 config
    from dataclasses import replace
    from video_dub.config import AlignConfig
    cfg_relaxed = AlignConfig(
        method=ctx.config.align.method,
        tolerance_ms=ctx.config.align.tolerance_ms,
        max_stretch_ratio=99.0,  # 不变速
        max_compress_ratio=0.01,
        silence_pad_ms=ctx.config.align.silence_pad_ms,
    )
    saved = ctx.config.align
    ctx.config.align = cfg_relaxed
    try:
        return run_align(wavs, segs, ctx)
    finally:
        ctx.config.align = saved