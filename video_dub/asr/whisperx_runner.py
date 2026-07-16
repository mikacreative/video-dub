"""ASR：用 faster-whisper 直接转写。

为什么不用 whisperx 完整链路：
- whisperx 3.3.1 的 VAD 依赖 speechbrain + pyannote.audio 3.x，speechbrain
  lazy import k2_fsa 失败，pyannote.audio 3.x 跟模型训练时用的 0.0.1 不兼容
- whisperx 3.4+ 才支持 vad_method="silero"
- 既然 hf-mirror redirect + huggingface_hub 1.23.0 也有问题，跳过对齐模型是务实选择

本模块只做：转写 + 说话人聚类（可选）。
不做：forced alignment（需要 wav2vec2，受 hf-mirror redirect 限制）

VAD：用 faster-whisper 自带的 Silero（cfg.vad_filter，默认开）。这跟上面说的
whisperx VAD 是两回事——Silero 权重随包分发，不碰 speechbrain / pyannote。
关掉它 Whisper 会在片尾静音上编内容：实测 83.41s 的片子会多出一句
82.48→112.46 的 "Thanks for watching!"，原片根本没这句。

说话人聚类：调 pyannote.audio 3.x（用户提供了 HF_TOKEN 时启用）。
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

from video_dub.config import ASRConfig
from video_dub.pipeline.orchestrator import JobContext
from video_dub.types import Segment, Segments
from video_dub.utils import probe_duration, require_ffmpeg, run_ffmpeg


def extract_audio(video_path: Path, audio_path: Path) -> None:
    """从视频抽 16k mono wav（ASR 友好格式）。"""
    require_ffmpeg()
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg([
        "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(audio_path),
    ])


def clamp_to_media(segs: list[Segment], media_dur: float, ctx: JobContext) -> list[Segment]:
    """把段落裁进媒体时长内。

    Whisper 会在片尾静音上产生幻觉，并给出跑飞的时间戳：实测 83.41s 的片子
    尾部多出一句 82.48→112.46 的 "Thanks for watching!"。不裁的话 align 会把
    音轨补到 112s，mux 的 -shortest 再砍掉 29s 配音，字幕也会长出视频一大截。
    """
    out: list[Segment] = []
    for s in segs:
        if s.start >= media_dur:
            ctx.log(f"[asr] 丢弃越界段 {s.id}（start {s.start:.2f}s >= 媒体 {media_dur:.2f}s）: {s.text[:40]}")
            continue
        if s.end > media_dur:
            ctx.log(f"[asr] 裁剪越界段 {s.id}（end {s.end:.2f}s -> {media_dur:.2f}s）: {s.text[:40]}")
            s.end = media_dur
        if s.end - s.start < 0.05:
            ctx.log(f"[asr] 丢弃过短段 {s.id}: {s.text[:40]}")
            continue
        s.id = len(out)  # 重新编号，保持连续
        out.append(s)
    return out


def run_asr(ctx: JobContext) -> Segments:
    cfg = ctx.config.asr
    audio_path = ctx.paths.source_audio
    if not audio_path.exists():
        raise FileNotFoundError(f"音轨不存在: {audio_path}（先跑 extract step）")

    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise RuntimeError(
            f"faster-whisper 未装。先跑 `uv sync --extra runtime`\n  原始错误: {e}"
        ) from e

    # 设备
    device = cfg.device
    compute_type = "float16" if device == "cuda" else "int8"
    if device == "cuda":
        try:
            import torch
            if not torch.cuda.is_available():
                ctx.log("[asr] CUDA 不可用，降级到 CPU")
                device = "cpu"
                compute_type = "int8"
        except ImportError:
            device = "cpu"
            compute_type = "int8"

    ctx.log(f"[asr] device={device}, model={cfg.model}, compute={compute_type}")
    ctx.progress("02_asr", 0.1)

    model = WhisperModel(
        cfg.model, device=device, compute_type=compute_type,
        download_root=None,  # 用本地路径，不下
    )
    ctx.progress("02_asr", 0.4)

    ctx.log("[asr] 转写中...")
    language = None if cfg.language == "auto" else cfg.language
    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=5,
        vad_filter=cfg.vad_filter,
        condition_on_previous_text=False,
    )

    segs_out: list[Segment] = []
    for seg in segments_iter:
        segs_out.append(Segment(
            id=len(segs_out),
            start=float(seg.start),
            end=float(seg.end),
            text=str(seg.text).strip(),
            speaker=None,  # 聚类后填
        ))
    ctx.progress("02_asr", 0.7)

    ctx.log(f"[asr] 检测语言: {info.language} (prob={info.language_probability:.2f})")

    # 时间戳不允许超出媒体本身
    media_dur = probe_duration(audio_path)
    segs_out = clamp_to_media(segs_out, media_dur, ctx)
    if not segs_out:
        raise RuntimeError(f"ASR 没有得到任何有效段落: {audio_path}")

    # 说话人聚类（可选）
    if cfg.diarize:
        segs_out = _diarize(segs_out, audio_path, ctx)

    ctx.progress("02_asr", 1.0)
    return Segments(language=info.language, segments=segs_out)


def _diarize(segs: list[Segment], audio_path: Path, ctx: JobContext) -> list[Segment]:
    """用 pyannote.audio 3.x 跑说话人聚类，把标签填回 segments。"""
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        ctx.log("[asr] HF_TOKEN 未设，跳过说话人聚类（所有 speaker=None）")
        return segs

    try:
        from pyannote.audio import Pipeline
        import torch
    except ImportError as e:
        ctx.log(f"[asr] pyannote.audio 未装: {e}，跳过聚类")
        return segs

    try:
        ctx.log("[asr] 加载 pyannote diarization pipeline...")
        dia = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
        )
        if torch.cuda.is_available():
            dia = dia.to(torch.device("cuda"))
    except Exception as e:
        ctx.log(f"[asr] 聚类 pipeline 加载失败: {e}，跳过")
        return segs

    try:
        ctx.log("[asr] 跑说话人聚类...")
        diar = dia(str(audio_path))
    except Exception as e:
        ctx.log(f"[asr] 聚类失败: {e}")
        return segs

    # 把 diarize label 指回 segments
    # diar 是 Annotation 对象，循环每个 seg 找重叠的 speaker
    for seg in segs:
        seg_mid = (seg.start + seg.end) / 2
        matched = diar.crop(
            # pyannote 3.x 用 Segment
            __import__("pyannote.core").Segment(seg.start, seg.end),
        )
        speakers = [label for _, _, label in matched.itertracks(yield_label=True)]
        if speakers:
            seg.speaker = Counter(speakers).most_common(1)[0][0]
        # else: speaker 保持 None

    return segs


# ---------- dry-run ----------


def dry_run_asr(ctx: JobContext) -> Segments:
    return Segments(
        language="en",
        segments=[
            Segment(id=0, start=0.0, end=2.5, text="Hello world.", speaker="SPEAKER_00"),
            Segment(id=1, start=2.8, end=5.2, text="This is a test.", speaker="SPEAKER_00"),
            Segment(id=2, start=5.5, end=8.0, text="Goodbye.", speaker="SPEAKER_00"),
        ],
    )