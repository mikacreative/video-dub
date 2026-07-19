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


def extract_audio(video_path: Path, audio_path: Path, full_path: Path | None = None) -> None:
    """从视频抽音轨。

    audio_path: 16k mono（ASR/聚类专用格式）。
    full_path:  原始采样率与声道数的完整版（供人声分离保 BGM；16k mono 那份
                喂给分离模型等于先把音质砍了再分）。
    """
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
    if full_path is not None:
        run_ffmpeg([
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le",  # 保持原始 -ar/-ac
            str(full_path),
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


def merge_segments(segs: list[Segment], max_gap_s: float, max_dur_s: float,
                   ctx: JobContext) -> list[Segment]:
    """把相邻的同说话人碎片合并成可配音的单元。

    街访类素材的 ASR 段常是 1-2 秒的半句碎片，任何译文都塞不进这种时间预算，
    逐段配音必然截断（实测 ja 样本 21 段里 16 段被截）。合并后翻译才有余地。
    """
    if not segs:
        return segs
    out: list[Segment] = [segs[0].model_copy(deep=True)]
    for seg in segs[1:]:
        cur = out[-1]
        gap = seg.start - cur.end
        same_spk = seg.speaker is not None and seg.speaker == cur.speaker
        if same_spk and gap <= max_gap_s and (seg.end - cur.start) <= max_dur_s:
            cur.end = seg.end
            cur.text = f"{cur.text} {seg.text}".strip()
        else:
            out.append(seg.model_copy(deep=True))
    for i, s in enumerate(out):
        s.id = i
    ctx.log(f"[asr] 碎片合并: {len(segs)} 段 -> {len(out)} 段")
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

    # 说话人聚类（可选）+ 按原声估性别
    genders: dict[str, str] = {}
    if cfg.diarize:
        segs_out, genders = _diarize(segs_out, audio_path, ctx)

    # 碎片合并（聚类之后做，合并要按说话人边界）
    segs_out = merge_segments(segs_out, cfg.merge_max_gap_s, cfg.merge_max_dur_s, ctx)

    ctx.progress("02_asr", 1.0)
    return Segments(language=info.language, segments=segs_out, speaker_genders=genders)


def _diarize(
    segs: list[Segment], audio_path: Path, ctx: JobContext,
) -> tuple[list[Segment], dict[str, str]]:
    """用 pyannote.audio 4.x 跑说话人聚类，把标签填回 segments。
    返回 (segments, {speaker: "male"/"female"})——性别从原声基频估出，
    供 TTS 自动选音色（此前音色映射是手写的，第一次上真素材就男女装反）。

    实现注意点（每条都是踩过的坑）：
    - token= 是 pyannote 4 的参数名；3.x 的 use_auth_token 在 hub 1.x 下直接 TypeError。
    - 音频以内存 waveform 直喂：pyannote 4 的文件解码走 torchcodec，它在
      Windows 上需要 ffmpeg 共享 DLL，经常加载失败；内存路径完全绕开。
    - 首次下载模型需要直连 huggingface.co：hub 1.x 会校验资源来源，
      hf-mirror 过不了；且需要 HF 账号接受 3 个 gated 仓库的条款
      （speaker-diarization-3.1、segmentation-3.0、speaker-diarization-community-1）。
    - pyannote 4 返回 DiarizeOutput 包装对象，Annotation 在 .speaker_diarization。
    """
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        ctx.log("[asr] HF_TOKEN 未设，跳过说话人聚类（所有 speaker=None）")
        return segs, {}

    try:
        from pyannote.audio import Pipeline
        import numpy as np
        import torch
    except ImportError as e:
        ctx.log(f"[asr] pyannote.audio 未装: {e}，跳过聚类")
        return segs, {}

    try:
        ctx.log("[asr] 加载 pyannote diarization pipeline...")
        dia = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
        if torch.cuda.is_available():
            dia = dia.to(torch.device("cuda"))
    except Exception as e:
        ctx.log(f"[asr] 聚类 pipeline 加载失败: {e}，跳过")
        ctx.log("[asr]   （首次使用需直连 huggingface.co 下载，且 HF 账号需接受 "
                "pyannote 三个 gated 仓库的条款，见 .env 注释）")
        return segs, {}

    try:
        ctx.log("[asr] 跑说话人聚类...")
        import wave as wavemod
        with wavemod.open(str(audio_path), "rb") as w:
            sr = w.getframerate()
            data = np.frombuffer(
                w.readframes(w.getnframes()), dtype="<i2"
            ).astype(np.float32) / 32768.0
        waveform = torch.from_numpy(data).unsqueeze(0)
        result = dia({"waveform": waveform, "sample_rate": sr})
        diar = getattr(result, "speaker_diarization", result)
    except Exception as e:
        ctx.log(f"[asr] 聚类失败: {e}")
        return segs, {}

    # 把 diarize 标签映射回 ASR 段：按重叠时长投票，超短碎片（backchannel）自然被压掉
    turns = [(t.start, t.end, spk) for t, _, spk in diar.itertracks(yield_label=True)]
    for seg in segs:
        votes: Counter = Counter()
        for ts, te, spk in turns:
            overlap = min(seg.end, te) - max(seg.start, ts)
            if overlap > 0:
                votes[spk] += overlap
        if votes:
            seg.speaker = votes.most_common(1)[0][0]
        # else: speaker 保持 None，TTS 会回落默认音色

    # 按说话人聚合原声帧，用基频中位数判性别（每人最多取 20s，够稳且省时）
    from video_dub.utils import estimate_f0_median
    genders: dict[str, str] = {}
    samples = data  # 上面读进内存的归一化 float 数组
    by_spk: dict[str, list] = {}
    for ts, te, spk in turns:
        clips = by_spk.setdefault(spk, [])
        if sum(len(c) for c in clips) >= sr * 20:
            continue
        clip = samples[int(ts * sr):int(te * sr)]
        if len(clip):
            clips.append(clip)
    for spk, clips in by_spk.items():
        if not clips:
            continue
        f0 = estimate_f0_median(np.concatenate(clips), sr)
        if f0 <= 0:
            continue
        genders[spk] = "male" if f0 < 150 else "female"
        ctx.log(f"[asr]   {spk}: 基频中位 {f0:.0f} Hz -> {genders[spk]}")

    n_speakers = len({s.speaker for s in segs if s.speaker})
    ctx.log(f"[asr] 聚类完成: {n_speakers} 个说话人")
    return segs, genders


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
