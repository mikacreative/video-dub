"""主流程编排。串联 ASR -> 翻译 -> TTS -> 对齐 -> mux。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from video_dub.config import AppConfig
from video_dub.types import JobPaths, Segments

logger = logging.getLogger(__name__)


@dataclass
class JobContext:
    """一次跑任务的全部上下文。"""

    paths: JobPaths
    config: AppConfig
    dry_run: bool = False
    resume: bool = True
    # 进度回调 (step_name, percent)
    on_progress: Optional[Callable[[str, float], None]] = None
    # 日志回调
    on_log: Optional[Callable[[str], None]] = None

    def log(self, msg: str) -> None:
        logger.info(msg)
        if self.on_log:
            self.on_log(msg)

    def progress(self, step: str, pct: float) -> None:
        if self.on_progress:
            self.on_progress(step, pct)

    def marker_path(self, name: str) -> Path:
        """step 完成标记。dry-run 的隔离靠独立 job 目录（见 pipeline/run.py），
        不靠这里的文件名。"""
        return self.paths.job_dir / f".done.{name}"

    def step_done(self, name: str) -> Path | None:
        """标记 step 完成（写入 marker 文件，便于 resume 判断）。"""
        marker = self.marker_path(name)
        marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        return marker


def _is_done(ctx: JobContext, name: str) -> bool:
    if not ctx.resume:
        return False
    return ctx.marker_path(name).exists()


def step_extract_audio(ctx: JobContext) -> None:
    """从视频拆音轨（16k mono wav）。"""
    name = "01_extract"
    # source_audio_full / source_audio_binaural 是后来加的产物：老 job 的 marker
    # 在但它们不在，必须重跑
    if _is_done(ctx, name) and ctx.paths.source_audio.exists() \
            and ctx.paths.source_audio_full.exists() \
            and ctx.paths.source_audio_binaural.exists():
        ctx.log(f"[skip] {name}: {ctx.paths.source_audio}")
        return

    ctx.log(f"[run ] {name}: 拆音轨 {ctx.paths.source_video}")
    ctx.progress(name, 0.1)

    if ctx.dry_run:
        # dry-run 模式：复制源视频的 wav 假设（实际 dry-run 不依赖真视频）
        ctx.paths.source_audio.parent.mkdir(parents=True, exist_ok=True)
        ctx.paths.source_audio.write_bytes(b"")  # 空文件占位
        ctx.paths.source_audio_full.write_bytes(b"")
        ctx.paths.source_audio_binaural.write_bytes(b"")
    else:
        from video_dub.asr.whisperx_runner import extract_audio
        extract_audio(ctx.paths.source_video, ctx.paths.source_audio,
                      full_path=ctx.paths.source_audio_full)

        # 空间音频预处理：探测格式并生成 Binaural 工作轨
        from video_dub.spatial.detect import probe_spatial_format
        from video_dub.spatial.decoder import ensure_binaural_working_track
        fmt = probe_spatial_format(ctx.paths.source_audio_full, ctx.config.spatial)
        ctx.log(f"[extract] 空间音频格式: {fmt}")
        ensure_binaural_working_track(
            ctx.paths.source_audio_full,
            ctx.paths.source_audio_binaural,
            fmt,
            ctx.config.spatial,
        )

    ctx.progress(name, 1.0)
    ctx.step_done(name)


def step_asr(ctx: JobContext) -> Segments:
    """ASR + 说话人聚类。"""
    name = "02_asr"
    if _is_done(ctx, name) and ctx.paths.segments_raw.exists():
        ctx.log(f"[skip] {name}: {ctx.paths.segments_raw}")
        return Segments.model_validate_json(ctx.paths.segments_raw.read_text(encoding="utf-8"))

    ctx.log(f"[run ] {name}: WhisperX 转写")
    ctx.progress(name, 0.0)

    if ctx.dry_run:
        from video_dub.asr.whisperx_runner import dry_run_asr
        segs = dry_run_asr(ctx)
    else:
        from video_dub.asr.whisperx_runner import run_asr
        segs = run_asr(ctx)

    ctx.paths.segments_raw.write_text(segs.model_dump_json(indent=2), encoding="utf-8")
    ctx.progress(name, 1.0)
    ctx.step_done(name)
    ctx.log(f"[done] {name}: {len(segs.segments)} 段")
    return segs


def step_translate(ctx: JobContext, segs: Segments) -> Segments:
    name = "03_translate"
    if _is_done(ctx, name) and ctx.paths.segments_translated.exists():
        ctx.log(f"[skip] {name}: {ctx.paths.segments_translated}")
        return Segments.model_validate_json(ctx.paths.segments_translated.read_text(encoding="utf-8"))

    ctx.log(f"[run ] {name}: 翻译 {ctx.config.translate.target_lang}")
    ctx.progress(name, 0.0)

    if ctx.dry_run:
        from video_dub.translate.runner import dry_run_translate
        out = dry_run_translate(segs, ctx.config.translate)
    else:
        from video_dub.translate.runner import run_translate
        out = run_translate(segs, ctx.config.translate)

    ctx.paths.segments_translated.write_text(out.model_dump_json(indent=2), encoding="utf-8")
    ctx.progress(name, 1.0)
    ctx.step_done(name)
    ctx.log(f"[done] {name}: {len(out.segments)} 段已翻译")
    return out


def step_tts(ctx: JobContext, segs: Segments) -> list[Path]:
    """逐句 TTS。每句一个 wav，落到 tts_dir。"""
    name = "04_tts"
    if _is_done(ctx, name):
        ctx.log(f"[skip] {name}: marker 存在")
        # 真跑的 wav 落在 tts_dir/candidates/（SaveAudioWithPath 的 subfolder），
        # dry-run 的直接落 tts_dir，所以递归找。按 seg id 排序，不靠字典序。
        wavs = sorted(ctx.paths.tts_dir.rglob("seg_*.wav"), key=lambda p: p.stem)
        if len(wavs) != len(segs.segments):
            raise RuntimeError(
                f"{name} marker 存在但 wav 数对不上（找到 {len(wavs)}，需要 "
                f"{len(segs.segments)}）: {ctx.paths.tts_dir}\n"
                f"  用 --no-resume 重跑这一步。"
            )
        ctx.progress(name, 1.0)
        return wavs

    ctx.log(f"[run ] {name}: TTS {len(segs.segments)} 句")
    ctx.progress(name, 0.0)

    if ctx.dry_run:
        from video_dub.tts.runner import dry_run_tts
        wavs = dry_run_tts(segs, ctx)
    else:
        from video_dub.tts.runner import run_tts
        wavs = run_tts(segs, ctx)

    ctx.progress(name, 1.0)
    ctx.step_done(name)
    ctx.log(f"[done] {name}: 生成 {len(wavs)} 个 wav")
    return wavs


def step_localize(ctx: JobContext, segs: Segments) -> dict[int, tuple[float, float]]:
    """为每个 ASR 段估计说话人方位，写 spatial_report.json。

    返回 {seg_id: (azimuth_deg, confidence)}。
    """
    name = "02b_localize"
    if _is_done(ctx, name) and ctx.paths.spatial_report.exists():
        ctx.log(f"[skip] {name}: {ctx.paths.spatial_report}")
        import json
        data = json.loads(ctx.paths.spatial_report.read_text(encoding="utf-8"))
        return {d["seg_id"]: (d["azimuth_deg"], d["confidence"]) for d in data}

    ctx.log(f"[run ] {name}: 说话人方位估计")
    ctx.progress(name, 0.0)

    if ctx.dry_run:
        # dry-run：全部居中，也写 report 供 resume 判断
        locations = {s.id: (0.0, 1.0) for s in segs.segments}
        import json
        ctx.paths.spatial_report.write_text(
            json.dumps(
                [{"seg_id": s.id, "azimuth_deg": 0.0, "confidence": 1.0,
                  "itd_samples": 0.0, "ild_db": 0.0} for s in segs.segments],
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
    else:
        from video_dub.spatial.localizer import estimate_speaker_locations, write_spatial_report
        locs = estimate_speaker_locations(
            ctx.paths.source_audio_binaural, segs, ctx.config.spatial,
        )
        write_spatial_report(locs, ctx.paths.spatial_report)
        locations = {loc.seg_id: (loc.azimuth_deg, loc.confidence) for loc in locs}

    ctx.progress(name, 1.0)
    ctx.step_done(name)
    ctx.log(f"[done] {name}: {len(locations)} 段已定位")
    return locations


def step_spatialize(
    ctx: JobContext,
    segs: Segments,
    wavs: list[Path],
    locations: dict[int, tuple[float, float]],
) -> list[Path]:
    """把 TTS 单声道 wav 按估计方位渲染为 Binaural 立体声。

    返回新的 binaural wav 路径列表（按 seg id 排序）。
    """
    name = "04b_spatialize"
    out_dir = ctx.paths.job_dir / "04_spatialized"

    if _is_done(ctx, name):
        ctx.log(f"[skip] {name}: marker 存在")
        wavs_out = sorted(out_dir.rglob("seg_*.wav"), key=lambda p: p.stem)
        if len(wavs_out) != len(segs.segments):
            raise RuntimeError(
                f"{name} marker 存在但 wav 数对不上（找到 {len(wavs_out)}，需要 "
                f"{len(segs.segments)}）: {out_dir}\n  用 --no-resume 重跑这一步。"
            )
        return wavs_out

    ctx.log(f"[run ] {name}: TTS 空间化 {len(wavs)} 句")
    ctx.progress(name, 0.0)

    if ctx.dry_run:
        # dry-run：生成双声道占位，让 align/mux 也走立体声路径
        import wave as wavemod
        out_dir.mkdir(parents=True, exist_ok=True)
        wavs_out: list[Path] = []
        for p in wavs:
            dst = out_dir / p.name
            dur = 0.5
            if p.exists():
                from video_dub.utils import probe_duration
                try:
                    dur = max(0.1, probe_duration(p))
                except Exception:
                    pass
            n = max(1, int(dur * 48000))
            with wavemod.open(str(dst), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(b"\x00\x00" * n * 2)
            wavs_out.append(dst)
    else:
        from video_dub.spatial.panner import batch_spatialize
        wavs_out = batch_spatialize(
            wavs, locations, out_dir,
            default_azimuth=0.0,
            min_confidence=ctx.config.spatial.min_confidence,
        )

    ctx.progress(name, 1.0)
    ctx.step_done(name)
    ctx.log(f"[done] {name}: {len(wavs_out)} 个 binaural wav")
    return wavs_out


def step_align(ctx: JobContext, segs: Segments, wavs: list[Path]) -> Path:
    """时长对齐 + silence padding + 拼成一轨 + 生成 srt。"""
    name = "05_align"
    if _is_done(ctx, name) and ctx.paths.aligned_audio.exists():
        ctx.log(f"[skip] {name}: {ctx.paths.aligned_audio}")
        return ctx.paths.aligned_audio

    ctx.log(f"[run ] {name}: 对齐 + 拼接")
    ctx.progress(name, 0.0)

    if ctx.dry_run:
        from video_dub.align.runner import dry_run_align
        dry_run_align(wavs, segs, ctx)
    else:
        from video_dub.align.runner import run_align
        run_align(wavs, segs, ctx)

    ctx.progress(name, 1.0)
    ctx.step_done(name)
    ctx.log(f"[done] {name}: {ctx.paths.aligned_audio}")
    return ctx.paths.aligned_audio


def step_qa(ctx: JobContext, segs: Segments, wavs: list[Path]) -> None:
    """反向转写 QA。可选、警告不阻断，写 qa_report.json。"""
    name = "04b_qa"
    if not ctx.config.qa.enabled or ctx.dry_run:
        return
    if _is_done(ctx, name) and (ctx.paths.job_dir / "qa_report.json").exists():
        ctx.log(f"[skip] {name}: qa_report.json 已存在")
        return
    ctx.log(f"[run ] {name}: 反向转写校验 {len(wavs)} 段")
    from video_dub.qa.runner import run_qa
    run_qa(segs, wavs, ctx)
    ctx.step_done(name)


def step_separate(ctx: JobContext) -> tuple[Path, Path] | None:
    """人声/伴奏分离，产出 05_vocals.wav 和 05_bgm.wav。禁用或 dry-run 时返回 None。

    返回 (vocals_path, bgm_path)。人声 stem 供语音克隆参考音提取使用。
    """
    name = "05_separate"
    if not ctx.config.separate.enabled:
        ctx.log(f"[skip] {name}: separate.enabled=false（整轨替换，无 BGM）")
        return None
    if ctx.dry_run:
        ctx.log(f"[skip] {name}: dry-run")
        return None
    if _is_done(ctx, name) and ctx.paths.bgm_audio.exists() and ctx.paths.vocals_audio.exists():
        ctx.log(f"[skip] {name}: {ctx.paths.bgm_audio}, {ctx.paths.vocals_audio}")
        return ctx.paths.vocals_audio, ctx.paths.bgm_audio

    ctx.log(f"[run ] {name}: 人声/伴奏分离（MelBandRoFormer）")
    ctx.progress(name, 0.0)
    from video_dub.separate.runner import run_separate
    vocals, bgm = run_separate(ctx)
    ctx.progress(name, 1.0)
    ctx.step_done(name)
    ctx.log(f"[done] {name}: vocals={vocals}, bgm={bgm}")
    return vocals, bgm


def step_mux(ctx: JobContext) -> Path:
    name = "06_mux"
    if _is_done(ctx, name) and ctx.paths.output_video.exists():
        ctx.log(f"[skip] {name}: {ctx.paths.output_video}")
        return ctx.paths.output_video

    ctx.log(f"[run ] {name}: ffmpeg remux")
    ctx.progress(name, 0.0)

    if ctx.dry_run:
        # dry-run：写一个空 mp4 占位
        ctx.paths.output_video.write_bytes(b"")
    else:
        from video_dub.mux.runner import run_mux
        run_mux(ctx)

    ctx.progress(name, 1.0)
    ctx.step_done(name)
    ctx.log(f"[done] {name}: {ctx.paths.output_video}")
    return ctx.paths.output_video


def run_job(ctx: JobContext) -> Path:
    """跑完整流程，返回输出视频路径。"""
    ctx.paths.ensure_dirs()

    step_extract_audio(ctx)
    segs_raw = step_asr(ctx)

    # CLI 自动流程：ASR 后自动从原声提取参考音并注入 speakers，让 TTS 能做
    # 原声克隆。GUI 走 run_job_from_asr()，会自己弹窗选择音色，这里不重复注入。
    if not ctx.dry_run and ctx.config.voice_clone.enabled:
        source_for_clone = ctx.paths.source_audio

        if ctx.config.voice_clone.use_separated_vocals and ctx.config.separate.enabled:
            ctx.log("[pipeline] 先做人声分离，用纯净人声提取参考音")
            sep_result = step_separate(ctx)
            if sep_result is not None:
                vocals_path, _ = sep_result
                source_for_clone = vocals_path
                ctx.log(f"[pipeline] 使用分离后的人声提取参考音: {vocals_path}")

        from video_dub.voice_clone.runner import build_original_voice_mapping
        refs_dir = ctx.paths.job_dir / "voice_refs"
        original_refs = build_original_voice_mapping(
            source_for_clone, segs_raw, refs_dir, ctx,
        )
        for spk, pack in original_refs.items():
            ctx.config.tts.speakers.setdefault(spk, pack)
        if original_refs:
            ctx.log("[pipeline] 自动启用原声克隆: " + ", ".join(original_refs.keys()))
        else:
            ctx.log("[pipeline] 未找到可用的参考音，使用默认音色")

    return run_job_from_asr(ctx, segs_raw)

def run_job_from_asr(ctx: JobContext, segs_raw: Segments) -> Path:
    """从 ASR 结果继续跑剩余流程，返回输出视频路径。

    GUI 的音色分配面板需要在 ASR 后、TTS 前插入交互，因此把后半段拆出来。
    """
    ctx.paths.ensure_dirs()

    segs_translated = step_translate(ctx, segs_raw)
    locations = step_localize(ctx, segs_raw)
    wavs = step_tts(ctx, segs_translated)
    step_qa(ctx, segs_translated, wavs)
    wavs_binaural = step_spatialize(ctx, segs_translated, wavs, locations)
    step_align(ctx, segs_translated, wavs_binaural)
    if not ctx.paths.bgm_audio.exists():
        step_separate(ctx)
    else:
        ctx.log("[skip] 05_separate: 已在语音克隆阶段完成")
    out = step_mux(ctx)

    ctx.log(f"=== 完成: {out}")
    return out