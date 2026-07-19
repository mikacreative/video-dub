"""TTS runner：按句调 ComfyUI voice clone workflow。

策略：
1. load workflow JSON（拷贝，不修改原始文件）
2. 对每段 segments[i]：
   - 找 VHS_LoadAudio 节点 → 设 audio_file = ref_audio
   - 找 CharacterVoicesNode → 设 reference_text = ref_text
   - 找 UnifiedTTSTextNode → 设 text = seg.translated_text, seed 随机
   - 找 SaveAudioWithPath → 设 folder_path = tts_dir, filename = seg_NNNN
3. 调 ComfyUIClient 提交 + 轮询
4. 收集输出 wav 路径

节点查找用 class_type 而非硬编码 ID，适配未来 workflow 调整。
"""

from __future__ import annotations

import json
import random
import shutil
import time
import wave
from pathlib import Path
from typing import Any

from video_dub.config import TTSConfig, resolve_path
from video_dub.pipeline.orchestrator import JobContext
from video_dub.tts.comfyui_client import ComfyUIClient, ComfyUIError
from video_dub.types import Segments
from video_dub.utils import probe_max_volume_db

# 低于这个峰值就当静音。正常语音峰值在 -10 dBFS 上下，纯数字静音是 -91。
SILENCE_PEAK_DB = -60.0

# workflow 节点类型
CLASS_VHS_LOAD_AUDIO = "VHS_LoadAudio"
CLASS_CHARACTER_VOICES = "CharacterVoicesNode"
CLASS_TTS_TEXT = "UnifiedTTSTextNode"
CLASS_SAVE_AUDIO = "SaveAudioWithPath"
CLASS_TTS_ENGINE = "Qwen3TTSEngineNode"

# SaveAudioWithPath 要求 subfolder_name 非空，写到 folder_path/<subfolder>/<filename>.wav。
# 我们显式指定而不是沿用模板值，这样输出位置完全由本模块决定。
SAVE_SUBFOLDER = "candidates"


# ---------- workflow patch ----------


def _find_node(graph: dict, class_type: str) -> tuple[str | None, dict | None]:
    for nid, node in graph.items():
        if isinstance(node, dict) and node.get("class_type") == class_type:
            return nid, node
    return None, None


def patch_workflow(
    graph: dict,
    text: str,
    ref_audio: Path,
    ref_text: str,
    output_dir: Path,
    filename: str,
    seed: int | None = None,
) -> dict:
    """返回 patch 后的 graph 副本。"""
    g = json.loads(json.dumps(graph))  # 深拷贝

    _, n = _find_node(g, CLASS_VHS_LOAD_AUDIO)
    if n is not None:
        n.setdefault("inputs", {})["audio_file"] = str(ref_audio)
    else:
        raise ComfyUIError(f"workflow 缺 {CLASS_VHS_LOAD_AUDIO} 节点")

    _, n = _find_node(g, CLASS_CHARACTER_VOICES)
    if n is not None:
        n.setdefault("inputs", {})["reference_text"] = ref_text
    else:
        raise ComfyUIError(f"workflow 缺 {CLASS_CHARACTER_VOICES} 节点")

    _, n = _find_node(g, CLASS_TTS_TEXT)
    if n is not None:
        n["inputs"]["text"] = text
        if seed is not None:
            n["inputs"]["seed"] = seed
    else:
        raise ComfyUIError(f"workflow 缺 {CLASS_TTS_TEXT} 节点")

    _, n = _find_node(g, CLASS_SAVE_AUDIO)
    if n is not None:
        n["inputs"]["folder_path"] = str(output_dir)
        n["inputs"]["subfolder_name"] = SAVE_SUBFOLDER
        n["inputs"]["filename"] = filename
        # overwrite 必须为 true：为 false 时 ComfyUI 遇到同名文件会追加 _1、_2 后缀，
        # 重跑同一 job 就会留下 seg_0000.wav 和 seg_0000_1.wav，让我们取到上一次的旧音频。
        n["inputs"]["overwrite"] = True
    else:
        raise ComfyUIError(f"workflow 缺 {CLASS_SAVE_AUDIO} 节点")

    return g


# ---------- 主流程 ----------


def _resolve_workflow_path(cfg: TTSConfig) -> Path:
    return resolve_path(cfg.workflow)


def run_tts(segs: Segments, ctx: JobContext) -> list[Path]:
    cfg = ctx.config.tts
    # 音色包的存在性已在 config.load_config 里校验过，这里不再重复检查。

    wf_path = _resolve_workflow_path(cfg)
    if not wf_path.exists():
        raise FileNotFoundError(f"workflow 不存在: {wf_path}")
    workflow: dict[str, Any] = json.loads(wf_path.read_text(encoding="utf-8"))

    out_dir = ctx.paths.tts_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    client = ComfyUIClient(cfg.comfyui_url)
    if not client.health_check():
        raise ComfyUIError(
            f"ComfyUI 不可达: {cfg.comfyui_url}\n"
            f"  请先启动 ComfyUI 服务（一般会自动跑在 8188）。"
        )

    wavs: list[Path] = []
    total = len(segs.segments)
    t0 = time.time()

    # 说话人 -> 音色的实际使用情况，跑完汇报一次，便于发现聚类标签没配音色
    voice_used: dict[str, int] = {}

    for i, seg in enumerate(segs.segments):
        text = seg.translated_text or seg.text
        if not text.strip():
            ctx.log(f"[tts] 跳过空段 seg_{seg.id:04d}")
            wavs.append(_empty_wav(out_dir / f"seg_{seg.id:04d}.wav", 1.0))
            continue

        gender = segs.speaker_genders.get(seg.speaker) if seg.speaker else None
        voice = cfg.voice_for(seg.speaker, gender)
        if seg.speaker in cfg.speakers:
            tag = f"{seg.speaker}(手动)"
        elif gender == "male" and cfg.male_voice is not None:
            tag = f"{seg.speaker}(male)"
        else:
            tag = f"{seg.speaker or '无标签'}->默认"
        voice_used[tag] = voice_used.get(tag, 0) + 1

        filename = f"seg_{seg.id:04d}"
        seed = random.randint(1, 2**31 - 1)

        graph = patch_workflow(
            workflow, text=text, ref_audio=voice.resolved_audio(), ref_text=voice.ref_text,
            output_dir=out_dir, filename=filename, seed=seed,
        )

        ctx.log(f"[tts] ({i+1}/{total}) seg {seg.id} [{tag}]: {text[:30]}...")
        ctx.progress("04_tts", i / total)

        def _on_poll(elapsed: float, timeout: float) -> None:
            ctx.progress("04_tts", (i + elapsed / timeout) / total)

        from video_dub.tts.comfyui_client import submit_and_wait
        result = submit_and_wait(client, graph, timeout=cfg.timeout_s, on_progress=_on_poll)

        if not result.success:
            raise ComfyUIError(
                f"seg {seg.id} TTS 失败: {result.error}\n"
                f"  文本: {text[:80]}"
            )

        wav = _locate_output(out_dir, filename, result.output_files)
        if wav is None:
            raise ComfyUIError(
                f"seg {seg.id} 输出 wav 未找到: 期望 "
                f"{out_dir / SAVE_SUBFOLDER / (filename + '.wav')}\n"
                f"  ComfyUI 报告执行成功，但文件没落盘。检查 SaveAudioWithPath 的 folder_path 权限。"
            )
        _assert_not_silent(wav, seg.id, text)
        wavs.append(wav)

    elapsed = time.time() - t0
    detail = "，".join(f"{k}×{v}" for k, v in sorted(voice_used.items()))
    ctx.log(f"[tts] 完成 {total} 段，耗时 {elapsed:.1f}s | 音色分配: {detail}")
    return wavs


def _locate_output(out_dir: Path, filename: str, reported: list[Path]) -> Path | None:
    """定位 SaveAudioWithPath 落盘的 wav。

    不能信 history 里 reported 的路径：这个 workflow 里唯一上报 outputs 的是
    AudioPreviewer（节点 5），它给的是 ComfyUI 自己 temp 目录下的预览文件
    （形如 _temp_xxxxx_00001_.wav）；真正落盘的 SaveAudioWithPath 是 output_node
    但不在 history.outputs 里报文件名。所以以我们 patch 进去的确定路径为准。
    """
    p = out_dir / SAVE_SUBFOLDER / f"{filename}.wav"
    if p.exists():
        return p
    # 兜底：subfolder 行为若随节点版本变化，扫一下 out_dir 下同名文件
    for cand in (out_dir / f"{filename}.wav", *sorted(out_dir.rglob(f"{filename}.wav"))):
        if cand.exists():
            return cand
    return None


def _assert_not_silent(wav: Path, seg_id: int, text: str) -> None:
    """确认 TTS 真的合成出了声音。

    Qwen3-TTS 在 ref_audio 和 ref_text 对不上时，会照常返回 execution_success，
    却吐出一段纯静音（实测跑满 956s 后给 1.0s 的 -91dB）。不查就会一路静音到成片。
    """
    peak = probe_max_volume_db(wav)
    if peak < SILENCE_PEAK_DB:
        raise ComfyUIError(
            f"seg {seg_id} TTS 输出是静音（峰值 {peak:.1f} dBFS）: {wav}\n"
            f"  文本: {text[:60]}\n"
            f"  最常见原因：configs 里 tts.ref_text 不是 tts.ref_audio 的精确逐字稿。\n"
            f"  两者必须严格对应，且参考音频不宜过长或含大段静音。"
        )


def _empty_wav(path: Path, duration_s: float) -> Path:
    """生成静音 wav 占位。"""
    n = max(1, int(duration_s * 22050))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(b"\x00\x00" * n)
    return path


# ---------- dry-run ----------


def dry_run_tts(segs: Segments, ctx: JobContext) -> list[Path]:
    """Dry-run：每段生成静音 wav 占位。"""
    wavs: list[Path] = []
    for s in segs.segments:
        dur = max(0.5, s.end - s.start)
        wavs.append(_empty_wav(ctx.paths.tts_dir / f"seg_{s.id:04d}.wav", dur))
    return wavs