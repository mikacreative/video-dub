"""原声克隆主入口：为每个说话人生成 VoicePack 映射。

用法：ASR 完成后调用 build_original_voice_mapping()，把结果写回
ctx.config.tts.speakers 即可。
"""

from __future__ import annotations

from pathlib import Path

from video_dub.config import VoicePack
from video_dub.pipeline.orchestrator import JobContext
from video_dub.types import Segments
from video_dub.voice_clone.extractor import extract_speaker_references


def build_original_voice_mapping(
    source_audio: Path,
    segs: Segments,
    job_dir: Path,
    ctx: JobContext,
) -> dict[str, VoicePack]:
    """为每个说话人生成原声参考音 VoicePack。

    返回 {speaker: VoicePack}。提取失败的说话人不会出现在映射里，
    TTS 会按性别/默认音色回落。
    """
    refs_dir = job_dir / "voice_refs"
    references = extract_speaker_references(source_audio, segs, refs_dir, ctx)

    mapping: dict[str, VoicePack] = {}
    for spk, (ref_path, ref_text, status) in references.items():
        if status == "可用" and ref_path.exists() and ref_text:
            mapping[spk] = VoicePack(ref_audio=str(ref_path), ref_text=ref_text)
    return mapping
