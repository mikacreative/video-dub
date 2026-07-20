"""人声/伴奏分离：调 ComfyUI 的 MelBandRoFormer 节点。

目的：配音替换的应该只是人声。原音轨里的 BGM / 环境声（instruments stem）
留下来铺底，否则说话间隙全是死寂，成品一耳朵假。

图很小（4 个节点），直接内联构造，不走 workflow 文件：
VHS_LoadAudio -> MelBandRoFormerModelLoader -> MelBandRoFormerSampler
                                                  outputs[0]=vocals（丢弃）
                                                  outputs[1]=instruments -> SaveAudioWithPath

注意 MelBandRoFormer 是音乐人声分离模型，对"街头环境声"这类非音乐背景
效果需实测，但比整轨丢弃强。
"""

from __future__ import annotations

import shutil
from pathlib import Path

from video_dub.pipeline.orchestrator import JobContext
from video_dub.tts.comfyui_client import ComfyUIClient, ComfyUIError, submit_and_wait

SEP_SUBFOLDER = "separated"


def _build_graph(src_audio: Path, out_dir: Path, model_name: str) -> dict:
    return {
        "1": {"class_type": "VHS_LoadAudio",
              "inputs": {"audio_file": str(src_audio)}},
        "2": {"class_type": "MelBandRoFormerModelLoader",
              "inputs": {"model_name": model_name}},
        "3": {"class_type": "MelBandRoFormerSampler",
              "inputs": {"model": ["2", 0], "audio": ["1", 0]}},
        "4": {"class_type": "SaveAudioWithPath",
              "inputs": {
                  "audio": ["3", 1],  # [0]=vocals, [1]=instruments
                  "folder_path": str(out_dir),
                  "subfolder_name": SEP_SUBFOLDER,
                  "filename": "bgm",
                  "suffix": "",
                  "sample_rate": "48000",  # 兜底值，实际随音频数据
                  "bit_depth": "24-bit PCM",  # 该节点只收 24-bit PCM / 32-bit float
                  "overwrite": True,
                  "normalize_clipping": False,  # BGM 保持原电平，不做归一
              }},
    }


def run_separate(ctx: JobContext) -> Path:
    """分离伴奏，落到 paths.bgm_audio。失败直接抛错（可用 separate.enabled 关闭整步）。"""
    cfg = ctx.config.separate
    # 用统一后的 Binaural 工作轨做分离，保证 VR/空间音频场景下 BGM 保留空间感
    src = ctx.paths.source_audio_binaural
    if not src.exists():
        raise FileNotFoundError(f"Binaural 工作轨不存在: {src}（先跑 extract step）")

    client = ComfyUIClient(cfg.comfyui_url)
    if not client.health_check():
        raise ComfyUIError(f"ComfyUI 不可达: {cfg.comfyui_url}")

    graph = _build_graph(src, ctx.paths.job_dir, cfg.model_name)
    result = submit_and_wait(client, graph, timeout=cfg.timeout_s)
    if not result.success:
        raise ComfyUIError(
            f"人声分离失败: {result.error}\n"
            f"  模型 {cfg.model_name} 是否在 ComfyUI 的 models 目录里？"
        )

    produced = ctx.paths.job_dir / SEP_SUBFOLDER / "bgm.wav"
    if not produced.exists():
        raise ComfyUIError(f"分离输出未找到: {produced}")
    shutil.copyfile(produced, ctx.paths.bgm_audio)
    return ctx.paths.bgm_audio
