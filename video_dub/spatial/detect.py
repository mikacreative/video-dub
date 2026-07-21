"""音频空间格式探测：根据 ffprobe 的声道布局推断 spatial_format。"""

from __future__ import annotations

import json
from pathlib import Path

from video_dub.config import SpatialConfig
from video_dub.utils import require_ffprobe


def probe_spatial_format(audio_path: Path, cfg: SpatialConfig) -> str:
    """探测音频的空间格式，返回 ambisonics / binaural / stereo。

    cfg.spatial_format 为 auto 时按 ffprobe 结果推断；显式指定时直接返回。
    推断不了就回退 stereo（安全，行为与升级前一致）。
    """
    if cfg.spatial_format != "auto":
        return cfg.spatial_format

    if not audio_path.exists():
        return "stereo"

    ffprobe = require_ffprobe()
    import subprocess
    out = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=channels,channel_layout",
            "-of", "json",
            str(audio_path),
        ],
        check=True, capture_output=True, text=True,
    )
    data = json.loads(out.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        return "stereo"

    ch = int(streams[0].get("channels", 2))
    layout = str(streams[0].get("channel_layout", "")).lower()

    # 4 声道且布局包含 ambisonic/ambix/foa 关键词，或裸 4.0，按 Ambisonics 处理
    if ch == 4:
        if any(k in layout for k in ("ambisonic", "ambix", "foa", "4.0", "quad")):
            return "ambisonics"
    # 2 声道默认按 binaural 处理？不——普通立体声也是 2 声道。
    # 没有元数据能区分 binaural 和普通 stereo，所以 2 声道一律先按 stereo，
    # 用户可在配置里显式指定 binaural。
    return "stereo"
