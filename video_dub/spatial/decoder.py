"""Ambisonics → Binaural 解码器。

MVP 采用简化的一阶 Ambisonics（FOA / AmbiX）→ 虚拟扬声器 → 双耳渲染。
AmbiX 声道顺序：W(全向), Y(左右), Z(上下), X(前后)。

简化说明：不做完整 HRTF 卷积，用 ±30° 虚拟扬声器矩阵 + 基础增益/延迟差，
足以让 VR 配音视频保留「说话人在左/右/前方」的可感知方位。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from video_dub.config import SpatialConfig
from video_dub.utils import require_ffmpeg


# FOA → 立体声虚拟扬声器解码矩阵（±30° 张角）
# 左耳 = 0.707*W - 0.500*Y + 0.500*X
# 右耳 = 0.707*W + 0.500*Y + 0.500*X
# Z（上下）在水平面解码中忽略
FOA_TO_BINAURAL_MATRIX = {
    "left": {"W": 0.7071, "Y": -0.5, "Z": 0.0, "X": 0.5},
    "right": {"W": 0.7071, "Y": 0.5, "Z": 0.0, "X": 0.5},
}


def decode_ambisonics_to_binaural(
    src: Path,
    dst: Path,
    cfg: SpatialConfig,
) -> None:
    """把 4 声道 AmbiX 音轨解码为 Binaural 立体声。

    用 ffmpeg 的 pan 滤镜实现矩阵解码，避免引入额外二进制依赖。
    """
    require_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)

    m = FOA_TO_BINAURAL_MATRIX
    # AmbiX 声道顺序：c0=W, c1=Y, c2=Z, c3=X
    left = (
        f"{m['left']['W']:.4f}*c0"
        f"{'+' if m['left']['Y'] >= 0 else '-'}{abs(m['left']['Y']):.4f}*c1"
        f"{'+' if m['left']['Z'] >= 0 else '-'}{abs(m['left']['Z']):.4f}*c2"
        f"{'+' if m['left']['X'] >= 0 else '-'}{abs(m['left']['X']):.4f}*c3"
    )
    right = (
        f"{m['right']['W']:.4f}*c0"
        f"{'+' if m['right']['Y'] >= 0 else '-'}{abs(m['right']['Y']):.4f}*c1"
        f"{'+' if m['right']['Z'] >= 0 else '-'}{abs(m['right']['Z']):.4f}*c2"
        f"{'+' if m['right']['X'] >= 0 else '-'}{abs(m['right']['X']):.4f}*c3"
    )
    pan = f"pan=stereo|c0={left}|c1={right}"

    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src),
            "-af", pan,
            "-ar", "48000",
            "-ac", "2",
            "-c:a", "pcm_s16le",
            str(dst),
        ],
        check=True, capture_output=True, text=True,
    )


def ensure_binaural_working_track(
    source_audio_full: Path,
    binaural_path: Path,
    spatial_format: str,
    cfg: SpatialConfig,
) -> Path:
    """确保存在 Binaural 工作轨。

    - ambisonics：解码为 Binaural。
    - binaural / stereo：若已是 2 声道 48k 则直接复制；否则转成立体声。
    """
    binaural_path.parent.mkdir(parents=True, exist_ok=True)

    if spatial_format == "ambisonics":
        decode_ambisonics_to_binaural(source_audio_full, binaural_path, cfg)
        return binaural_path

    # 非 ambisonics：统一转成 48k 立体声，供后续 separate / mux 使用
    require_ffmpeg()
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source_audio_full),
            "-ar", "48000",
            "-ac", "2",
            "-c:a", "pcm_s16le",
            str(binaural_path),
        ],
        check=True, capture_output=True, text=True,
    )
    return binaural_path
