"""通用工具。"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path


def short_hash(text: str, length: int = 8) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:length]


def job_id_for(video_path: Path) -> str:
    """基于视频绝对路径 + mtime 生成稳定 job id。"""
    key = f"{video_path.resolve()}|{video_path.stat().st_mtime}"
    return short_hash(key)


def require_ffmpeg() -> str:
    """检查 ffmpeg 在 PATH 里。返回路径。"""
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError(
            "ffmpeg 不在 PATH 中。请先安装 ffmpeg 并加入系统 PATH。"
            "Windows: choco install ffmpeg 或 https://www.gyan.dev/ffmpeg/builds/"
        )
    return path


def require_ffprobe() -> str:
    path = shutil.which("ffprobe")
    if not path:
        raise RuntimeError("ffprobe 不在 PATH 中（ffmpeg 同源包）。")
    return path


def run_ffmpeg(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    """跑 ffmpeg，安静模式（-hide_banner -loglevel error）。"""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def probe_max_volume_db(path: Path) -> float:
    """用 ffmpeg volumedetect 拿峰值电平（dBFS）。纯静音返回 -inf。"""
    require_ffmpeg()
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
        check=False, capture_output=True, text=True,
    )
    # volumedetect 统计信息走 stderr
    for line in out.stderr.splitlines():
        if "max_volume:" in line:
            return float(line.split("max_volume:")[1].strip().split()[0])
    return float("-inf")


def probe_duration(path: Path) -> float:
    """用 ffprobe 拿时长（秒）。"""
    ffprobe = require_ffprobe()
    out = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    return float(out.stdout.strip())