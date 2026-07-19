"""回归验收：对已完成的 job 目录断言成品质量指标。

用法：
    # 先端到端跑出成品
    uv run python -m video_dub.pipeline.run --input inputs/ja_interview_44s.mp4 -t zh -s ja
    # 再验收（传 job 目录）
    uv run python scripts/regression.py outputs/<job-id>

断言的都是这几轮踩坑换来的硬指标：0 截断、时值 < 200ms、
背景不死寂、响度达标、片长吻合。任一不达标退出码非 0。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from video_dub.utils import probe_duration

MAX_ALIGN_ERR_MS = 200.0
LOUDNESS_TARGET = -16.0
LOUDNESS_TOL = 2.0


def _mean_volume(path: Path, af: str) -> float:
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-filter_complex", af, "-f", "null", "-"],
        capture_output=True, text=True)
    for line in out.stderr.splitlines():
        if "mean_volume:" in line:
            return float(line.split("mean_volume:")[1].strip().split()[0])
    return float("-inf")


def _silence_segments(path: Path, thresh_db: int = 60) -> int:
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-map", "0:a:0",
         "-af", f"silencedetect=noise=-{thresh_db}dB:d=0.3", "-f", "null", "-"],
        capture_output=True, text=True)
    return out.stderr.count("silence_start")


def _integrated_loudness(path: Path) -> float:
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-map", "0:a:0",
         "-af", "loudnorm=print_format=summary", "-f", "null", "-"],
        capture_output=True, text=True)
    for line in out.stderr.splitlines():
        if "Input Integrated:" in line:
            return float(line.split("Input Integrated:")[1].strip().split()[0])
    return 0.0


def check(job_dir: Path) -> list[str]:
    """返回失败信息列表，空列表表示全过。"""
    fails: list[str] = []
    out_mp4 = job_dir / "out.mp4"
    trans = job_dir / "03_translated.json"
    if not out_mp4.exists() or not trans.exists():
        return [f"job 目录不完整: {job_dir}"]

    segs = json.loads(trans.read_text(encoding="utf-8"))["segments"]

    # 1. 截断：读 align 写的 report（它是唯一知道截断真相的地方——
    #    截断决策在 align 里做，且它会先裁 TTS 首尾静音再判，回归脚本
    #    用原始 wav 重算会把"裁静音后能塞进"的段误判为截断）。
    ar = job_dir / "align_report.json"
    if ar.exists():
        cut = len(json.loads(ar.read_text(encoding="utf-8")).get("truncated", []))
        if cut:
            fails.append(f"{cut} 段被截断（应为 0）")

    # 2. 时值对齐误差
    worst_err = 0.0
    for s in segs:
        al = job_dir / "_aligned" / f"seg_{s['id']:04d}.wav"
        if al.exists():
            worst_err = max(worst_err, abs(probe_duration(al) - (s["end"] - s["start"])) * 1000)
    if worst_err > MAX_ALIGN_ERR_MS:
        fails.append(f"时值误差 {worst_err:.0f}ms > {MAX_ALIGN_ERR_MS}ms")

    # 2. 背景不死寂（有 BGM 分离时）
    if (job_dir / "05_bgm.wav").exists():
        n = _silence_segments(out_mp4)
        if n > 0:
            fails.append(f"成品有 {n} 段死寂（背景应连续）")

    # 3. 响度
    lufs = _integrated_loudness(out_mp4)
    if abs(lufs - LOUDNESS_TARGET) > LOUDNESS_TOL:
        fails.append(f"响度 {lufs:.1f} LUFS 偏离目标 {LOUDNESS_TARGET}±{LOUDNESS_TOL}")

    # 4. 片长吻合（音频不超过视频）
    vdur = probe_duration(out_mp4)
    last_end = max((s["end"] for s in segs), default=0)
    if last_end > vdur + 0.5:
        fails.append(f"字幕末端 {last_end:.1f}s 超出片长 {vdur:.1f}s")

    return fails


def main(argv: list[str]) -> int:
    if not argv:
        print("用法: python scripts/regression.py <job_dir> [<job_dir> ...]")
        return 2
    all_ok = True
    for arg in argv:
        job = Path(arg)
        fails = check(job)
        if fails:
            all_ok = False
            print(f"[FAIL] {job}")
            for f in fails:
                print(f"       - {f}")
        else:
            print(f"[PASS] {job}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
