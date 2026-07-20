"""验证 voice_clone 长 segment 窗口搜索修复效果。"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from video_dub.types import Segment, Segments
from video_dub.voice_clone.extractor import (
    extract_speaker_references,
    _detect_voice_activity,
    _pick_best_voice_window,
    _read_mono_wav,
)
from video_dub.pipeline.orchestrator import JobContext
from video_dub.config import load_config
from video_dub.types import JobPaths


class _MockCtx:
    def __init__(self, job_dir: Path):
        self.paths = JobPaths.create(job_dir, job_dir / "dummy.mp4")
        self.config = load_config()
        self.dry_run = False
        self.resume = False
        self.on_progress = None
        self.on_log = print

    def log(self, msg: str) -> None:
        print(msg)

    def progress(self, step: str, pct: float) -> None:
        pass

    def marker_path(self, name: str) -> Path:
        return self.paths.job_dir / f".done.{name}"

    def step_done(self, name: str) -> Path:
        p = self.marker_path(name)
        p.write_text("done", encoding="utf-8")
        return p


def main(job_dir: Path) -> None:
    source_audio = job_dir / "01_source.wav"
    segs_path = job_dir / "02_segments_raw.json"
    if not source_audio.exists() or not segs_path.exists():
        print("缺 source_audio 或 segments")
        return

    segs_data = json.loads(segs_path.read_text(encoding="utf-8"))
    segs = Segments(**segs_data)

    # 先演示 _find_best_window 对最长 segment 的效果
    samples, sr = _read_mono_wav(source_audio)
    print(f"音频: {len(samples)/sr:.1f}s, sr={sr}")

    for spk in ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]:
        spk_segs = [s for s in segs.segments if s.speaker == spk]
        if not spk_segs:
            continue
        longest = max(spk_segs, key=lambda s: s.end - s.start)
        dur = longest.end - longest.start
        regions = _detect_voice_activity(samples, sr, longest.start, longest.end)
        picked = _pick_best_voice_window(regions)
        print(f"{spk} 最长段 seg {longest.id}: {dur:.1f}s -> {len(regions)} 个 VAD 语音段")
        for a, b in regions[:5]:
            print(f"    [{a:.1f}-{b:.1f}] dur={b-a:.1f}s")
        if picked:
            print(f"    -> 选中 [{picked[0]:.1f}-{picked[1]:.1f}]")
        else:
            print(f"    -> 无可用窗口")

    # 跑完整提取
    print("\n=== 完整提取 ===")
    ctx = _MockCtx(job_dir)
    out_dir = job_dir / "voice_refs_fixed"
    result = extract_speaker_references(source_audio, segs, out_dir, ctx)
    for spk, (path, text, status) in result.items():
        print(f"{spk}: {status} | {path.name} | text={text[:40]}...")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
