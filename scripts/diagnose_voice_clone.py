"""诊断 voice_clone 参考音提取失败的原因。

用法：
    .venv/Scripts/python scripts/diagnose_voice_clone.py <job_dir>
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np

# 把项目根加入 path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from video_dub.utils import probe_max_volume_db
from video_dub.voice_clone.evaluator import evaluate_reference, _measure_silence_ratio
from video_dub.types import Segment


def analyze_wav(path: Path) -> dict:
    if not path.exists():
        return {"exists": False}
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch)[:, 0]
    rms = float(np.sqrt(np.mean(data ** 2)))
    peak = float(np.max(np.abs(data)))
    return {
        "exists": True,
        "sr": sr,
        "channels": ch,
        "duration_s": round(n / sr, 2),
        "rms": round(rms, 4),
        "peak_linear": round(peak, 4),
        "peak_db": round(20 * np.log10(peak + 1e-10), 1),
    }


def main(job_dir: Path) -> None:
    print(f"=== 诊断 job: {job_dir} ===\n")

    # 1. 音轨分析
    for name in ["01_source.wav", "01_source_full.wav", "01_source_binaural.wav"]:
        p = job_dir / name
        print(f"{name}: {analyze_wav(p)}\n")

    # 2. ASR 段
    segs_path = job_dir / "02_segments_raw.json"
    if not segs_path.exists():
        print("无 02_segments_raw.json，跳过段分析")
        return
    segs_data = json.loads(segs_path.read_text(encoding="utf-8"))
    segments = [Segment(**s) for s in segs_data.get("segments", [])]
    speakers = {}
    for s in segments:
        if s.speaker:
            speakers.setdefault(s.speaker, []).append(s)

    print(f"说话人: {list(speakers.keys())}\n")

    # 3. voice_refs 目录
    refs_dir = job_dir / "voice_refs"
    if refs_dir.exists():
        print(f"voice_refs 文件:")
        for f in sorted(refs_dir.iterdir()):
            print(f"  {f.name}: {analyze_wav(f)}")
        print()

    # 4. 重新评估每个说话人的候选片段
    source_audio = job_dir / "01_source.wav"
    if not source_audio.exists():
        print("01_source.wav 不存在，无法重新评估")
        return

    print("=== 重新评估候选片段 ===")
    for spk, spk_segs in sorted(speakers.items()):
        print(f"\n{spk}:")
        candidates = sorted(spk_segs, key=lambda s: s.end - s.start, reverse=True)[:3]
        for cand in candidates:
            dur = cand.end - cand.start
            # 临时切一段
            tmp = job_dir / f"diag_{spk}_{cand.id}.wav"
            import subprocess
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(source_audio), "-ss", str(cand.start), "-t", str(dur),
                 "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(tmp)],
                check=True, capture_output=True,
            )
            peak = probe_max_volume_db(tmp)
            silence = _measure_silence_ratio(tmp)
            ok, reason = evaluate_reference(cand, tmp)
            print(f"  seg {cand.id:3d} [{cand.start:6.2f}-{cand.end:6.2f}] dur={dur:.2f}s "
                  f"peak={peak:6.1f}dB silence={silence:.1%} -> {ok}: {reason}")
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("用法: python scripts/diagnose_voice_clone.py <job_dir>")
        sys.exit(1)
    main(Path(sys.argv[1]))
