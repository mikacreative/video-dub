"""atempo 变速链。这里的 bug 会让每句配音时长错，且难察觉——必须有护栏。"""
import subprocess
import wave
from pathlib import Path

import pytest

from video_dub.align.runner import _atempo_chain


def _chain_ratio(chain: str) -> float:
    """把 atempo 链的总倍率乘出来。"""
    total = 1.0
    for f in chain.split(","):
        assert f.startswith("atempo=")
        total *= float(f.split("=")[1])
    return total


def test_atempo_is_speed_not_duration():
    # 要加速一倍（时长减半）：倍率 2.0
    assert _chain_ratio(_atempo_chain(2.0)) == pytest.approx(2.0)
    # 要放慢一倍（时长翻倍）：倍率 0.5
    assert _chain_ratio(_atempo_chain(0.5)) == pytest.approx(0.5)


def test_atempo_each_stage_within_ffmpeg_limits():
    # ffmpeg 单个 atempo 只接受 0.5-2.0，超出必须链式拆分
    for tempo in (0.1, 0.3, 0.5, 1.0, 2.0, 4.0, 8.0):
        chain = _atempo_chain(tempo)
        for f in chain.split(","):
            v = float(f.split("=")[1])
            assert 0.5 <= v <= 2.0, f"tempo={tempo} 产生越界分量 {v}"
        # 分量乘积必须还原目标倍率
        assert _chain_ratio(chain) == pytest.approx(tempo, rel=1e-3)


def test_atempo_actually_changes_duration(tmp_path: Path):
    """端到端过一次 ffmpeg：坐实 atempo 语义（这正是当初传反没被发现的地方）。"""
    if not _has_ffmpeg():
        pytest.skip("ffmpeg 不在 PATH")
    src = tmp_path / "src.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b"\x01\x00" * 160000)  # 10.0s
    out = tmp_path / "out.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src),
                    "-filter:a", _atempo_chain(2.0), "-c:a", "pcm_s16le", str(out)],
                   check=True)
    with wave.open(str(out), "rb") as w:
        dur = w.getnframes() / w.getframerate()
    assert dur == pytest.approx(5.0, abs=0.1)  # 倍率2 -> 时长减半


def _has_ffmpeg() -> bool:
    import shutil
    return shutil.which("ffmpeg") is not None
