"""ASR 后处理：时间戳裁剪 + 碎片合并。"""
from video_dub.asr.whisperx_runner import clamp_to_media, merge_segments
from video_dub.types import Segment
from tests.conftest import FakeCtx


def _seg(i, start, end, text="x", speaker=None):
    return Segment(id=i, start=start, end=end, text=text, speaker=speaker)


def test_clamp_drops_out_of_bounds_segment():
    # Whisper 片尾幻觉：一段整个落在媒体长度之外
    segs = [_seg(0, 0, 5), _seg(1, 82, 112, "Thanks for watching!")]
    out = clamp_to_media(segs, media_dur=8.0, ctx=FakeCtx())
    assert len(out) == 1
    assert out[0].text == "x"


def test_clamp_trims_overhanging_end():
    segs = [_seg(0, 0, 12.0)]
    out = clamp_to_media(segs, media_dur=8.0, ctx=FakeCtx())
    assert out[0].end == 8.0


def test_clamp_renumbers_ids():
    segs = [_seg(0, 0, 2), _seg(1, 100, 105), _seg(2, 3, 5)]
    out = clamp_to_media(segs, media_dur=8.0, ctx=FakeCtx())
    assert [s.id for s in out] == list(range(len(out)))


def test_merge_joins_same_speaker_close_fragments():
    segs = [_seg(0, 0.0, 1.5, "完全に", "S0"),
            _seg(1, 1.8, 3.0, "割り勘", "S0")]  # gap 0.3s
    out = merge_segments(segs, max_gap_s=0.6, max_dur_s=9.0, ctx=FakeCtx())
    assert len(out) == 1
    assert out[0].text == "完全に 割り勘"
    assert out[0].end == 3.0


def test_merge_keeps_different_speakers_apart():
    segs = [_seg(0, 0.0, 1.5, "a", "S0"),
            _seg(1, 1.6, 3.0, "b", "S1")]
    out = merge_segments(segs, max_gap_s=0.6, max_dur_s=9.0, ctx=FakeCtx())
    assert len(out) == 2


def test_merge_respects_max_gap():
    segs = [_seg(0, 0.0, 1.5, "a", "S0"),
            _seg(1, 3.0, 4.0, "b", "S0")]  # gap 1.5s > 0.6
    out = merge_segments(segs, max_gap_s=0.6, max_dur_s=9.0, ctx=FakeCtx())
    assert len(out) == 2


def test_merge_respects_max_duration():
    segs = [_seg(0, 0.0, 5.0, "a", "S0"),
            _seg(1, 5.2, 11.0, "b", "S0")]  # 合并后 11s > 9
    out = merge_segments(segs, max_gap_s=0.6, max_dur_s=9.0, ctx=FakeCtx())
    assert len(out) == 2
