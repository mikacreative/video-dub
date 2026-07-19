from types import SimpleNamespace

from video_dub.asr.whisperx_runner import merge_segments
from video_dub.types import Segment


def _ctx():
    return SimpleNamespace(log=lambda _message: None)


def test_unknown_speakers_are_not_assumed_to_be_the_same_person():
    segments = [
        Segment(id=0, start=0.0, end=1.0, text="first", speaker=None),
        Segment(id=1, start=1.1, end=2.0, text="second", speaker=None),
    ]

    merged = merge_segments(segments, max_gap_s=0.6, max_dur_s=9.0, ctx=_ctx())

    assert [segment.text for segment in merged] == ["first", "second"]


def test_adjacent_segments_with_the_same_known_speaker_still_merge():
    segments = [
        Segment(id=0, start=0.0, end=1.0, text="first", speaker="SPEAKER_00"),
        Segment(id=1, start=1.1, end=2.0, text="second", speaker="SPEAKER_00"),
    ]

    merged = merge_segments(segments, max_gap_s=0.6, max_dur_s=9.0, ctx=_ctx())

    assert len(merged) == 1
    assert merged[0].text == "first second"
    assert merged[0].start == 0.0
    assert merged[0].end == 2.0
