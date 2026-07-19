"""启动自检的报告逻辑：聚类失败是软性（可跳过），其余是硬性（阻断）。"""
from video_dub.preflight import Check, format_report


def test_all_ok_no_hard_fail():
    _, hard = format_report([Check("ffmpeg", True, "ok"), Check("ComfyUI", True, "ok")])
    assert not hard


def test_ffmpeg_fail_is_hard():
    _, hard = format_report([Check("ffmpeg", False, "缺")])
    assert hard


def test_diarize_fail_is_soft():
    # 聚类缺 token 只是降级到单音色，不该阻断整个 job
    _, hard = format_report([
        Check("ffmpeg", True, "ok"),
        Check("说话人聚类", False, "无 token", kind="soft"),
    ])
    assert not hard


def test_service_fail_is_hard():
    _, hard = format_report([Check("ComfyUI", False, "没起")])
    assert hard
