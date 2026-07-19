"""GUI 两阶段 pipeline worker 的集成测试。

不启真实服务，用 mock 验证：ASR 完成后会请求音色分配、用户选择会写回配置、
后半段流程会被继续执行。

这些测试在主线程同步调用 worker.run()，避免在 pytest 中管理 QThread 事件循环；
真实 GUI 中 worker 运行在 QThread，信号为 QueuedConnection，由 Qt 保证跨线程交付。
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from PySide6.QtWidgets import QApplication

from video_dub.config import VoicePack
from video_dub.gui.app import PipelineWorker
from video_dub.pipeline.job import build_job_context
from video_dub.types import Segment, Segments


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(["test"])
    yield app


def _make_ctx(tmp_path: Path) -> object:
    video = tmp_path / "input.mp4"
    video.write_bytes(b"dummy")
    return build_job_context(
        video,
        target_lang="zh",
        source_lang="auto",
        dry_run=True,
        resume=False,
    )


def test_worker_requests_voice_assignment_and_continues(qapp, tmp_path: Path):
    ctx = _make_ctx(tmp_path)
    worker = PipelineWorker(ctx)

    captured = {"segments": None, "source_audio": None, "tts": None}
    custom = VoicePack(ref_audio=str(tmp_path / "custom.wav"), ref_text="custom text")

    def on_request_voice_assignment(segs, source_audio, tts, original_refs):
        captured["segments"] = segs
        captured["source_audio"] = source_audio
        captured["tts"] = tts
        captured["original_refs"] = original_refs
        worker.set_voice_mapping({"SPK_00": custom})

    worker.request_voice_assignment.connect(on_request_voice_assignment)

    mock_segs = Segments(
        language="en",
        segments=[Segment(id=0, start=0.0, end=1.0, text="Hello", speaker="SPK_00")],
    )

    with patch("video_dub.gui.app.preflight", return_value=("ok", True)):
        with patch("video_dub.gui.app.step_extract_audio") as mock_extract:
            with patch("video_dub.gui.app.step_asr", return_value=mock_segs) as mock_asr:
                with patch("video_dub.gui.app.build_original_voice_mapping", return_value={"SPK_00": custom}):
                    with patch("video_dub.gui.app.run_job_from_asr", return_value=tmp_path / "out.mp4") as mock_continue:
                        worker.run()

    assert mock_extract.called
    assert mock_asr.called
    assert captured["segments"] is mock_segs
    assert captured["source_audio"] == ctx.paths.source_audio
    assert captured["tts"] is ctx.config.tts
    assert captured["original_refs"] == {"SPK_00": custom}
    # 用户映射已写回配置
    assert "SPK_00" in ctx.config.tts.speakers
    assert ctx.config.tts.speakers["SPK_00"].ref_text == "custom text"
    assert mock_continue.called
    # 传给 run_job_from_asr 的是 ASR 结果
    assert mock_continue.call_args[0][1] is mock_segs


def test_worker_cancels_when_user_closes_dialog(qapp, tmp_path: Path):
    ctx = _make_ctx(tmp_path)
    worker = PipelineWorker(ctx)

    worker.request_voice_assignment.connect(lambda _s, _a, _t, _o: worker.set_voice_mapping(None))

    mock_segs = Segments(language="en", segments=[])

    with patch("video_dub.gui.app.preflight", return_value=("ok", True)):
        with patch("video_dub.gui.app.step_extract_audio"):
            with patch("video_dub.gui.app.step_asr", return_value=mock_segs):
                with patch("video_dub.gui.app.build_original_voice_mapping", return_value={}):
                    with patch("video_dub.gui.app.run_job_from_asr") as mock_continue:
                        worker.run()

    assert not mock_continue.called
