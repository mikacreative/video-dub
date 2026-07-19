"""共享 job 装配。CLI 和 GUI 都走它，两个 GUI 曾漂移出的 bug 在这里立护栏。"""
import pytest

from video_dub.pipeline.job import build_job_context


def test_dry_run_uses_separate_dir(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    real = build_job_context(video, target_lang="zh", output_dir=tmp_path, dry_run=False)
    dry = build_job_context(video, target_lang="zh", output_dir=tmp_path, dry_run=True)
    # dry-run 必须落在独立目录，否则 mock 产物污染真跑的 resume（GUI 曾漏这个修复）
    assert real.paths.job_dir != dry.paths.job_dir
    assert str(dry.paths.job_dir).endswith("-dry")


def test_ref_audio_without_text_is_rejected(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    # 只覆盖 ref_audio 不给 ref_text 会让 TTS 静默吐静音——必须拒绝（GUI 曾暴露此雷）
    with pytest.raises(ValueError):
        build_job_context(video, target_lang="zh", ref_audio="refs/x.wav",
                          output_dir=tmp_path)


def test_langs_flow_into_config(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    ctx = build_job_context(video, target_lang="zh", source_lang="ja", output_dir=tmp_path)
    assert ctx.config.translate.target_lang == "zh"
    assert ctx.config.translate.source_lang == "ja"
