"""环境配置向导的单元测试（不启真实 UI 事件循环）。"""
from __future__ import annotations

import pytest

from PySide6.QtWidgets import QApplication

from video_dub.config import AppConfig
from video_dub.gui.env_wizard import EnvWizardDialog
from video_dub.preflight import Check


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(["test"])
    yield app


def test_wizard_with_all_ok_enables_start(qapp):
    cfg = AppConfig()
    checks = [
        Check("ffmpeg", True, "已在 PATH"),
        Check("ComfyUI", True, "http://127.0.0.1:8189"),
    ]
    dialog = EnvWizardDialog(cfg, checks, first_run=False)
    assert not dialog.has_hard_failure()
    assert dialog.btn_start.isEnabled()


def test_wizard_with_hard_failure_disables_start(qapp):
    cfg = AppConfig()
    checks = [
        Check("ffmpeg", False, "不在 PATH", kind="hard"),
        Check("ComfyUI", True, "ok"),
    ]
    dialog = EnvWizardDialog(cfg, checks, first_run=False)
    assert dialog.has_hard_failure()
    assert not dialog.btn_start.isEnabled()


def test_wizard_soft_failure_does_not_block_start(qapp):
    cfg = AppConfig()
    checks = [
        Check("ffmpeg", True, "ok"),
        Check("说话人聚类", False, "无 token", kind="soft"),
    ]
    dialog = EnvWizardDialog(cfg, checks, first_run=False)
    assert not dialog.has_hard_failure()
    assert dialog.btn_start.isEnabled()


def test_wizard_recheck_updates_state(qapp):
    cfg = AppConfig()
    checks = [
        Check("ffmpeg", False, "不在 PATH", kind="hard"),
    ]
    dialog = EnvWizardDialog(cfg, checks, first_run=False)
    assert dialog.has_hard_failure()

    # patch check_ffmpeg 返回通过
    import video_dub.gui.env_wizard as wiz_mod
    original = wiz_mod.run_preflight
    wiz_mod.run_preflight = lambda _cfg, need_services=True: [
        Check("ffmpeg", True, "已在 PATH"),
    ]
    try:
        dialog._run_full_recheck()
        assert not dialog.has_hard_failure()
    finally:
        wiz_mod.run_preflight = original
