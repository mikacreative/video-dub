"""GUI 两阶段流程冒烟测试。

用真实视频 + dry-run 模式启动 GUI，ASR 后自动接受音色分配对话框，
验证完整流程能走到 finished 信号。

运行：uv run python scripts/smoke_gui.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialog

# 把项目根目录加入路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from video_dub.config import VoicePack
from video_dub.gui.app import MainWindow
from video_dub.gui.speaker_voice_dialog import SpeakerVoiceDialog


def main() -> int:
    print("[smoke] main start")
    app = QApplication(sys.argv)
    print("[smoke] QApplication created")
    win = MainWindow()
    print("[smoke] MainWindow created")

    finished = {"path": None}

    def on_finished(out_path: str):
        finished["path"] = out_path
        print(f"[smoke] finished: {out_path}")
        app.quit()

    def on_error(err: str):
        print(f"[smoke] error: {err}")
        app.quit()

    # 自动接受音色分配：patch dialog 的 exec/get_mapping，避免在无显示环境下卡死
    custom_voice = VoicePack(
        ref_audio=str(Path("refs/default_zh_female_41s.wav").resolve()),
        ref_text="custom smoke text",
    )
    original_exec = SpeakerVoiceDialog.exec
    original_get_mapping = SpeakerVoiceDialog.get_mapping

    def patched_exec(self):
        print("[smoke] dialog exec patched (auto-accept)")
        return QDialog.Accepted

    def patched_get_mapping(self):
        # 给每个检测到的说话人返回同一个自定义音色，验证映射写回配置
        return {row.speaker: custom_voice for row in self.rows}

    SpeakerVoiceDialog.exec = patched_exec
    SpeakerVoiceDialog.get_mapping = patched_get_mapping

    try:
        video = Path("inputs/test_8s.mp4")
        if not video.exists():
            print(f"[smoke] 找不到测试视频: {video}")
            return 1

        win.input_video_edit.setText(str(video.resolve()))
        win.dry_run_check.setChecked(True)

        # 5 分钟总超时
        QTimer.singleShot(300_000, app.quit)

        original_start = win._start_pipeline

        def wrapped_start():
            original_start()
            if win.worker is not None:
                win.worker.finished.connect(on_finished)
                win.worker.error.connect(on_error)

        QTimer.singleShot(500, wrapped_start)
        print("[smoke] entering app.exec()")
        rc = app.exec()
    finally:
        SpeakerVoiceDialog.exec = original_exec
        SpeakerVoiceDialog.get_mapping = original_get_mapping

    if finished["path"] is None:
        print("[smoke] 流程未完成")
        return 1
    print("[smoke] OK")
    return rc


if __name__ == "__main__":
    sys.exit(main())
