"""共享的 job 装配逻辑。

CLI（pipeline/run.py）和 GUI（gui/app.py）都从这里建 JobContext、跑启动自检，
不再各写一份。GUI 之前正是因为自己复制了一份装配逻辑而漂移，漏掉了 preflight、
dry-run 独立目录、ref 配对——本模块就是消除那次漂移的单一真相。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from video_dub.config import AppConfig, load_config, resolve_path
from video_dub.pipeline.orchestrator import JobContext
from video_dub.preflight import format_report, run_preflight
from video_dub.types import JobPaths
from video_dub.utils import job_id_for


def build_job_context(
    input_video: str | Path,
    *,
    target_lang: str,
    source_lang: str = "auto",
    ref_audio: str | None = None,
    ref_text: str | None = None,
    config_path: Path | None = None,
    output_dir: str | Path | None = None,
    dry_run: bool = False,
    resume: bool = True,
    on_progress: Optional[Callable[[str, float], None]] = None,
    on_log: Optional[Callable[[str], None]] = None,
) -> JobContext:
    """装配一次任务的 JobContext。CLI 和 GUI 共用，行为保证一致。"""
    config = load_config(config_path)
    config.translate.target_lang = target_lang
    config.translate.source_lang = source_lang

    # ref_audio/ref_text 必须成对覆盖：只改音频不改逐字稿会让 TTS 静默吐静音。
    # 所以要么两个都给，要么都不给（用配置里已校验过的音色包）。
    if ref_audio and ref_text is None:
        raise ValueError("覆盖 ref_audio 时必须同时给 ref_text（它是该音频的精确逐字稿）")
    if ref_audio:
        p = Path(ref_audio)
        config.tts.ref_audio = str(p if p.is_absolute() else resolve_path(ref_audio))
    if ref_text is not None:
        config.tts.ref_text = ref_text

    output_root = resolve_path(output_dir) if output_dir else resolve_path("outputs")
    job_id = job_id_for(Path(input_video))
    # dry-run 单独目录：共用的话 mock 产物会污染真跑的 resume 状态。
    job_dir = output_root / (f"{job_id}-dry" if dry_run else job_id)
    paths = JobPaths.create(job_dir=job_dir, source_video=Path(input_video).resolve())

    return JobContext(paths=paths, config=config, dry_run=dry_run, resume=resume,
                      on_progress=on_progress, on_log=on_log)


def preflight(config: AppConfig, *, need_services: bool) -> tuple[str, bool]:
    """跑启动自检，返回 (报告文本, 是否可继续)。need_services=False 跳过服务项。"""
    checks = run_preflight(config, need_services=need_services)
    report, hard_fail = format_report(checks)
    return report, not hard_fail
