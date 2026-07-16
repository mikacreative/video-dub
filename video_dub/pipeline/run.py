"""CLI 入口。

用法:
    python -m video_dub.pipeline.run --input video.mp4 --target-lang zh
    python -m video_dub.pipeline.run --input video.mp4 --dry-run
    python -m video_dub.pipeline.run --input video.mp4 --resume
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from video_dub.config import load_config, resolve_path
from video_dub.pipeline.orchestrator import JobContext, run_job
from video_dub.types import JobPaths
from video_dub.utils import job_id_for


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="video-dub",
        description="视频自动翻译配音工具（WhisperX + GPT + Qwen3-TTS voice clone）",
    )
    p.add_argument("--input", "-i", required=True, type=Path, help="输入视频文件路径")
    p.add_argument("--target-lang", "-t", default="zh", help="目标语言（默认 zh）")
    p.add_argument("--source-lang", "-s", default="auto", help="源语言（默认 auto）")
    p.add_argument(
        "--ref-audio", "-r",
        type=Path, default=None,
        help="Voice clone 参考音频路径（覆盖配置）",
    )
    p.add_argument(
        "--ref-text",
        default=None,
        help="参考音频的台词文本（覆盖配置）",
    )
    p.add_argument(
        "--config", "-c",
        type=Path, default=None,
        help="配置文件路径（默认 configs/default.yaml）",
    )
    p.add_argument(
        "--output-dir",
        type=Path, default=None,
        help="输出根目录（默认 ./outputs）",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="跳过真实 ASR/TTS/Torch 调用，用 mock 数据跑流程",
    )
    p.add_argument(
        "--resume", action="store_true", default=True,
        help="跳过已完成的 step（默认开启）",
    )
    p.add_argument(
        "--no-resume", dest="resume", action="store_false",
        help="强制重跑所有 step",
    )
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)

    if not args.input.exists():
        print(f"ERROR: 输入文件不存在: {args.input}", file=sys.stderr)
        return 2

    # 加载配置
    config = load_config(args.config)
    # 命令行覆盖
    config.translate.target_lang = args.target_lang
    config.translate.source_lang = args.source_lang
    if args.ref_audio:
        config.tts.ref_audio = str(resolve_path(args.ref_audio))
    if args.ref_text is not None:
        config.tts.ref_text = args.ref_text

    # 路径
    output_root = resolve_path(args.output_dir) if args.output_dir else resolve_path("outputs")
    job_id = job_id_for(args.input)
    # dry-run 单独一个目录。共用的话，mock 产物（空 wav、0 字节 out.mp4）会跟真跑的
    # 混在同一批文件名下，resume 分不清谁是谁。
    job_dir = output_root / (f"{job_id}-dry" if args.dry_run else job_id)
    paths = JobPaths.create(job_dir=job_dir, source_video=args.input.resolve())

    ctx = JobContext(paths=paths, config=config, dry_run=args.dry_run, resume=args.resume)

    try:
        out = run_job(ctx)
        print(f"\n输出: {out}")
        return 0
    except Exception as e:
        logging.exception("pipeline 失败")
        print(f"\nFAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())