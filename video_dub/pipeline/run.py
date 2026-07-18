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

from video_dub.pipeline.job import build_job_context, preflight
from video_dub.pipeline.orchestrator import run_job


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
    p.add_argument("--skip-preflight", action="store_true",
                   help="跳过启动自检（不建议）")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)

    if not args.input.exists():
        print(f"ERROR: 输入文件不存在: {args.input}", file=sys.stderr)
        return 2

    try:
        ctx = build_job_context(
            args.input,
            target_lang=args.target_lang, source_lang=args.source_lang,
            ref_audio=args.ref_audio, ref_text=args.ref_text,
            config_path=args.config, output_dir=args.output_dir,
            dry_run=args.dry_run, resume=args.resume,
        )
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    # 启动自检：开跑前把 ffmpeg/模型/服务/音色包查一遍，缺什么当场说清楚。
    # dry-run 不碰真实服务，跳过服务项。
    if not args.skip_preflight:
        report, ok = preflight(ctx.config, need_services=not args.dry_run)
        print("启动自检：")
        print(report)
        if not ok:
            print("\n有前置条件未满足（见上），修复后重试，或 --skip-preflight 强跑。",
                  file=sys.stderr)
            return 3
        print()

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