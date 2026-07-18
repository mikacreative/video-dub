"""启动自检：跑之前把所有前置条件查一遍，缺什么当场说清楚怎么补。

反复出现的失败模式是「跑到中途才炸」——ffmpeg 没装、ComfyUI 没起、Ollama 没起、
模型缺失、音色包不配套。这些都能在开跑前 1 秒内查出来。每项返回 (通过?, 说明)。
CLI 和 GUI 共用。
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import requests

from video_dub.config import AppConfig, resolve_path, validate_voices


@dataclass
class Check:
    name: str
    ok: bool
    detail: str  # ok 时是简短说明，失败时是怎么补


def _http_ok(url: str, timeout: float = 4.0) -> bool:
    try:
        return requests.get(url, timeout=timeout).status_code == 200
    except requests.RequestException:
        return False


def check_ffmpeg() -> Check:
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return Check("ffmpeg", True, "已在 PATH")
    return Check("ffmpeg", False,
                 "ffmpeg/ffprobe 不在 PATH。装 ffmpeg 并加入系统 PATH："
                 "https://www.gyan.dev/ffmpeg/builds/")


def check_whisper_model(cfg: AppConfig) -> Check:
    p = Path(cfg.asr.model)
    if not p.is_absolute():
        p = resolve_path(cfg.asr.model)
    if p.exists():
        return Check("whisper 模型", True, str(p))
    return Check("whisper 模型", False,
                 f"ASR 模型不存在: {p}。下载 faster-whisper-large-v3 到该路径"
                 f"（约 2.9GB，见 README）。")


def check_comfyui(cfg: AppConfig) -> Check:
    url = cfg.tts.comfyui_url.rstrip("/")
    if _http_ok(f"{url}/system_stats"):
        return Check("ComfyUI", True, url)
    return Check("ComfyUI", False,
                 f"ComfyUI 不可达: {url}。启动 ComfyUI 服务（TTS/人声分离都要它）。")


def check_translate(cfg: AppConfig) -> Check:
    if cfg.translate.engine == "ollama":
        if _http_ok("http://127.0.0.1:11434/api/tags"):
            return Check("翻译(Ollama)", True, "已就绪")
        return Check("翻译(Ollama)", False,
                     "Ollama 不可达 (127.0.0.1:11434)。启动 `ollama serve` "
                     f"并确认已拉取模型 {cfg.translate.model}。")
    if os.environ.get("OPENAI_API_KEY"):
        return Check("翻译(OpenAI)", True, "API key 已设")
    return Check("翻译(OpenAI)", False, ".env 里 OPENAI_API_KEY 未设。")


def check_voices(cfg: AppConfig) -> Check:
    try:
        validate_voices(cfg.tts)
        return Check("音色包", True, "参考音频与逐字稿齐备")
    except (ValueError, FileNotFoundError) as e:
        return Check("音色包", False, str(e).splitlines()[0])


def check_diarize(cfg: AppConfig) -> Check:
    if not cfg.asr.diarize:
        return Check("说话人聚类", True, "已关闭（单音色）")
    if os.environ.get("HF_TOKEN", "").strip():
        return Check("说话人聚类", True, "HF_TOKEN 已设")
    return Check("说话人聚类", False,
                 "asr.diarize=true 但 HF_TOKEN 未设，聚类会跳过（全部用默认音色）。"
                 "见 .env 注释。")


def run_preflight(cfg: AppConfig, need_services: bool = True) -> list[Check]:
    """跑全部自检。need_services=False 时跳过要联网/起服务的项（如 dry-run）。"""
    checks = [check_ffmpeg(), check_whisper_model(cfg), check_voices(cfg),
              check_diarize(cfg)]
    if need_services:
        checks += [check_comfyui(cfg), check_translate(cfg)]
    return checks


def format_report(checks: list[Check]) -> tuple[str, bool]:
    """返回 (报告文本, 是否有硬失败)。聚类是软性（可降级），其余是硬性。"""
    hard_fail = False
    lines = []
    for c in checks:
        lines.append(f"  [{'OK  ' if c.ok else 'FAIL'}] {c.name}: {c.detail}")
        if not c.ok and c.name != "说话人聚类":
            hard_fail = True
    return "\n".join(lines), hard_fail
