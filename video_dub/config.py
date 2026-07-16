"""配置加载。所有可调参数都在 configs/default.yaml。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# 项目根目录 = video_dub/ 的父目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class ASRConfig(BaseModel):
    engine: str = "whisperx"
    device: str = "cuda"
    model: str = "large-v3"
    language: str = "auto"
    align: bool = True
    diarize: bool = True
    # faster-whisper 自带的 Silero VAD。关掉会让 Whisper 在片尾静音上编内容。
    vad_filter: bool = True


class TranslateConfig(BaseModel):
    engine: str = "openai"
    model: str = "gpt-4o-mini"
    source_lang: str = "auto"
    target_lang: str = "zh"
    batch_size: int = 10
    context_window: int = 3


class TTSConfig(BaseModel):
    engine: str = "comfyui"
    workflow: str = "tts/workflows/qwen3_voice_clone.api.json"
    ref_audio: str = "refs/default_zh_female.wav"
    ref_text: str = ""
    sample_rate: int = 24000
    comfyui_url: str = "http://127.0.0.1:8189"
    # 单句超时。计时只从 ComfyUI 真正开始执行算起，排队不计入
    # （8189 上的 ComfyUI 是共用的，可能排在别的项目任务后面）。
    timeout_s: float = 600.0


class AlignConfig(BaseModel):
    method: str = "ffmpeg_atempo"
    tolerance_ms: int = 200
    max_stretch_ratio: float = 1.5
    max_compress_ratio: float = 0.7
    silence_pad_ms: int = 150


class MuxConfig(BaseModel):
    video_codec: str = "copy"
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    burn_subs: bool = False


class AppConfig(BaseModel):
    asr: ASRConfig = Field(default_factory=ASRConfig)
    translate: TranslateConfig = Field(default_factory=TranslateConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    align: AlignConfig = Field(default_factory=AlignConfig)
    mux: MuxConfig = Field(default_factory=MuxConfig)


def load_config(path: Path | None = None) -> AppConfig:
    """加载 YAML 配置。环境变量 COMFYUI_URL 可覆盖 tts.comfyui_url。"""
    load_dotenv(PROJECT_ROOT / ".env")

    config_path = path or DEFAULT_CONFIG_PATH
    if not config_path.exists():
        # 用默认
        return AppConfig()

    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    # env override
    if comfy := os.environ.get("COMFYUI_URL"):
        raw.setdefault("tts", {})["comfyui_url"] = comfy

    return AppConfig.model_validate(raw)


def resolve_path(p: str | Path) -> Path:
    """相对路径相对项目根解析。"""
    pp = Path(p)
    if pp.is_absolute():
        return pp
    return (PROJECT_ROOT / pp).resolve()