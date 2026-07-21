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


def resolve_path(p: str | Path) -> Path:
    """相对路径相对项目根解析。"""
    pp = Path(p)
    if pp.is_absolute():
        return pp
    return (PROJECT_ROOT / pp).resolve()


class ASRConfig(BaseModel):
    engine: str = "whisperx"
    device: str = "cuda"
    model: str = "large-v3"
    language: str = "auto"
    align: bool = True
    diarize: bool = True
    # faster-whisper 自带的 Silero VAD。关掉会让 Whisper 在片尾静音上编内容。
    vad_filter: bool = True
    # 相邻同说话人碎片合并：间隔 <= merge_max_gap_s 就并，单元最长 merge_max_dur_s。
    # 街访类素材的 ASR 段常是 1-2s 半句，不合并的话任何译文都塞不进时间预算。
    merge_max_gap_s: float = 0.6
    merge_max_dur_s: float = 9.0


class TranslateConfig(BaseModel):
    engine: str = "openai"
    model: str = "gpt-4o-mini"
    source_lang: str = "auto"
    target_lang: str = "zh"
    batch_size: int = 10
    context_window: int = 3
    # 时长预算：每句译文字数上限 = 段时长(秒) × chars_per_second。
    # 中文口播自然语速约 4-5 字/秒；对齐环节还能再压 1.4x，这里取 4.5 留余地。
    # 没有预算约束时，译文塞不进时间窗，align 只能拦腰截断（实测 ja 样本 16/21 段被截）。
    chars_per_second: float = 4.5


class VoicePack(BaseModel):
    """一个音色 = 参考音频 + 它的精确逐字稿。两者必须成对出现。

    拆开就是灾难：不配套时 Qwen3-TTS 不报错，跑十几分钟后交出纯静音。
    所以这里绑成一个整体，不允许只给其中一个。
    """

    ref_audio: str
    ref_text: str

    def resolved_audio(self) -> Path:
        p = Path(self.ref_audio)
        return p if p.is_absolute() else resolve_path(self.ref_audio)


class TTSConfig(BaseModel):
    engine: str = "comfyui"
    workflow: str = "tts/workflows/qwen3_voice_clone.api.json"
    # 默认音色：没有说话人标签、或标签没在 speakers 里配的段，都用它
    ref_audio: str = "refs/default_zh_female_41s.wav"
    ref_text: str = ""
    # 说话人标签 -> 音色。标签由 ASR 的说话人聚类产出（asr.diarize）。
    # 手动指定优先级最高；不写则按检测到的性别自动选 male_voice / 默认音色。
    speakers: dict[str, VoicePack] = Field(default_factory=dict)
    # 检测为男声的说话人自动使用的音色（不设则所有人都用默认音色）
    male_voice: VoicePack | None = None
    sample_rate: int = 24000
    comfyui_url: str = "http://127.0.0.1:8189"
    # 单句超时。计时只从 ComfyUI 真正开始执行算起，排队不计入
    # （8189 上的 ComfyUI 是共用的，可能排在别的项目任务后面）。
    timeout_s: float = 600.0

    def default_voice(self) -> VoicePack:
        return VoicePack(ref_audio=self.ref_audio, ref_text=self.ref_text)

    def voice_for(self, speaker: str | None, gender: str | None = None) -> VoicePack:
        """选音色：手动映射 > 检测性别 > 默认。

        性别自动匹配的教训：第一版音色映射是手写死的（SPEAKER_01 -> 男声），
        第一次上真实素材就男女装反——聚类标签的编号顺序和性别毫无关系。
        """
        if speaker and speaker in self.speakers:
            return self.speakers[speaker]
        if gender == "male" and self.male_voice is not None:
            return self.male_voice
        return self.default_voice()


class QAConfig(BaseModel):
    """反向转写 QA：把 TTS 生成的 wav 用 whisper 转回文字，与应念文本比对。

    抓的是 TTS 随机性带来的念错/多字/漏字（静音那种严重问题 TTS 已硬失败）。
    默认只警告不阻断——个别段念错重跑即可；价值在于让念错「可见」，
    写进 qa_report.json，日志里列出低分段。「就」字缺陷当初就是这么发现的。
    """

    enabled: bool = True
    similarity_threshold: float = 0.75  # 归一化相似度低于此值 -> 报警
    model: str = "models/faster-whisper-large-v3"


class SeparateConfig(BaseModel):
    """人声/伴奏分离（保 BGM）。关掉则整轨替换，说话间隙是死寂。"""

    enabled: bool = True
    model_name: str = "MelBandRoformer_fp16.safetensors"
    comfyui_url: str = "http://127.0.0.1:8189"
    timeout_s: float = 600.0


class VoiceCloneConfig(BaseModel):
    """语音克隆参考音提取配置。

    长视频场景下，说话片段可能被 BGM、环境噪音打断，因此需要更宽松的评估策略。
    """

    enabled: bool = True
    min_duration_s: float = 3.0
    max_duration_s: float = 15.0
    use_separated_vocals: bool = True


class SpatialConfig(BaseModel):
    """空间音频处理配置。

    VR 视频音轨常见格式：普通立体声 / Binaural / 4 声道 AmbiX（FOA）。
    auto 探测：按 ffprobe 的声道布局与声道数推断；推断不了就当 stereo 处理。
    """

    spatial_format: str = "auto"  # auto / ambisonics / binaural / stereo
    # FOA → Binaural 解码用的虚拟扬声器张角（±speaker_angle）。30° 是标准近场监听角。
    speaker_angle_deg: float = 30.0
    # 方位估计的置信度下限：低于此值的空间化回退到居中立体声
    min_confidence: float = 0.3


class AlignConfig(BaseModel):
    method: str = "ffmpeg_atempo"
    tolerance_ms: int = 200
    max_stretch_ratio: float = 1.5
    max_compress_ratio: float = 0.7
    silence_pad_ms: int = 150
    # 段间淡入淡出，避免 TTS 每段首尾 abrupt start/end 产生的拼接咔哒声。
    # 15ms 足够消掉 discontinuity click，又不会影响可懂度。
    fade_ms: int = 15


class MuxConfig(BaseModel):
    video_codec: str = "copy"
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    burn_subs: bool = False


class AppConfig(BaseModel):
    asr: ASRConfig = Field(default_factory=ASRConfig)
    translate: TranslateConfig = Field(default_factory=TranslateConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    qa: QAConfig = Field(default_factory=QAConfig)
    separate: SeparateConfig = Field(default_factory=SeparateConfig)
    align: AlignConfig = Field(default_factory=AlignConfig)
    mux: MuxConfig = Field(default_factory=MuxConfig)
    spatial: SpatialConfig = Field(default_factory=SpatialConfig)
    voice_clone: VoiceCloneConfig = Field(default_factory=VoiceCloneConfig)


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
        raw.setdefault("separate", {})["comfyui_url"] = comfy

    cfg = AppConfig.model_validate(raw)
    validate_voices(cfg.tts)
    return cfg


def validate_voices(tts: TTSConfig) -> None:
    """加载时就把音色包的问题拦下来。

    这些错误如果放过去，代价是十几分钟的 TTS 之后拿到一堆静音——
    在配置加载时报错，比在流水线中段报错便宜几个数量级。
    """
    packs = [("默认音色", tts.default_voice())]
    if tts.male_voice is not None:
        packs.append(("male_voice", tts.male_voice))
    packs += [(f"speakers.{k}", v) for k, v in tts.speakers.items()]

    for label, pack in packs:
        if not pack.ref_text.strip():
            raise ValueError(f"{label}: ref_text 为空。它必须是 ref_audio 的精确逐字稿。")
        audio = pack.resolved_audio()
        if not audio.exists():
            raise FileNotFoundError(f"{label}: 参考音频不存在: {audio}")