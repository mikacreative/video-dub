"""核心数据类型定义。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class Segment(BaseModel):
    """单个语音段。"""

    id: int
    start: float = Field(..., description="起始时间，秒")
    end: float = Field(..., description="结束时间，秒")
    text: str = Field(default="", description="原文")
    translated_text: str = Field(default="", description="翻译后文本")
    speaker: Optional[str] = Field(default=None, description="说话人标签，如 SPEAKER_00")


class Segments(BaseModel):
    """段落列表 + 元信息。"""

    language: str = "auto"
    segments: list[Segment] = Field(default_factory=list)
    # 说话人 -> 从原声估出的性别（"male"/"female"），用于自动选配音音色
    speaker_genders: dict[str, str] = Field(default_factory=dict)

    def to_jsonl(self) -> str:
        return "\n".join(s.model_dump_json() for s in self.segments)

    def total_duration(self) -> float:
        if not self.segments:
            return 0.0
        return max(s.end for s in self.segments)


class JobPaths(BaseModel):
    """单个 job 的所有产物路径。"""

    job_dir: Path
    source_video: Path
    source_audio: Path = Path()       # 01_source.wav（16k mono，仅供 ASR/聚类）
    source_audio_full: Path = Path()  # 01_source_full.wav（原始采样率/声道，供人声分离）
    source_audio_binaural: Path = Path()  # 01_source_binaural.wav（统一后的 Binaural 工作轨）
    segments_raw: Path = Path()       # 02_segments_raw.json
    segments_translated: Path = Path()  # 03_translated.json
    tts_dir: Path = Path()            # 04_tts/
    aligned_audio: Path = Path()       # 05_aligned.wav（配音人声轨）
    bgm_audio: Path = Path()          # 05_bgm.wav（分离出的伴奏/环境声，可能不存在）
    vocals_audio: Path = Path()       # 05_vocals.wav（分离出的人声，供语音克隆参考音提取）
    subtitle_srt: Path = Path()       # 06_subs.srt
    spatial_report: Path = Path()     # 05_spatial_report.json（方位估计结果）
    output_video: Path                # out.mp4

    model_config = {"arbitrary_types_allowed": True}

    @classmethod
    def create(cls, job_dir: Path, source_video: Path) -> "JobPaths":
        return cls(
            job_dir=job_dir,
            source_video=source_video,
            source_audio=job_dir / "01_source.wav",
            source_audio_full=job_dir / "01_source_full.wav",
            source_audio_binaural=job_dir / "01_source_binaural.wav",
            segments_raw=job_dir / "02_segments_raw.json",
            segments_translated=job_dir / "03_translated.json",
            tts_dir=job_dir / "04_tts",
            aligned_audio=job_dir / "05_aligned.wav",
            bgm_audio=job_dir / "05_bgm.wav",
            vocals_audio=job_dir / "05_vocals.wav",
            subtitle_srt=job_dir / "06_subs.srt",
            spatial_report=job_dir / "05_spatial_report.json",
            output_video=job_dir / "out.mp4",
        )

    def ensure_dirs(self) -> None:
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.tts_dir.mkdir(parents=True, exist_ok=True)