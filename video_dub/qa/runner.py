"""反向转写 QA：TTS 生成的 wav 转回文字，与应念文本比对。

把每段配音 wav 用 whisper 转成文字，和 translated_text 比归一化相似度。
低于阈值的段说明念错/多字/漏字，写进 qa_report.json 并在日志里点名。
默认警告不阻断（TTS 有随机性，个别段重跑即可）。
"""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

from video_dub.pipeline.orchestrator import JobContext
from video_dub.types import Segments

# 归一化时剥掉的标点（不影响读音，不该计入相似度）
_PUNCT = "，。！？、：；“”‘’…—,.!?:;\"'()（）《》「」『』 \t\n"


def _normalize(text: str) -> str:
    return "".join(ch for ch in text if ch not in _PUNCT)


def similarity(a: str, b: str) -> float:
    """两段文本的归一化相似度 [0,1]。"""
    na, nb = _normalize(a), _normalize(b)
    if not na and not nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def run_qa(segs: Segments, wavs: list[Path], ctx: JobContext) -> dict:
    """对每段配音做反向转写比对，返回报告 dict 并写 qa_report.json。"""
    cfg = ctx.config.qa
    target_lang = ctx.config.translate.target_lang

    from faster_whisper import WhisperModel
    from video_dub.config import resolve_path

    model_path = cfg.model
    if not Path(model_path).is_absolute():
        model_path = str(resolve_path(cfg.model))
    model = WhisperModel(model_path, device="cpu", compute_type="int8")

    lang = None if target_lang == "auto" else target_lang
    rows: list[dict] = []
    low = 0
    for seg, wav in zip(segs.segments, wavs):
        want = (seg.translated_text or seg.text).strip()
        if not want or not wav.exists():
            continue
        pieces, _ = model.transcribe(str(wav), language=lang, beam_size=5,
                                     vad_filter=False, condition_on_previous_text=False)
        heard = "".join(p.text for p in pieces).strip()
        sim = round(similarity(want, heard), 3)
        flagged = sim < cfg.similarity_threshold
        low += flagged
        rows.append({"id": seg.id, "similarity": sim, "flagged": flagged,
                     "want": want, "heard": heard})
        if flagged:
            ctx.log(f"[qa] !! seg {seg.id} 相似度 {sim:.2f} < {cfg.similarity_threshold}"
                    f" | 应念: {want[:26]} | 实念: {heard[:26]}")

    report = {
        "threshold": cfg.similarity_threshold,
        "total": len(rows),
        "flagged": low,
        "min_similarity": min((r["similarity"] for r in rows), default=1.0),
        "segments": rows,
    }
    (ctx.paths.job_dir / "qa_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    ctx.log(f"[qa] {len(rows)} 段，{low} 段低于阈值，"
            f"最低相似度 {report['min_similarity']:.2f}")
    return report
