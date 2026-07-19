"""翻译 runner。

支持：
- ollama（默认）：调本地 Ollama /api/chat
- openai：调 OpenAI Chat Completions

策略：
- 批量翻译：每 batch_size 句一组，让模型看上下文
- 上下文窗口：把前后 context_window 句作为上下文（仅用于提示，不翻译）
- 要求模型输出 JSON 数组 [译文1, 译文2, ...] 与输入一一对应
- 解析失败时降级：按行拆分（容错）
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import requests
from tqdm import tqdm

from video_dub.config import TranslateConfig
from video_dub.types import Segments


LANG_NAMES = {
    "zh": "中文（简体）",
    "zh-cn": "中文（简体）",
    "zh-tw": "中文（繁体）",
    "en": "英语",
    "ja": "日语",
    "ko": "韩语",
    "fr": "法语",
    "de": "德语",
}


# ---------- prompt ----------


SYSTEM_PROMPT_TEMPLATE = """你是一位专业的视频配音翻译。
任务：将台词从 {source_lang} 翻译成 {target_lang}，供配音演员在原句的时间窗内念出。

要求：
- 口语化、自然，像配音演员说话一样
- 保留语气词和情感色彩
- 专有名词保留原文或用通行译法
- 每句给了字数上限 max（按该句在视频里的时长算出）。译文一旦超限，
  配音就塞不进时间窗、句尾会被硬剪掉。宁可精简表达，不要超限。
- 只输出译文，不要解释
- 输出必须是严格的 JSON 数组（元素是字符串），个数与输入一一对应

输出格式示例：
输入：[{{"text": "Hello world.", "max": 6}}, {{"text": "How are you doing today?", "max": 8}}]
输出：["你好世界。", "你今天怎么样？"]
"""


def build_user_prompt(
    batch: list[str], budgets: list[int],
    context_before: list[str], context_after: list[str],
) -> str:
    parts: list[str] = []
    if context_before:
        parts.append("上文（仅供上下文参考，不翻译）：")
        parts.extend(f"- {s}" for s in context_before)
    items = [{"text": t, "max": m} for t, m in zip(batch, budgets)]
    parts.append(f"\n待翻译（{len(batch)} 句，按顺序，max 为各句译文字数上限）：")
    parts.append(json.dumps(items, ensure_ascii=False))
    if context_after:
        parts.append("\n下文（仅供上下文参考，不翻译）：")
        parts.extend(f"- {s}" for s in context_after)
    parts.append(f"\n请输出 {len(batch)} 个译文的 JSON 数组：")
    return "\n".join(parts)


def _count_cn_chars(text: str) -> int:
    """数有效字数：忽略标点和空白（它们几乎不占口播时长）。"""
    return sum(1 for ch in text if ch.strip() and ch not in "，。！？、：；“”‘’…—,.!?:;\"'()（）")


COMPRESS_PROMPT = """下面这句配音译文太长，念不进它在视频里的时间窗。
请压缩到不超过 {max_chars} 个字（不含标点），保留核心意思和口语感，可以舍弃次要修饰。
原文（{source_lang}）：{source}
当前译文（{cur_chars} 字）：{current}
只输出压缩后的译文，不要解释、不要引号。"""


# ---------- 解析 ----------


def parse_json_array(text: str, expected_n: int) -> list[str]:
    """从模型输出里提取 JSON 数组。多种容错。"""
    text = text.strip()

    # 1. 直接 parse
    try:
        arr = json.loads(text)
        if isinstance(arr, list) and len(arr) == expected_n:
            return [str(x) for x in arr]
    except json.JSONDecodeError:
        pass

    # 2. 提取第一个 [...] 块
    m = re.search(r"\[[\s\S]*?\]", text)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list) and len(arr) == expected_n:
                return [str(x) for x in arr]
        except json.JSONDecodeError:
            pass

    # 3. 容错按行拆
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # 去掉序号前缀 "1. xxx"
    lines = [re.sub(r"^\d+[\.\)、]\s*", "", ln) for ln in lines]
    # 去掉引号
    lines = [ln.strip('"\'「」『』') for ln in lines]
    if len(lines) >= expected_n:
        return lines[:expected_n]

    # 4. 行数还是不够：硬失败。绝不能拿占位串顶上——那会被 TTS 当台词念出来。
    raise ValueError(
        f"模型输出解析不出 {expected_n} 条译文（只得到 {len(lines)} 条）。\n"
        f"  原始输出: {text[:200]}"
    )


# ---------- Ollama ----------


@dataclass
class OllamaClient:
    base_url: str = "http://127.0.0.1:11434"
    timeout: float = 120.0

    def chat(self, model: str, system: str, user: str) -> str:
        r = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"temperature": 0.3},
            },
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]


# ---------- OpenAI ----------


@dataclass
class OpenAIClient:
    api_key: str
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    timeout: float = 60.0

    def chat(self, system: str, user: str) -> str:
        from openai import OpenAI
        client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        r = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
        )
        return r.choices[0].message.content or ""


# ---------- 主流程 ----------


def _lang_name(code: str) -> str:
    return LANG_NAMES.get(code.lower(), code)


def run_translate(segs: Segments, cfg: TranslateConfig) -> Segments:
    if not segs.segments:
        return segs.model_copy(deep=True)

    # 选择 client
    if cfg.engine == "ollama":
        client = OllamaClient(timeout=180.0)
        model = cfg.model
    elif cfg.engine == "openai":
        import os
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("OPENAI_API_KEY 未设置")
        client = OpenAIClient(api_key=key, model=cfg.model)
        model = cfg.model
    else:
        raise ValueError(f"未知翻译引擎: {cfg.engine}")

    source_lang = _lang_name(cfg.source_lang) if cfg.source_lang != "auto" else "原文"
    target_lang = _lang_name(cfg.target_lang)
    system = SYSTEM_PROMPT_TEMPLATE.format(
        source_lang=source_lang, target_lang=target_lang,
    )

    # 准备所有原文 + 各句时长预算（字数上限）
    texts = [s.text for s in segs.segments]
    budgets = [max(4, int((s.end - s.start) * cfg.chars_per_second))
               for s in segs.segments]
    translated: list[str | None] = [None] * len(texts)

    # 批量
    bs = max(1, cfg.batch_size)
    cw = max(0, cfg.context_window)

    out_dir_total = (len(texts) + bs - 1) // bs
    pbar = tqdm(range(0, len(texts), bs), desc="翻译", total=out_dir_total)
    for start in pbar:
        end = min(start + bs, len(texts))
        batch = texts[start:end]
        ctx_before = texts[max(0, start - cw):start]
        ctx_after = texts[end:end + cw]

        user = build_user_prompt(batch, budgets[start:end], ctx_before, ctx_after)

        try:
            if cfg.engine == "ollama":
                raw = client.chat(model, system, user)
            else:
                raw = client.chat(system, user)
        except Exception as e:
            # 必须硬失败。曾经这里把错误信息写成译文占位继续跑，结果 TTS 把
            # "[翻译失败: ...] (HTTPConnectionPool...)" 整串当台词配音了。
            raise RuntimeError(
                f"翻译失败（第 {start}-{end - 1} 句，engine={cfg.engine} model={model}）: {e}\n"
                f"  首句: {texts[start][:60]}\n"
                f"  ollama 引擎需要本地服务已启动（默认 127.0.0.1:11434）。"
            ) from e

        parsed = parse_json_array(raw, len(batch))
        for i, t in zip(range(start, end), parsed):
            translated[i] = t

    # 二次压缩：仍超预算 25% 以上的句子，单独重译一次压短。
    # 只压超限的，不动合格的——大多数句子一遍就过。
    def _chat(system: str, user: str) -> str:
        if cfg.engine == "ollama":
            return client.chat(model, system, user)
        return client.chat(system, user)

    n_compressed = 0
    for i, (t, budget) in enumerate(zip(translated, budgets)):
        if not t:
            continue
        cur = _count_cn_chars(t)
        if cur <= budget * 1.25:
            continue
        prompt = COMPRESS_PROMPT.format(
            max_chars=budget, cur_chars=cur,
            source_lang=source_lang, source=texts[i], current=t,
        )
        try:
            shorter = _chat("你是配音台词精简专家。", prompt).strip().strip('"「」')
        except Exception as e:
            raise RuntimeError(f"压缩重译失败（第 {i} 句）: {e}") from e
        if shorter and _count_cn_chars(shorter) < cur:
            translated[i] = shorter
            n_compressed += 1
    if n_compressed:
        print(f"[translate] {n_compressed} 句超时长预算，已压缩重译")

    # 填充到 segments
    out = segs.model_copy(deep=True)
    for s, t in zip(out.segments, translated):
        s.translated_text = t or ""
    return out


# ---------- dry-run ----------


def dry_run_translate(segs: Segments, cfg: TranslateConfig) -> Segments:
    out = segs.model_copy(deep=True)
    for s in out.segments:
        s.translated_text = f"[中] {s.text}"
    return out