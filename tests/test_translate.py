"""翻译解析与字数统计。"""
import pytest

from video_dub.translate.runner import parse_json_array, _count_cn_chars


def test_parse_clean_json_array():
    assert parse_json_array('["你好", "世界"]', 2) == ["你好", "世界"]


def test_parse_json_embedded_in_prose():
    raw = '好的，翻译如下：["你好", "世界"] 希望满意'
    assert parse_json_array(raw, 2) == ["你好", "世界"]


def test_parse_raises_when_cannot_recover():
    # 解析不出足够条目时必须硬失败，绝不返回占位串（会被 TTS 念出来）
    with pytest.raises(ValueError):
        parse_json_array("模型胡言乱语没有数组", 3)


def test_count_ignores_punctuation():
    # 标点几乎不占口播时长，不该计入字数预算
    assert _count_cn_chars("你好，世界！") == 4
    assert _count_cn_chars("A B C") == 3


def test_count_empty():
    assert _count_cn_chars("，。！？") == 0
