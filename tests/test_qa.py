"""反向转写 QA 的相似度度量。"""
from video_dub.qa.runner import similarity, _normalize


def test_punctuation_does_not_affect_similarity():
    assert similarity("你好，世界！", "你好世界") == 1.0


def test_identical_is_one():
    assert similarity("感谢观看", "感谢观看") == 1.0


def test_extra_leading_char_lowers_score():
    # 「就」字缺陷：开头多一个字，相似度应下降但不至于崩
    s = similarity("他为此不懈努力", "就他为此不懈努力")
    assert 0.8 < s < 1.0


def test_totally_different_is_low():
    assert similarity("感谢观看", "完全不相干的内容") < 0.4


def test_normalize_strips_whitespace_and_punct():
    assert _normalize(" 你好, 世界。\n") == "你好世界"
