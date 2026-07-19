"""音色选择与校验——男女装反就是这里没护栏才发生的。"""
import pytest

from video_dub.config import TTSConfig, VoicePack, validate_voices


def _tts(**kw):
    base = dict(ref_audio="refs/x.wav", ref_text="占位逐字稿")
    base.update(kw)
    return TTSConfig(**base)


def test_manual_mapping_wins():
    male = VoicePack(ref_audio="refs/m.wav", ref_text="男")
    manual = VoicePack(ref_audio="refs/s.wav", ref_text="手动")
    cfg = _tts(male_voice=male, speakers={"S0": manual})
    # 手动映射优先于性别
    assert cfg.voice_for("S0", gender="male").ref_text == "手动"


def test_male_gender_routes_to_male_voice():
    male = VoicePack(ref_audio="refs/m.wav", ref_text="男")
    cfg = _tts(male_voice=male)
    assert cfg.voice_for("S1", gender="male").ref_text == "男"


def test_female_and_unknown_fall_back_to_default():
    male = VoicePack(ref_audio="refs/m.wav", ref_text="男")
    cfg = _tts(male_voice=male)
    assert cfg.voice_for("S1", gender="female").ref_text == "占位逐字稿"
    assert cfg.voice_for(None, gender=None).ref_text == "占位逐字稿"


def test_no_male_voice_configured_uses_default_even_for_male():
    cfg = _tts()  # male_voice=None
    assert cfg.voice_for("S1", gender="male").ref_text == "占位逐字稿"


def test_validate_rejects_empty_ref_text():
    with pytest.raises(ValueError):
        validate_voices(TTSConfig(ref_audio="refs/x.wav", ref_text="  "))
