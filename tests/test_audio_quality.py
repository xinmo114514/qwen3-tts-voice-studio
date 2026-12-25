import numpy as np
import torch

from qwen_tts.jobs.quality import (
    GenerationEndTracker,
    append_generation_tracker,
    assess_audio_quality,
    create_generation_end_tracker,
)


def _tone(duration_s=1.5, sr=24000):
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    return 0.1 * np.sin(2 * np.pi * 220 * t)


def test_detects_non_finite_and_near_silent_audio():
    assert "非有限" in assess_audio_quality(np.array([0.0, np.nan]), 24000, "你好。")
    assert "静音" in assess_audio_quality(np.zeros(2400, dtype=np.float32), 24000, "你好。")


def test_detects_obviously_short_audio_for_long_text():
    text = "这是一个足够长的中文文本，用于测试音频是否明显短于正常朗读。"
    assert "过短" in assess_audio_quality(_tone(0.2), 24000, text)


def test_allows_fast_but_plausible_audio_and_short_text():
    text = "这是一个足够长的中文文本，用于测试音频是否明显短于正常朗读。"
    assert assess_audio_quality(_tone(2.5), 24000, text) is None
    assert assess_audio_quality(_tone(0.1), 24000, "好。") is None


def test_detects_token_cap_only_when_end_marker_was_not_seen():
    wav = _tone(0.5)
    assert "上限" in assess_audio_quality(wav, 24000, "好。", generation_steps=64, max_new_tokens=64, eos_seen=False)
    assert assess_audio_quality(wav, 24000, "好。", generation_steps=64, max_new_tokens=64, eos_seen=True) is None


def test_generation_end_tracker_remembers_per_sample_eos():
    tracker = GenerationEndTracker(eos_token_id=99, batch_size=2)
    tracker(torch.tensor([[1, 99], [1, 2]]), None)
    tracker(torch.tensor([[1, 99, 3], [1, 2, 99]]), None)
    assert tracker.steps == 2
    assert tracker.eos_seen == [True, True]


def test_tracker_is_appended_without_dropping_existing_stopping_criteria():
    class TalkerConfig:
        codec_eos_token_id = 99

    class ModelConfig:
        talker_config = TalkerConfig()

    class Model:
        config = ModelConfig()

    class TTS:
        model = Model()

    existing = GenerationEndTracker(eos_token_id=98, batch_size=1)
    tracker = create_generation_end_tracker(TTS())
    original = {"stopping_criteria": [existing]}
    kwargs = append_generation_tracker(original, tracker)

    assert list(kwargs["stopping_criteria"]) == [existing, tracker]
    assert original["stopping_criteria"] == [existing]
