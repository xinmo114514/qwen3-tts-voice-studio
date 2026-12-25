import numpy as np

from qwen_tts.cli.demo_cn import _generate_with_quality_retry, _split_by_newline, _wav_to_gradio_audio


def test_manual_long_lines_get_split_and_punctuation_only_lines_are_dropped():
    line = "这" * 310
    segments = _split_by_newline(line + "\n，，，\n第二行")
    assert len(segments) >= 3
    assert all("，，，" not in segment for segment in segments)
    assert segments[-1] == "第二行。"
    assert sum(len(segment.rstrip("。！？.!?…")) for segment in segments[:-1]) == 310


def test_direct_webui_generation_retries_quality_failure_once():
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        duration_s = 0.1 if len(calls) == 1 else 2.5
        sr = 24000
        samples = int(duration_s * sr)
        t = np.arange(samples, dtype=np.float32) / sr
        return [0.1 * np.sin(2 * np.pi * 220 * t)], sr

    text = "这是一个足够长的中文文本，用于测试音频是否明显短于正常朗读。"
    wav, sr = _generate_with_quality_retry(generate, text, {"temperature": 0.8})
    assert len(calls) == 2
    assert calls[0]["temperature"] == 0.8
    assert calls[1]["temperature"] == 0.7
    assert wav.size == 60000
    assert sr == 24000


def test_gradio_preview_preserves_absolute_level_instead_of_peak_normalizing():
    import gradio.processing_utils
    from qwen_tts.jobs.audio_io import float_to_pcm16
    wav = np.array([0, .05, -.1, .025], dtype=np.float32)
    sr, preview = _wav_to_gradio_audio(wav, 24000)
    assert preview.dtype == np.int16
    np.testing.assert_array_equal(gradio.processing_utils.convert_to_16_bit_wav(preview), float_to_pcm16(wav))
    assert sr == 24000
