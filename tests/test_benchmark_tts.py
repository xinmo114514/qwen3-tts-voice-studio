import numpy as np

from tools.benchmark_tts import summarize_runs, validate_wavs


def test_summarize_runs_uses_median_and_reports_rtf():
    result = summarize_runs(
        [
            {"wall_s": 3.0, "audio_s": 1.0, "peak_vram_gb": 4.0},
            {"wall_s": 1.0, "audio_s": 1.0, "peak_vram_gb": 3.0},
            {"wall_s": 2.0, "audio_s": 1.0, "peak_vram_gb": 5.0},
        ]
    )
    assert result["wall_s_median"] == 2.0
    assert result["audio_s_median"] == 1.0
    assert result["rtf_median"] == 2.0
    assert result["peak_vram_gb_max"] == 5.0


def test_validate_wavs_checks_count_rate_nonempty_and_finite():
    good = [np.zeros(100, dtype=np.float32), np.ones(80, dtype=np.float32)]
    assert validate_wavs(good, sample_rate=24000, expected_count=2)["valid"] is True

    bad = [np.array([0.0, np.nan], dtype=np.float32)]
    result = validate_wavs(bad, sample_rate=24000, expected_count=1)
    assert result["valid"] is False
    assert result["finite"] is False
