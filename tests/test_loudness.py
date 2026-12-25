import numpy as np
import pytest

from qwen_tts.text_utils import merge_audio_segments
from qwen_tts.jobs.audio_io import merge_wav_files, read_wav_pcm16, write_wav_pcm16_atomic
from qwen_tts.jobs.store import TaskStore, compute_fingerprint


def tone(level_db=-21, duration=1.0, sr=24000):
    t = np.arange(int(sr * duration)) / sr
    return (10 ** (level_db / 20) * np.sqrt(2) * np.sin(2 * np.pi * 200 * t)).astype(np.float32)


def level(wav):
    return 20 * np.log10(np.sqrt(np.mean(np.asarray(wav, dtype=np.float64) ** 2)))


@pytest.mark.parametrize('input_db', [-26, -21, -16])
def test_reachable_loudness_hits_target_without_mutating_source(input_db):
    raw = tone(input_db)
    original = raw.copy()
    result = merge_audio_segments([raw], normalize_loudness=True)
    assert abs(level(result) + 21) < 0.5
    assert result.shape == raw.shape
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_allclose(result, raw * (10 ** ((-21-input_db)/20)), atol=1e-6)


def test_silence_does_not_change_gain_or_padding():
    raw = tone(-25)
    padded = np.concatenate([np.zeros(24000), raw, np.zeros(36000)]).astype(np.float32)
    result = merge_audio_segments([padded, raw], silence_ms=100, tail_silence_ms=120, normalize_loudness=True)
    first = result[24000:48000]
    second_start = len(padded) + 2400
    np.testing.assert_allclose(first, result[second_start:second_start+len(raw)], atol=1e-6)
    assert len(result) == len(padded) + 2400 + len(raw) + 2880
    assert np.count_nonzero(result[len(padded):second_start]) == 0
    assert np.count_nonzero(result[-2880:]) == 0


def test_gain_and_peak_are_bounded_and_short_silent_audio_is_finite():
    quiet = tone(-40)
    adjusted = merge_audio_segments([quiet], normalize_loudness=True)
    assert level(adjusted) - level(quiet) == pytest.approx(6, abs=.02)
    spiky = tone(-25)
    spiky[100] = .95
    adjusted = merge_audio_segments([spiky], normalize_loudness=True)
    assert np.max(np.abs(adjusted)) <= 10 ** (-1/20) + 1e-6
    for raw in [np.zeros(500, dtype=np.float32), tone(-25, duration=.007), np.array([], dtype=np.float32)]:
        result = merge_audio_segments([raw], normalize_loudness=True)
        assert len(result) == len(raw)
        assert np.isfinite(result).all()


def test_file_and_memory_merges_match_and_exports_never_modify_raw(tmp_path):
    paths = []
    for i, db in enumerate([-25, -17]):
        path = tmp_path / f'{i}.wav'
        write_wav_pcm16_atomic(path, tone(db), 24000)
        paths.append(path)
    originals = [p.read_bytes() for p in paths]
    decoded = [read_wav_pcm16(p)[0] for p in paths]
    expected = merge_audio_segments(decoded, silence_ms=100, tail_silence_ms=120, normalize_loudness=True)
    output = tmp_path / 'merged.wav'
    merge_wav_files(paths, output, silence_ms=100, normalize_loudness=True)
    actual, sr = read_wav_pcm16(output)
    np.testing.assert_allclose(actual, expected, atol=6e-5)
    first_export = output.read_bytes()
    merge_wav_files(paths, output, silence_ms=100, normalize_loudness=True)
    assert output.read_bytes() == first_export
    assert [p.read_bytes() for p in paths] == originals
    assert sr == 24000


def test_store_uses_saved_option_for_full_partial_and_legacy_exports(tmp_path):
    store = TaskStore(tmp_path)
    for enabled in [None, False, True]:
        params = {} if enabled is None else {'normalize_loudness': enabled}
        task = store.create_task(mode='voice_clone', text_raw='你好。', text_normalized='你好。', segments=['你好。'], params=params)
        segment = store.write_segment_wav(task, 0, tone(-25), 24000)
        original = segment.read_bytes()
        full, _ = store.finalize_completed_task(task, silence_ms=0, tail_silence_ms=0)
        partial, _, _ = store.export_partial_wav(task, silence_ms=0, tail_silence_ms=0)
        expected_db = -21 if enabled else -25
        assert level(read_wav_pcm16(full)[0]) == pytest.approx(expected_db, abs=.5)
        assert full.read_bytes() == partial.read_bytes()
        assert segment.read_bytes() == original


def test_option_changes_task_fingerprint():
    off = compute_fingerprint('voice_clone', '你好。', {'normalize_loudness': False})
    on = compute_fingerprint('voice_clone', '你好。', {'normalize_loudness': True})
    assert off != on
