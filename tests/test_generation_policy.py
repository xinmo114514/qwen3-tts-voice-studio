import pytest

from qwen_tts.jobs import quality


class ModelDefaults:
    generate_defaults = {'do_sample': True, 'temperature': .9, 'repetition_penalty': 1.05, 'subtalker_temperature': .9}


@pytest.mark.parametrize('sampling,temperature,expected', [(True, .9, .7), (True, .5, .5), (False, .9, .9)])
def test_retry_preserves_defaults_and_only_caps_sampling_temperature(sampling, temperature, expected):
    original = {'do_sample': sampling, 'temperature': temperature, 'max_new_tokens': 64, 'subtalker_top_p': .85}
    resolved = quality.resolve_generation_kwargs(ModelDefaults(), original, quality_retry=True)
    assert resolved['temperature'] == expected
    assert resolved['repetition_penalty'] == 1.05
    assert resolved['subtalker_temperature'] == .9
    assert resolved['max_new_tokens'] == 64
    assert resolved['subtalker_top_p'] == .85
    assert original['temperature'] == temperature


def test_first_attempt_retains_checkpoint_defaults():
    resolved = quality.resolve_generation_kwargs(ModelDefaults(), {})
    assert resolved['temperature'] == .9
    assert resolved['repetition_penalty'] == 1.05


def test_generation_tracker_records_per_sample_finish_steps():
    import torch
    tracker = quality.GenerationEndTracker(99, 2)
    tracker(torch.tensor([[1, 99], [1, 2]]), None)
    tracker(torch.tensor([[1, 99, 0], [1, 2, 3]]), None)
    tracker(torch.tensor([[1, 99, 0, 0], [1, 2, 3, 99]]), None)
    assert tracker.sample_steps == [1, 3]
