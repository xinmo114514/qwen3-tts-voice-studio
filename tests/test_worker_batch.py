import numpy as np
import pytest

from qwen_tts.jobs.audio_io import is_valid_wav
from qwen_tts.jobs.protocol import EVT_SEGMENT_DONE, EVT_SEGMENT_FAILED
from qwen_tts.jobs.worker import WorkerServer


class FakeTTS:
    def __init__(self, output_count=2):
        self.output_count = output_count
        self.calls = []

    def generate_voice_clone(self, **kwargs):
        self.calls.append(kwargs)
        wavs = [np.linspace(-0.2, 0.2, 2400, dtype=np.float32) for _ in range(self.output_count)]
        return wavs, 24000


def _command(tmp_path):
    return {
        "job_id": "job",
        "run_id": "run",
        "language": "Chinese",
        "prompt_source": {"ref_audio_path": "dummy", "ref_text": None, "x_vector_only": True},
        "params": {"max_new_tokens": 64},
        "segments": [
            {"index": 2, "text": "第二段。", "out_path": str(tmp_path / "0002.wav")},
            {"index": 3, "text": "第三段。", "out_path": str(tmp_path / "0003.wav")},
        ],
    }


def test_worker_batch_calls_model_once_and_writes_each_wav(tmp_path):
    server = WorkerServer()
    server.tts = FakeTTS(output_count=2)
    server.cached_prompts["ref:dummy:None:True"] = [object()]
    events = []
    server.emit = events.append

    server.handle_synth_batch(_command(tmp_path))

    assert len(server.tts.calls) == 1
    assert server.tts.calls[0]["text"] == ["第二段。", "第三段。"]
    assert server.tts.calls[0]["language"] == ["Chinese", "Chinese"]
    assert [event["index"] for event in events if event["event"] == EVT_SEGMENT_DONE] == [2, 3]
    assert is_valid_wav(tmp_path / "0002.wav")
    assert is_valid_wav(tmp_path / "0003.wav")


@pytest.mark.parametrize('batch', [False, True])
def test_worker_forwards_subtalker_parameters_and_reports_effective_settings(tmp_path, batch):
    server = WorkerServer()
    server.tts = FakeTTS(output_count=2 if batch else 1)
    server.tts.generate_defaults = {'temperature': .9, 'do_sample': True, 'top_k': 50}
    server.cached_prompts['ref:dummy:None:True'] = [object()]
    events = []
    server.emit = events.append
    cmd = _command(tmp_path)
    settings = {'subtalker_dosample': False, 'subtalker_temperature': .6, 'subtalker_top_p': .85, 'subtalker_top_k': 20}
    cmd['params'].update(settings)
    if batch:
        server.handle_synth_batch(cmd)
    else:
        cmd.update(cmd['segments'][0])
        cmd['attempt'] = 2
        cmd['quality_retry'] = True
        server.handle_synth_segment(cmd)
    for key, value in settings.items():
        assert server.tts.calls[0][key] == value
    if not batch:
        assert server.tts.calls[0]['temperature'] == .7
    diagnostics = [e for e in events if e['event'] == 'generation_attempt']
    assert len(diagnostics) == 1
    assert diagnostics[0]['params']['subtalker_temperature'] == .6
    assert 'stopping_criteria' not in diagnostics[0]['params']


def test_worker_batch_reports_output_count_mismatch(tmp_path):
    server = WorkerServer()
    server.tts = FakeTTS(output_count=1)
    server.cached_prompts["ref:dummy:None:True"] = [object()]
    events = []
    server.emit = events.append

    server.handle_synth_batch(_command(tmp_path))

    failures = [event for event in events if event["event"] == EVT_SEGMENT_FAILED]
    assert len(failures) == 1
    assert "批量输出数量不匹配" in failures[0]["error"]


def test_worker_batch_saves_valid_items_and_rejects_short_audio(tmp_path):
    class MixedQualityTTS(FakeTTS):
        def generate_voice_clone(self, **kwargs):
            wavs = []
            for text in kwargs["text"]:
                duration = 0.1 if "长文本" in text else 2.5
                t = np.arange(int(duration * 24000), dtype=np.float32) / 24000
                wavs.append(0.1 * np.sin(2 * np.pi * 220 * t))
            return wavs, 24000

    server = WorkerServer()
    server.tts = MixedQualityTTS(output_count=2)
    server.cached_prompts["ref:dummy:None:True"] = [object()]
    events = []
    server.emit = events.append
    command = _command(tmp_path)
    command["segments"][0]["text"] = "这是一段用于触发过短音频校验的长文本。"

    server.handle_synth_batch(command)

    done = [event["index"] for event in events if event["event"] == EVT_SEGMENT_DONE]
    failed = [event for event in events if event["event"] == EVT_SEGMENT_FAILED]
    assert done == [3]
    assert len(failed) == 1 and failed[0]["index"] == 2
    assert not (tmp_path / "0002.wav").exists()
    assert (tmp_path / "0003.wav").exists()


@pytest.mark.parametrize("mode", ["custom_voice", "voice_design"])
def test_worker_oneshot_retries_quality_failure_before_saving(tmp_path, mode):
    class RetryTTS:
        def __init__(self):
            self.calls = 0

        def generate_custom_voice(self, **kwargs):
            self.calls += 1
            duration = 0.1 if self.calls == 1 else 2.5
            t = np.arange(int(duration * 24000), dtype=np.float32) / 24000
            return [0.1 * np.sin(2 * np.pi * 220 * t)], 24000

        generate_voice_design = generate_custom_voice

    server = WorkerServer()
    server.tts = RetryTTS()
    events = []
    server.emit = events.append
    server.handle_synth_oneshot({
        "req_id": "retry",
        "mode": mode,
        "text": "这是一个足够长的中文文本，用于测试音频是否明显短于正常朗读。",
        "out_path": str(tmp_path / "oneshot.wav"),
        "gen_kwargs": {},
    })

    assert server.tts.calls == 2
    assert any(event["event"] == "oneshot_done" for event in events)
    assert (tmp_path / "oneshot.wav").exists()


def test_worker_oneshot_leaves_no_file_after_quality_retry_exhaustion(tmp_path):
    class SilentTTS:
        def __init__(self):
            self.calls = 0

        def generate_custom_voice(self, **kwargs):
            self.calls += 1
            return [np.zeros(2400, dtype=np.float32)], 24000

    server = WorkerServer()
    server.tts = SilentTTS()
    events = []
    server.emit = events.append
    out_path = tmp_path / "rejected.wav"
    server.handle_synth_oneshot({
        "req_id": "exhausted",
        "mode": "custom_voice",
        "text": "这是一个足够长的中文文本，用于测试音频是否明显短于正常朗读。",
        "out_path": str(out_path),
        "gen_kwargs": {},
    })

    assert server.tts.calls == 2
    assert any(event["event"] == "oneshot_failed" for event in events)
    assert not out_path.exists()


def test_worker_does_not_save_quality_failure(tmp_path):
    class SilentTTS(FakeTTS):
        def generate_voice_clone(self, **kwargs):
            return [np.zeros(2400, dtype=np.float32)], 24000

    server = WorkerServer()
    server.tts = SilentTTS(output_count=1)
    server.cached_prompts["ref:dummy:None:True"] = [object()]
    events = []
    server.emit = events.append
    command = _command(tmp_path)
    command["segments"] = command["segments"][:1]
    command["segments"][0]["out_path"] = str(tmp_path / "silent.wav")

    server.handle_synth_batch(command)

    assert not (tmp_path / "silent.wav").exists()
    assert any(event["event"] == EVT_SEGMENT_FAILED for event in events)


def test_empty_single_output_is_classified_as_quality_failure(tmp_path):
    server = WorkerServer()
    server.tts = FakeTTS(output_count=0)
    server.cached_prompts['ref:dummy:None:True'] = [object()]
    events = []
    server.emit = events.append
    cmd = _command(tmp_path)
    cmd.update(cmd['segments'][0])
    server.handle_synth_segment(cmd)
    failure = next(e for e in events if e['event'] == EVT_SEGMENT_FAILED)
    assert failure['error_type'] == 'AudioQualityError'
    assert not (tmp_path / '0002.wav').exists()
