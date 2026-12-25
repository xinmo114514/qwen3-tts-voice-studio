"""UI construction and callback contracts, without loading model weights."""

import json

import numpy as np
import pytest
import gradio.analytics

from qwen_tts.cli.demo_cn import (
    _card_heading, _extract_model_meta_from_config, _studio_header, build_demo,
)
from qwen_tts.jobs.manager import InferenceManager
from qwen_tts.jobs.store import TaskStore


@pytest.fixture
def make_demo(tmp_path):
    def factory(kind="base"):
        model_dir = tmp_path / kind
        model_dir.mkdir(exist_ok=True)
        (model_dir / "config.json").write_text(json.dumps({
            "tts_model_type": kind,
            "talker_config": {
                "codec_language_id": {"chinese": 1, "english": 2},
                "spk_id": {"vivian": 1},
            },
        }), encoding="utf-8")
        manager = InferenceManager(
            model_path=str(model_dir),
            store=TaskStore(tmp_path / (kind + "_jobs")),
            warmup=False,
        )
        return build_demo(ckpt=str(model_dir), manager=manager)

    return factory


def callbacks(demo):
    return {event.fn.__name__: event for event in demo.fns.values() if event.fn is not None}


def restored_reference(demo):
    result = callbacks(demo)["restore_reference"].fn()
    values = [item.get("value") if isinstance(item, dict) else item for item in result]
    if values[0] is not None:
        sr, wav = values[0]
        if np.issubdtype(wav.dtype, np.integer):
            values[0] = (sr, wav.astype(np.float32) / 32768)
    return tuple(values)


@pytest.mark.parametrize("kind", ["base", "custom_voice", "voice_design"])
def test_each_mode_has_studio_shell_and_loaded_local_styles(make_demo, kind):
    demo = make_demo(kind)
    assert demo.config["title"] == "Qwen3 TTS · 语音创作台"
    assert len(demo.config["css"]) > 1000
    assert "@import" not in demo.config["css"]
    html = [c["props"].get("value", "") for c in demo.config["components"] if c["type"] == "html"]
    assert any('class="tts-hero"' in value for value in html)
    cards = [c for c in demo.config["components"] if "tts-card" in c["props"].get("elem_classes", [])]
    assert len(cards) >= 2


def test_clone_layout_preserves_generation_inputs_and_task_events(make_demo):
    demo = make_demo()
    events = callbacks(demo)
    clone = events["run_voice_clone"]
    assert [type(c).__name__ for c in clone.inputs] == [
        "Audio", "Textbox", "Checkbox", "Textbox", "Dropdown",
        "Checkbox", "Checkbox", "Slider", "Slider", "Slider", "Slider", "Checkbox", "Dropdown",
    ]
    assert [c.value for c in clone.inputs[4:]] == ["Auto", True, True, 300, 6144, 180, 900, True, "sequential"]
    assert len(clone.outputs) == 3
    assert events["save_prompt"].inputs[0].type == "numpy"
    assert len(events["load_prompt_and_gen"].inputs) == 11
    assert clone.inputs[-2].label == "音量均衡"
    assert events["load_prompt_and_gen"].inputs[-2].label == "音量均衡"
    assert events["load_prompt_and_gen"].inputs[-1].value == "sequential"
    assert {"refresh_choices", "run_resume", "run_stop", "run_export", "run_delete", "on_tick"} <= events.keys()
    ticks = [event for event in demo.fns.values() if event.fn is not None and event.fn.__name__ == "on_tick"]
    assert len(ticks) == 2
    assert all(len(event.outputs) == 3 for event in ticks)
    assert {"segment_choices", "play_segment", "repair_segment"} <= events.keys()


def test_polling_does_not_replace_audio_when_revision_is_unchanged(tmp_path):
    from qwen_tts.cli.demo_cn import _completed_audio_for_tick
    from qwen_tts.jobs.audio_io import write_wav_pcm16_atomic
    from types import SimpleNamespace

    task = SimpleNamespace(combined={"file": "combined.wav"})
    path = tmp_path / "combined.wav"
    write_wav_pcm16_atomic(path, np.full(400, .2), 8000)
    audio, key = _completed_audio_for_tick(tmp_path, task, None)
    assert audio[0] == 8000 and len(audio[1]) == 400
    audio, same = _completed_audio_for_tick(tmp_path, task, key)
    assert audio == {"__type__": "update"}
    assert same == key
    repaired = tmp_path / "repaired.wav"
    write_wav_pcm16_atomic(repaired, np.full(800, .3), 8000)
    task.combined["file"] = repaired.name
    audio, new = _completed_audio_for_tick(tmp_path, task, key)
    assert audio[0] == 8000 and len(audio[1]) == 800
    assert new != key


def test_number_normalization_does_not_insert_mandarin_into_english():
    from qwen_tts.cli.demo_cn import _normalize_text

    assert _normalize_text("Sales grew by 12.05%.", True, "English") == "Sales grew by 12.05%."
    assert _normalize_text("Sales grew by 12.05%.", True, "Auto") == "Sales grew by 12.05%."
    assert _normalize_text("Sales增长12.05%。", True, "Auto") == "Sales增长百分之十二点零五。"


def test_studio_theme_builds_with_default_gradio_analytics(make_demo, monkeypatch):
    # Gradio compares the theme to built-in themes on this code path.
    # Disable only the network telemetry, not the real theme comparison.
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "True")
    monkeypatch.setattr(gradio.analytics, "initiated_analytics", lambda *args: None)
    assert make_demo().config["title"] == "Qwen3 TTS · 语音创作台"


@pytest.mark.parametrize("kind,callback_name,input_count", [
    ("custom_voice", "run_instruct", 6),
    ("voice_design", "run_voice_design", 5),
])
def test_other_modes_preserve_generation_bindings(make_demo, kind, callback_name, input_count):
    event = callbacks(make_demo(kind))[callback_name]
    assert len(event.inputs) == input_count
    assert len(event.outputs) == 2
    assert event.inputs[-1].value is True
    assert event.inputs[-1].label == "音量均衡"


@pytest.mark.parametrize("checkpoint,kind,callback_name", [
    ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "custom_voice", "run_instruct"),
    ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "voice_design", "run_voice_design"),
])
def test_remote_checkpoint_selects_matching_ui(tmp_path, monkeypatch, checkpoint, kind, callback_name):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "tts_model_type": kind,
        "talker_config": {
            "codec_language_id": {"chinese": 1, "english": 2},
            "spk_id": {"vivian": 1},
        },
    }), encoding="utf-8")

    def cached_config(model_id, filename, **kwargs):
        assert model_id == checkpoint
        assert filename == "config.json"
        return str(config_path)

    monkeypatch.setattr("transformers.utils.hub.cached_file", cached_config)
    manager = InferenceManager(checkpoint, store=TaskStore(tmp_path / "jobs"), warmup=False)
    demo = build_demo(ckpt=checkpoint, manager=manager)
    events = callbacks(demo)
    assert callback_name in events
    assert "run_voice_clone" not in events
    assert events[callback_name].inputs[1].choices == [
        ("Auto", "Auto"), ("Chinese", "Chinese"), ("English", "English"),
    ]
    if kind == "custom_voice":
        assert events[callback_name].inputs[2].choices == [("Vivian", "Vivian")]


def test_remote_config_lookup_failure_is_reported(monkeypatch):
    def failed_lookup(*args, **kwargs):
        raise OSError("config unavailable")

    monkeypatch.setattr("transformers.utils.hub.cached_file", failed_lookup)
    with pytest.raises(OSError, match="config unavailable"):
        _extract_model_meta_from_config("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")


def test_invalid_remote_config_is_reported_instead_of_guessing_base(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text("{invalid", encoding="utf-8")
    monkeypatch.setattr("transformers.utils.hub.cached_file", lambda *args, **kwargs: str(config))
    with pytest.raises(ValueError):
        _extract_model_meta_from_config("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")


def test_empty_input_and_empty_task_actions_still_return_feedback(make_demo):
    events = callbacks(make_demo())
    audio, message, _ = events["run_voice_clone"].fn(
        None, "", False, "", "Auto", True, True, 300, 6144, 180, 900,
    )
    assert audio is None
    assert "请输入" in message
    assert "请先选择" in events["run_delete"].fn(None)[1]
    assert events["run_export"].fn(None)[0] is None
    assert events["refresh_choices"].fn()["choices"] == []


def test_model_name_and_heading_are_rendered_as_text():
    header = _studio_header("base", 'bad<img src=x onerror="alert(1)">')
    assert "<img" not in header
    assert "&lt;img" in header
    heading = _card_heading("<script>", "<img>", "<b>")
    assert "<script>" not in heading
    assert "&lt;script&gt;" in heading
    assert "<img>" not in heading


def reference_audio(value=0.2):
    return 24000, np.full(2400, value, dtype=np.float32)


@pytest.mark.parametrize('enabled', [True, False])
def test_new_clone_and_prompt_tasks_persist_loudness_choice(make_demo, tmp_path, monkeypatch, enabled):
    started = []
    monkeypatch.setattr(InferenceManager, 'start_task', lambda self, task_id: started.append(task_id))
    events = callbacks(make_demo())
    events['run_voice_clone'].fn(reference_audio(), '参考文字', False, '你好。', 'Auto', True, True, 300, 6144, 180, 900, enabled, 'paired')
    prompt_file = tmp_path / 'prompt.pt'
    prompt_file.write_bytes(b'fixture')
    events['load_prompt_and_gen'].fn(str(prompt_file), '你好。', 'Auto', True, True, 300, 6144, 180, 900, enabled, 'sentence_pairs')
    assert len(started) == 2
    store = TaskStore(tmp_path / 'base_jobs')
    assert all(store.load_task(task_id).params['normalize_loudness'] is enabled for task_id in started)
    assert [store.load_task(task_id).params['longform_speed'] for task_id in started] == ['paired', 'sentence_pairs']


def test_reference_memory_defaults_to_empty_and_disabled(make_demo):
    demo = make_demo()
    events = callbacks(demo)
    audio, text, xvec, enabled, status = restored_reference(demo)
    assert audio is None
    assert text == ""
    assert xvec is False
    assert enabled is False
    checkbox = events["toggle_reference_memory"].inputs[-1]
    assert checkbox.value is False
    assert checkbox.label == "下次继续使用此参考音频和文本"


def test_reference_memory_survives_new_demo_and_keeps_xvector_setting(make_demo):
    events = callbacks(make_demo())
    events["toggle_reference_memory"].fn(reference_audio(), "参考文字", True, True)
    restored = restored_reference(make_demo())
    audio, text, xvec, enabled, status = restored
    assert audio[0] == 24000
    np.testing.assert_allclose(audio[1], 0.2, atol=1e-4)
    assert (text, xvec, enabled) == ("参考文字", True, True)


def test_reference_text_and_xvector_edits_are_remembered(make_demo):
    events = callbacks(make_demo())
    events["toggle_reference_memory"].fn(reference_audio(), "旧文字", False, True)
    events["remember_reference"].fn(reference_audio(), "新文字", True, True)
    assert restored_reference(make_demo())[1:4] == ("新文字", True, True)


def test_new_audio_clears_old_text_before_remembering(make_demo):
    events = callbacks(make_demo())
    events["toggle_reference_memory"].fn(reference_audio(), "旧文字", False, True)
    events["replace_reference_audio"].fn(reference_audio(0.4), False, True)
    restored = restored_reference(make_demo())
    np.testing.assert_allclose(restored[0][1], 0.4, atol=1e-4)
    assert restored[1] == ""
    events["remember_reference"].fn(reference_audio(0.4), "新音频文字", False, True)
    assert restored_reference(make_demo())[1] == "新音频文字"


def test_disabling_reference_memory_does_not_mutate_current_inputs(make_demo):
    events = callbacks(make_demo())
    events["toggle_reference_memory"].fn(reference_audio(), "参考文字", False, True)
    events["toggle_reference_memory"].fn(reference_audio(), "参考文字", False, False)
    assert len(events["toggle_reference_memory"].outputs) == 1
    events["remember_reference"].fn(reference_audio(), "之后的编辑", True, False)
    assert restored_reference(make_demo())[:4] == (None, "", False, False)


def test_clearing_reference_audio_removes_stale_text_and_audio(make_demo):
    events = callbacks(make_demo())
    events["toggle_reference_memory"].fn(reference_audio(), "旧文字", False, True)
    events["replace_reference_audio"].fn(None, False, True)
    restored = restored_reference(make_demo())
    assert restored[:4] == (None, "", False, True)


@pytest.mark.parametrize("damage", ["missing_audio", "broken_audio", "truncated_audio", "broken_config"])
def test_reference_memory_damage_is_reported_without_breaking_page(make_demo, tmp_path, damage):
    events = callbacks(make_demo())
    events["toggle_reference_memory"].fn(reference_audio(), "参考文字", False, True)
    root = tmp_path / "reference_memory"
    if damage == "broken_config":
        (root / "reference.json").write_text("{bad", encoding="utf-8")
    else:
        wav = next(root.glob("reference_*.wav"))
        if damage == "missing_audio":
            wav.unlink()
        elif damage == "truncated_audio":
            wav.write_bytes(wav.read_bytes()[:144])
        else:
            wav.write_bytes(b"broken")
    restored = restored_reference(make_demo())
    assert restored[0] is None
    assert restored[1] == ""
    assert "重新选择" in restored[-1]


def test_reference_memory_events_ignore_programmatic_restores(make_demo):
    demo = make_demo()
    events = callbacks(demo)
    names = {"toggle_reference_memory", "remember_reference", "replace_reference_audio"}
    for event_id, event in demo.fns.items():
        if event.fn is not None and event.fn.__name__ in names:
            dependency = next(d for d in demo.config["dependencies"] if d["id"] == event_id)
            assert all(trigger == "input" for _, trigger in dependency["targets"])
            assert event.concurrency_limit == 1
            assert event.concurrency_id == "reference_memory"
            assert dependency["trigger_mode"] == "multiple"
    restored_components = events["restore_reference"].outputs
    assert [type(c).__name__ for c in restored_components] == [
        "Audio", "Textbox", "Checkbox", "Checkbox", "Markdown",
    ]


def test_late_pending_save_does_not_reenable_memory_after_unchecking(make_demo):
    events = callbacks(make_demo())
    events["toggle_reference_memory"].fn(reference_audio(), "原文字", False, True)
    events["toggle_reference_memory"].fn(reference_audio(), "原文字", False, False)
    # This snapshot was captured while the checkbox was still checked.
    events["remember_reference"].fn(reference_audio(), "排队中的旧编辑", False, True)
    assert restored_reference(make_demo())[:4] == (None, "", False, False)


def test_audio_text_clear_is_frontend_only_not_a_delayed_backend_output(make_demo):
    demo = make_demo()
    events = callbacks(demo)
    replacement = events["replace_reference_audio"]
    assert [type(c).__name__ for c in replacement.outputs] == ["Markdown"]
    text = events["run_voice_clone"].inputs[1]
    reset = [event for event in demo.fns.values() if event.fn is None and event.outputs == [text]]
    assert len(reset) == 1
    assert reset[0].js


def test_reference_inputs_are_enabled_only_after_initial_restore(make_demo):
    events = callbacks(make_demo())
    restore = events["restore_reference"]
    assert all(component.interactive is False for component in restore.outputs[:4])
    result = restore.fn()
    assert all(update["interactive"] is True for update in result[:4])
