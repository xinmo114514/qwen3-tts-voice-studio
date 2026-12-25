"""Reference persistence uses real disk I/O, independent of model inference."""

import json

import numpy as np
import pytest


@pytest.fixture
def store(tmp_path):
    from qwen_tts.cli.reference_memory import ReferenceMemoryStore
    return ReferenceMemoryStore(tmp_path / "reference_memory")


def test_empty_store_does_not_create_files(store):
    snapshot = store.load()
    assert snapshot.enabled is False
    assert snapshot.audio is None
    assert not store.root.exists()


def test_only_text_edits_reuse_audio_file(store):
    audio = np.full(2400, 0.2, dtype=np.float32), 24000
    store.save(audio, "原文字", False)
    first = next(store.root.glob("reference_*.wav"))
    modified = first.stat().st_mtime_ns
    store.save(audio, "更新的文字", True)
    assert list(store.root.glob("reference_*.wav")) == [first]
    assert first.stat().st_mtime_ns == modified
    snapshot = store.load()
    assert snapshot.ref_text == "更新的文字"
    assert snapshot.x_vector_only is True


def test_replacing_audio_keeps_only_current_copy(store):
    store.save((np.full(2400, 0.2, dtype=np.float32), 24000), "旧文字", False)
    store.save((np.full(2400, 0.4, dtype=np.float32), 16000), "新文字", False)
    assert len(list(store.root.glob("reference_*.wav"))) == 1
    snapshot = store.load()
    assert snapshot.audio[1] == 16000
    np.testing.assert_allclose(snapshot.audio[0], 0.4, atol=1e-4)
    assert snapshot.ref_text == "新文字"


def test_config_publish_failure_preserves_previous_pair(store, monkeypatch):
    store.save((np.full(2400, 0.2, dtype=np.float32), 24000), "旧文字", False)
    import qwen_tts.cli.reference_memory as module
    real_replace = module.os.replace

    def fail_config(source, dest):
        if str(dest).endswith("reference.json"):
            raise OSError("disk write failed")
        return real_replace(source, dest)

    monkeypatch.setattr(module.os, "replace", fail_config)
    with pytest.raises(OSError):
        store.save((np.full(2400, 0.4, dtype=np.float32), 24000), "新文字", True)
    snapshot = store.load()
    assert snapshot.ref_text == "旧文字"
    assert snapshot.x_vector_only is False
    np.testing.assert_allclose(snapshot.audio[0], 0.2, atol=1e-4)


def test_audio_paths_outside_store_are_rejected(store, tmp_path):
    store.root.mkdir()
    (store.root / "reference.json").write_text(json.dumps({
        "enabled": True, "audio_file": "../outside.wav",
        "ref_text": "旧文字", "x_vector_only": False,
    }), encoding="utf-8")
    snapshot = store.load()
    assert snapshot.audio is None
    assert snapshot.ref_text == ""
    assert "重新选择" in snapshot.message


@pytest.mark.parametrize("damage", ["broken", "truncated"])
def test_reselecting_same_audio_repairs_corrupt_cached_copy(store, damage):
    audio = np.full(2400, 0.2, dtype=np.float32), 24000
    store.save(audio, "参考文字", False)
    wav = next(store.root.glob("reference_*.wav"))
    wav.write_bytes(b"broken" if damage == "broken" else wav.read_bytes()[:144])
    assert store.load().audio is None
    store.save(audio, "参考文字", False)
    snapshot = store.load()
    assert snapshot.audio is not None
    assert snapshot.ref_text == "参考文字"
    np.testing.assert_allclose(snapshot.audio[0], 0.2, atol=1e-4)


def test_truncated_audio_reports_reselection_instead_of_restoring_short_clip(store):
    store.save((np.full(2400, 0.2, dtype=np.float32), 24000), "整段文字", False)
    wav = next(store.root.glob("reference_*.wav"))
    wav.write_bytes(wav.read_bytes()[:144])
    snapshot = store.load()
    assert snapshot.audio is None
    assert snapshot.ref_text == ""
    assert "重新选择" in snapshot.message


def test_pending_update_never_enables_a_disabled_store(store):
    audio = np.full(2400, 0.2, dtype=np.float32), 24000
    store.save(audio, "参考文字", False)
    store.disable()
    assert store.update(audio, "迟到的编辑", True) is False
    assert store.load().enabled is False
    assert store.load().audio is None


def test_update_changes_an_enabled_store_without_enabling_an_empty_store(store):
    audio = np.full(2400, 0.2, dtype=np.float32), 24000
    assert store.update(audio, "未开启的编辑", False) is False
    assert not store.root.exists()
    store.save(audio, "参考文字", False)
    assert store.update(audio, "新文字", True) is True
    assert store.load().ref_text == "新文字"
    assert store.load().x_vector_only is True
