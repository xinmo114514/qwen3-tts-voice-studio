# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""
Unit and regression tests for TaskStore persistence, segment tracking,
atomic writes, reconciliation, and resume planning.
"""

import sys
import os
import shutil
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qwen_tts.jobs.store import (
    TaskStore,
    TaskRecord,
    compute_fingerprint,
)
from qwen_tts.jobs.protocol import (
    STATUS_PENDING,
    STATUS_RUNNING,
    STATUS_PAUSED,
    STATUS_INTERRUPTED,
    STATUS_COMPLETED,
    SEG_PENDING,
    SEG_DONE,
)
from qwen_tts.jobs.audio_io import is_valid_wav, wav_info


@pytest.fixture
def tmp_store(tmp_path):
    root = tmp_path / "voice_clone_jobs"
    return TaskStore(root=root)


def _make_dummy_wav(duration_s=0.2, sr=24000):
    t = np.linspace(0, duration_s, int(sr * duration_s), dtype=np.float32)
    return np.sin(2 * np.pi * 440 * t), sr


class TestTaskStore:
    def test_create_and_load_task(self, tmp_store):
        wav, sr = _make_dummy_wav(0.1)
        task = tmp_store.create_task(
            mode="voice_clone",
            text_raw="今天天气真好。\n明天去爬山吧。",
            text_normalized="今天天气真好。\n明天去爬山吧。",
            segments=["今天天气真好。", "明天去爬山吧。"],
            params={"language": "Auto", "silence_ms": 300},
            ref_audio_wav=wav,
            ref_audio_sr=sr,
            ref_text="测试参考音频",
            x_vector_only=False,
        )

        assert task.task_id != ""
        assert task.status == STATUS_PENDING
        assert task.total_segments == 2
        assert task.done_count == 0

        # Verify disk files
        task_dir = tmp_store.get_task_dir(task.task_id)
        assert (task_dir / "task.json").is_file()
        assert (task_dir / "inputs" / "text_raw.txt").is_file()
        assert (task_dir / "inputs" / "text_normalized.txt").is_file()
        assert (task_dir / "inputs" / "ref_audio.wav").is_file()

        # Reload
        loaded = tmp_store.load_task(task.task_id)
        assert loaded is not None
        assert loaded.task_id == task.task_id
        assert loaded.fingerprint == task.fingerprint
        assert len(loaded.segments) == 2

    def test_write_segment_atomic(self, tmp_store):
        task = tmp_store.create_task(
            mode="voice_clone",
            text_raw="第一句。第二句。",
            text_normalized="第一句。第二句。",
            segments=["第一句。", "第二句。"],
            params={"language": "Auto"},
        )

        wav1, sr = _make_dummy_wav(0.3)
        p1 = tmp_store.write_segment_wav(task, 0, wav1, sr, steps=45)
        assert is_valid_wav(p1)

        reloaded = tmp_store.load_task(task.task_id)
        assert reloaded.done_count == 1
        assert reloaded.segments[0].status == SEG_DONE
        assert reloaded.segments[0].steps == 45
        assert abs(reloaded.segments[0].duration_s - 0.3) < 0.02
        assert reloaded.segments[1].status == SEG_PENDING

    def test_reconcile_segments_detects_missing_and_corrupt(self, tmp_store):
        task = tmp_store.create_task(
            mode="voice_clone",
            text_raw="一。二。三。",
            text_normalized="一。二。三。",
            segments=["一。", "二。", "三。"],
            params={"language": "Auto"},
        )
        wav, sr = _make_dummy_wav(0.2)

        # Write segment 0 and 1
        tmp_store.write_segment_wav(task, 0, wav, sr)
        p1 = tmp_store.write_segment_wav(task, 1, wav, sr)

        assert tmp_store.load_task(task.task_id).done_count == 2

        # Corrupt segment 1 by truncating to 10 bytes
        p1.write_bytes(b"corrupted!")

        needed = tmp_store.verify_and_reconcile_segments(task)
        # Segment 1 was corrupted and segment 2 was never done
        assert 1 in needed
        assert 2 in needed
        assert 0 not in needed

        reloaded = tmp_store.load_task(task.task_id)
        assert reloaded.segments[0].status == SEG_DONE
        assert reloaded.segments[1].status == SEG_PENDING
        assert reloaded.segments[2].status == SEG_PENDING

    def test_mark_stale_running_interrupted(self, tmp_store):
        task = tmp_store.create_task(
            mode="voice_clone",
            text_raw="一句话。",
            text_normalized="一句话。",
            segments=["一句话。"],
            params={},
        )
        task.status = STATUS_RUNNING
        tmp_store.save_manifest(task)

        count = tmp_store.mark_stale_running_interrupted()
        assert count == 1

        reloaded = tmp_store.load_task(task.task_id)
        assert reloaded.status == STATUS_INTERRUPTED

    def test_truncated_wav_is_not_accepted_as_completed_audio(self, tmp_store):
        task = tmp_store.create_task(
            mode="voice_clone", text_raw="一句话。", text_normalized="一句话。",
            segments=["一句话。"], params={},
        )
        wav, sr = _make_dummy_wav(1.0)
        path = tmp_store.write_segment_wav(task, 0, wav, sr)
        path.write_bytes(path.read_bytes()[:144])

        assert is_valid_wav(path) is False
        assert tmp_store.verify_and_reconcile_segments(task) == [0]
        assert tmp_store.load_task(task.task_id).segments[0].status == SEG_PENDING
        with pytest.raises(ValueError, match="尚未完成"):
            tmp_store.finalize_completed_task(task)
        assert not (tmp_store.get_task_dir(task.task_id) / "combined.wav").exists()

    @pytest.mark.parametrize("task_id", [
        "", ".", "..", "../voice_clone_jobs_backup", "..\\voice_clone_jobs_backup",
        "nested/task", "nested\\task",
    ])
    def test_task_paths_reject_root_and_traversal(self, tmp_store, task_id):
        with pytest.raises(ValueError):
            tmp_store.get_task_dir(task_id)

    def test_delete_task_preserves_same_prefix_sibling(self, tmp_store):
        sibling = tmp_store.root.parent / "voice_clone_jobs_backup"
        sibling.mkdir()
        marker = sibling / "keep.txt"
        marker.write_text("keep", encoding="utf-8")

        with pytest.raises(ValueError):
            tmp_store.delete_task("../voice_clone_jobs_backup")
        assert marker.read_text(encoding="utf-8") == "keep"

    def test_partial_export_and_finalize(self, tmp_store):
        task = tmp_store.create_task(
            mode="voice_clone",
            text_raw="一。二。三。",
            text_normalized="一。二。三。",
            segments=["一。", "二。", "三。"],
            params={"silence_ms": 200, "tail_silence_ms": 100},
        )
        wav, sr = _make_dummy_wav(0.4)

        # Segment 0 and 1 done
        tmp_store.write_segment_wav(task, 0, wav, sr)
        tmp_store.write_segment_wav(task, 1, wav, sr)

        partial_path, count, p_dur = tmp_store.export_partial_wav(task, silence_ms=200, tail_silence_ms=100)
        assert count == 2
        assert is_valid_wav(partial_path)
        # 0.4 + 0.2 + 0.4 + 0.1 = 1.1s
        assert abs(p_dur - 1.1) < 0.05

        # Attempt finalize when segment 2 is pending should raise
        with pytest.raises(ValueError, match="尚未完成"):
            tmp_store.finalize_completed_task(task)

        # Complete segment 2
        tmp_store.write_segment_wav(task, 2, wav, sr)
        comb_path, c_dur = tmp_store.finalize_completed_task(task, silence_ms=200, tail_silence_ms=100)

        assert is_valid_wav(comb_path)
        # 3 * 0.4 + 2 * 0.2 + 0.1 = 1.7s
        assert abs(c_dur - 1.7) < 0.05

        reloaded = tmp_store.load_task(task.task_id)
        assert reloaded.status == STATUS_COMPLETED

    def test_fingerprint_deduplication(self, tmp_store):
        fp1 = compute_fingerprint(
            mode="voice_clone",
            text_normalized="这是相同的文本。",
            params={"language": "Auto", "silence_ms": 300},
            ref_audio_hash="hash123",
            ref_text="参考文字",
        )
        fp2 = compute_fingerprint(
            mode="voice_clone",
            text_normalized="这是相同的文本。",
            params={"language": "Auto", "silence_ms": 300},
            ref_audio_hash="hash123",
            ref_text="参考文字",
        )
        fp_diff_text = compute_fingerprint(
            mode="voice_clone",
            text_normalized="这是不同的文本！",
            params={"language": "Auto", "silence_ms": 300},
            ref_audio_hash="hash123",
            ref_text="参考文字",
        )
        fp_diff_param = compute_fingerprint(
            mode="voice_clone",
            text_normalized="这是相同的文本。",
            params={"language": "Auto", "silence_ms": 500},
            ref_audio_hash="hash123",
            ref_text="参考文字",
        )

        assert fp1 == fp2
        assert fp1 != fp_diff_text
        assert fp1 != fp_diff_param

        # Test resume matching
        task = tmp_store.create_task(
            mode="voice_clone",
            text_raw="测试断点续接文本",
            text_normalized="测试断点续接文本",
            segments=["测试断点续接文本"],
            params={"language": "Auto"},
        )
        task.status = STATUS_PAUSED
        tmp_store.save_manifest(task)

        match = tmp_store.find_resumable_task_by_fingerprint(task.fingerprint)
        assert match is not None
        assert match.task_id == task.task_id

    def test_delete_task(self, tmp_store):
        task = tmp_store.create_task(
            mode="voice_clone",
            text_raw="即将删除的任务",
            text_normalized="即将删除的任务",
            segments=["即将删除的任务"],
            params={},
        )
        task_id = task.task_id
        assert (tmp_store.root / task_id).is_dir()

        deleted = tmp_store.delete_task(task_id)
        assert deleted is True
        assert not (tmp_store.root / task_id).exists()
def test_merge_requires_every_segment_and_keeps_the_final_samples(tmp_path):
    from qwen_tts.jobs.audio_io import merge_wav_files, read_wav_pcm16, write_wav_pcm16_atomic

    first, last, output = (tmp_path / name for name in ("first.wav", "last.wav", "out.wav"))
    write_wav_pcm16_atomic(first, np.full(400, 0.1, dtype=np.float32), 8000)
    with pytest.raises(ValueError):
        merge_wav_files([first, last], output, silence_ms=0, tail_silence_ms=0)
    assert not output.exists()

    tail = np.tile(np.array([0.2, -0.3, 0.4], dtype=np.float32), 200)
    write_wav_pcm16_atomic(last, tail, 8000)
    frames, _, _ = merge_wav_files([first, last], output, silence_ms=10, tail_silence_ms=5)
    assert frames == 400 + 80 + 600 + 40
    actual, _ = read_wav_pcm16(output)
    saved_tail, _ = read_wav_pcm16(last)
    np.testing.assert_allclose(actual[-640:-40], saved_tail, atol=1 / 32768, rtol=0)
    assert not actual[-40:].any()
