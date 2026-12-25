# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""
Automated regression tests for InferenceManager:
- normal task execution
- auto-retry once on transient segment failure
- failure on 3rd segment retains 1st and 2nd segments and pauses
- resume from 3rd segment
- stall watchdog killing and restarting worker
- cooperative stop and result retention
- single-GPU concurrency lock
"""

import os
import sys
import time
from pathlib import Path
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qwen_tts.jobs.store import TaskStore
from qwen_tts.jobs.manager import InferenceManager
import qwen_tts.jobs.manager as manager_module
from qwen_tts.jobs.protocol import (
    CMD_SYNTH_BATCH,
    STATUS_COMPLETED,
    STATUS_PAUSED,
    STATUS_RUNNING,
    SEG_DONE,
    SEG_FAILED,
    PHASE_GENERATING,
)
from qwen_tts.jobs.audio_io import is_valid_wav
from qwen_tts.jobs.audio_io import wav_info


@pytest.fixture
def manager_env(tmp_path):
    jobs_root = tmp_path / "voice_clone_jobs"
    store = TaskStore(root=jobs_root)

    fake_worker_script = Path(__file__).parent / "fake_worker.py"
    worker_cmd = [sys.executable, "-u", str(fake_worker_script)]

    mgr = InferenceManager(
        model_path="dummy_model",
        store=store,
        worker_cmd=worker_cmd,
        stall_timeout_s=2.0,     # Fast stall detection for tests
        segment_timeout_s=10.0,
        load_timeout_s=10.0,
    )

    yield mgr, store

    # Teardown: kill worker if alive
    mgr.stop_requested = True
    if mgr.current_worker and mgr.current_worker.is_alive():
        mgr.current_worker.terminate_and_kill(1.0)
    if mgr.task_thread:
        mgr.task_thread.join(timeout=10.0)
    if mgr.current_worker and mgr.current_worker.is_alive():
        mgr.current_worker.terminate_and_kill(1.0)


class TestInferenceManager:
    @pytest.mark.parametrize("mode", ["sequential", "paired", "sentence_pairs"])
    def test_speed_modes_keep_original_audio_order_and_pause(self, manager_env, mode, tmp_path, monkeypatch):
        import numpy as np
        from qwen_tts.jobs.audio_io import read_wav_pcm16

        mgr, store = manager_env
        mgr.batch_size = 1
        trace = tmp_path / "commands.txt"
        monkeypatch.setenv("QWEN_TTS_TEST_TRACE", str(trace))
        texts = ["甲" * 20 + "。", ("乙" * 44 + "。") * 3, "丙" * 21 + "。"]
        task = store.create_task("voice_clone", "\n".join(texts), "\n".join(texts), texts,
                                 {"longform_speed": mode, "silence_ms": 100, "tail_silence_ms": 0})
        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=12)
        job = store.load_task(task.task_id)
        assert job.status == STATUS_COMPLETED
        assert [s.text for s in job.segments] == texts
        expected = {"sequential": ["synth_segment:1"] * 3,
                    "paired": ["synth_batch:2", "synth_segment:1"],
                    "sentence_pairs": ["synth_batch:2", "synth_batch:2", "synth_segment:1"]}
        assert trace.read_text().splitlines() == expected[mode]
        path = store.get_task_dir(task.task_id)
        parts = [read_wav_pcm16(path / s.file)[0] for s in job.segments]
        assert len(parts[1]) == (14400 if mode == "sentence_pairs" else 4800)
        expected_wave = np.concatenate((parts[0], np.zeros(2400), parts[1], np.zeros(2400), parts[2]))
        actual, _ = read_wav_pcm16(path / "combined.wav")
        np.testing.assert_allclose(actual, expected_wave, atol=1 / 32768, rtol=0)

    def test_paired_oom_falls_back_to_singles_without_trying_further_batches(self, manager_env, tmp_path, monkeypatch):
        mgr, store = manager_env
        mgr.batch_size = 1
        trace = tmp_path / "commands.txt"
        monkeypatch.setenv("QWEN_TTS_TEST_TRACE", str(trace))
        texts = ["甲[OOM_GT_1]。", "乙" * 130 + "。", "丙丙丙丙丙丙丙丙丙丙。", "丁丁丁丁丁丁丁丁丁丁。"]
        task = store.create_task("voice_clone", "\n".join(texts), "\n".join(texts), texts,
                                 {"longform_speed": "paired"})
        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=14)
        job = store.load_task(task.task_id)
        assert job.status == STATUS_COMPLETED
        assert job.batch_fallback
        assert trace.read_text().splitlines() == ["synth_batch:2", *(["synth_segment:1"] * 4)]
        paths = [store.get_task_dir(task.task_id) / seg.file for seg in job.segments]
        assert [p.stat().st_mtime_ns for p in paths] == sorted(p.stat().st_mtime_ns for p in paths)

    def test_sentence_pairs_hardware_fallback_uses_original_unsplit_segment(self, manager_env):
        mgr, store = manager_env
        text = "甲[OOM_GT_1]，" + "乙" * 33 + "。" + ("丙" * 45 + "。") * 2
        task = store.create_task("voice_clone", text, text, [text], {"longform_speed": "sentence_pairs"})
        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=12)
        saved = store.load_task(task.task_id)
        assert saved.status == STATUS_COMPLETED and saved.batch_fallback
        assert wav_info(store.get_task_dir(task.task_id) / saved.segments[0].file)[0] == 4800

    def test_split_speed_cancel_and_resume_only_incomplete_original_segment(self, manager_env, monkeypatch):
        mgr, store = manager_env
        monkeypatch.setattr(manager_module, "DEFAULT_STOP_GRACE_S", 0.1)
        texts = ["开场白。" * 4, ("检查中[STALL_AFTER_FIRST]，" + "甲" * 32 + "。") + ("乙" * 50 + "。") * 2]
        task = store.create_task("voice_clone", "".join(texts), "".join(texts), texts,
                                 {"longform_speed": "sentence_pairs"})
        mgr.start_task(task.task_id)
        folder = store.get_task_dir(task.task_id)
        first = folder / "segments/0000.wav"
        deadline = time.monotonic() + 6
        while not list(folder.glob("speed-*/*.wav")) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert first.is_file()
        assert list(folder.glob("speed-*/*.wav"))
        mgr.request_stop(task.task_id)
        mgr.task_thread.join(timeout=5)
        paused = store.load_task(task.task_id)
        assert paused.status == STATUS_PAUSED and paused.done_count == 1
        assert not (folder / "segments/0001.wav").exists()
        previous_wav = first.stat().st_mtime_ns
        # The fake worker will reproduce a stall whenever it sees the marker.
        # Remove it from the pending input to exercise the same resume path.
        paused.segments[1].text = paused.segments[1].text.replace("[STALL_AFTER_FIRST]", "")
        store.save_manifest(paused)
        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=10)
        finished = store.load_task(task.task_id)
        assert finished.status == STATUS_COMPLETED
        assert first.stat().st_mtime_ns == previous_wav
        assert paused.segments[0].attempts == finished.segments[0].attempts

    def test_paired_token_limit_retries_failed_unit_only_and_keeps_next_batch(self, manager_env, tmp_path, monkeypatch):
        mgr, store = manager_env
        trace = tmp_path / "commands.txt"
        monkeypatch.setenv("QWEN_TTS_TEST_TRACE", str(trace))
        texts = ["触顶样本" + "甲" * 12 + "。" + "乙" * 17 + "。", "丙" * 35 + "。",
                 "丁" * 40 + "。", "戊" * 40 + "。"]
        task = store.create_task("voice_clone", "".join(texts), "".join(texts), texts,
                                 {"longform_speed": "paired"})
        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=12)
        saved = store.load_task(task.task_id)
        assert saved.status == STATUS_COMPLETED
        assert saved.batch_fallback is None
        assert trace.read_text().splitlines() == ["synth_batch:2", "synth_segment:1", "synth_segment:1", "synth_batch:2"]
        assert [s.attempts for s in saved.segments] == [2, 1, 1, 1]

    def test_token_limit_splits_only_failed_batch_segment(self, manager_env, tmp_path, monkeypatch):
        mgr, store = manager_env
        trace = tmp_path / "trace.txt"
        monkeypatch.setenv("QWEN_TTS_TEST_TRACE", str(trace))
        middle = "触顶样本这是一段故意写得很长的话。后面的句子应该完整读出来呢。"
        segments = ["第一段。", middle, "第三段。"]
        task = store.create_task(mode="voice_clone", text_raw="".join(segments),
                                 text_normalized="".join(segments), segments=segments, params={})
        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=20)
        saved = store.load_task(task.task_id)
        assert saved.status == STATUS_COMPLETED
        first_attempt = saved.segments[1].generation_attempts[0]
        assert first_attempt["eos_seen"] is False
        assert first_attempt["generation_steps"] == 32
        assert trace.read_text().splitlines() == ["synth_batch:3", "synth_segment:1", "synth_segment:1"]
        assert wav_info(store.get_task_dir(task.task_id) / saved.segments[1].file)[0] > 9600
        assert [seg.attempts for seg in saved.segments] == [1, 2, 1]

    def test_repair_completed_segment_publishes_new_audio_without_mutating_old_files(self, manager_env):
        mgr, store = manager_env
        segments = ["第一段。", "这段话需要重新朗读。后半句也不能遗漏呢。"]
        task = store.create_task(mode="voice_clone", text_raw="".join(segments),
                                 text_normalized="".join(segments), segments=segments, params={})
        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=20)
        old = store.load_task(task.task_id)
        folder = store.get_task_dir(task.task_id)
        before = {entry: (folder / entry).read_bytes()
                  for entry in [old.combined["file"], *(s.file for s in old.segments)]}
        mgr.start_segment_repair(task.task_id, 1, split=True)
        mgr.task_thread.join(timeout=20)
        new = store.load_task(task.task_id)
        assert new.status == STATUS_COMPLETED
        assert new.segments[0].file == old.segments[0].file
        assert new.segments[1].file != old.segments[1].file
        assert new.combined["file"] != old.combined["file"]
        assert wav_info(folder / new.segments[1].file)[0] > 9600
        assert before == {entry: (folder / entry).read_bytes() for entry in before}

    def test_repair_failure_after_first_subsegment_keeps_original_result(self, manager_env):
        mgr, store = manager_env
        text = "前半句可以正常生成。后段重生成必失败。"
        task = store.create_task(mode="voice_clone", text_raw=text, text_normalized=text,
                                 segments=[text], params={})
        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=20)
        old = store.load_task(task.task_id)
        folder = store.get_task_dir(task.task_id)
        original = (folder / old.combined["file"]).read_bytes()
        mgr.start_segment_repair(task.task_id, 0, split=True)
        mgr.task_thread.join(timeout=20)
        saved = store.load_task(task.task_id)
        assert saved.status == STATUS_COMPLETED
        assert saved.combined == old.combined
        assert saved.segments[0].file == old.segments[0].file
        assert (folder / saved.combined["file"]).read_bytes() == original
        assert "未替换原音频" in mgr.get_ui_snapshot(task.task_id)["status_message"]

    def test_batch_protocol_and_manager_default(self, manager_env):
        mgr, _ = manager_env
        assert CMD_SYNTH_BATCH == "synth_batch"
        assert mgr.batch_size == 6

    def test_manager_batches_tail_without_losing_segments(self, tmp_path, monkeypatch):
        store = TaskStore(root=tmp_path / "voice_clone_jobs")
        trace_path = tmp_path / "worker_trace.txt"
        monkeypatch.setenv("QWEN_TTS_TEST_TRACE", str(trace_path))
        fake_worker_script = Path(__file__).parent / "fake_worker.py"
        mgr = InferenceManager(
            model_path="dummy_model",
            store=store,
            worker_cmd=[sys.executable, "-u", str(fake_worker_script)],
            batch_size=3,
            stall_timeout_s=2.0,
            segment_timeout_s=10.0,
            load_timeout_s=10.0,
        )
        try:
            segments = [f"第{i}段。" for i in range(5)]
            task = store.create_task(
                mode="voice_clone",
                text_raw="".join(segments),
                text_normalized="".join(segments),
                segments=segments,
                params={"language": "Auto"},
            )

            mgr.start_task(task.task_id)
            mgr.task_thread.join(timeout=15.0)

            reloaded = store.load_task(task.task_id)
            assert reloaded.status == STATUS_COMPLETED
            assert reloaded.done_count == 5
            assert [segment.attempts for segment in reloaded.segments] == [1, 1, 1, 1, 1]
            assert trace_path.read_text(encoding="utf-8").splitlines() == [
                "synth_batch:3",
                "synth_batch:2",
            ]
            task_dir = store.get_task_dir(task.task_id)
            assert all(is_valid_wav(task_dir / "segments" / f"{i:04d}.wav") for i in range(5))
        finally:
            if mgr.current_worker and mgr.current_worker.is_alive():
                mgr.current_worker.terminate_and_kill(1.0)

    def test_manager_normal_execution(self, manager_env):
        mgr, store = manager_env
        task = store.create_task(
            mode="voice_clone",
            text_raw="第一段。第二段。第三段。",
            text_normalized="第一段。第二段。第三段。",
            segments=["第一段。", "第二段。", "第三段。"],
            params={"language": "Auto"},
        )

        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=15.0)

        reloaded = store.load_task(task.task_id)
        assert reloaded.status == STATUS_COMPLETED
        assert reloaded.done_count == 3
        task_dir = store.get_task_dir(task.task_id)
        assert is_valid_wav(task_dir / "combined.wav")

    def test_batch_oom_shrinks_from_six_to_three_then_one(self, tmp_path, monkeypatch):
        store = TaskStore(root=tmp_path / "voice_clone_jobs")
        trace_path = tmp_path / "oom_trace.txt"
        monkeypatch.setenv("QWEN_TTS_TEST_TRACE", str(trace_path))
        fake_worker_script = Path(__file__).parent / "fake_worker.py"
        mgr = InferenceManager(
            model_path="dummy_model",
            store=store,
            worker_cmd=[sys.executable, "-u", str(fake_worker_script)],
            batch_size=6,
            stall_timeout_s=2.0,
            segment_timeout_s=10.0,
            load_timeout_s=10.0,
        )
        try:
            segments = [f"第{i}段[OOM_GT_2]。" for i in range(6)]
            task = store.create_task(
                mode="voice_clone",
                text_raw="".join(segments),
                text_normalized="".join(segments),
                segments=segments,
                params={"language": "Auto"},
            )
            mgr.start_task(task.task_id)
            mgr.task_thread.join(timeout=20.0)

            reloaded = store.load_task(task.task_id)
            assert reloaded.status == STATUS_COMPLETED
            trace = trace_path.read_text(encoding="utf-8").splitlines()
            assert trace[0] == "synth_batch:6"
            assert "synth_batch:3" in trace
            assert "synth_batch:1" in trace
        finally:
            if mgr.current_worker and mgr.current_worker.is_alive():
                mgr.current_worker.terminate_and_kill(1.0)

    def test_manager_auto_retry_transient_failure(self, manager_env):
        mgr, store = manager_env
        # Segment 1 fails on first attempt, then succeeds on retry
        task = store.create_task(
            mode="voice_clone",
            text_raw="段落一。段落二[FAIL_ONCE]。段落三。",
            text_normalized="段落一。段落二[FAIL_ONCE]。段落三。",
            segments=["段落一。", "段落二[FAIL_ONCE]。", "段落三。"],
            params={"language": "Auto"},
        )

        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=20.0)

        reloaded = store.load_task(task.task_id)
        assert reloaded.status == STATUS_COMPLETED
        assert reloaded.done_count == 3
        # Segment 1 attempted twice
        assert reloaded.segments[1].attempts == 2


    def test_manager_retries_quality_failure_once_then_completes(self, manager_env):
        mgr, store = manager_env
        mgr.batch_size = 1
        mgr.ensure_worker_ready()
        original_worker = mgr.current_worker
        task = store.create_task(
            mode="voice_clone",
            text_raw="长文本[QUALITY_ONCE]。",
            text_normalized="长文本[QUALITY_ONCE]。",
            segments=["长文本[QUALITY_ONCE]。"],
            params={"language": "Auto"},
        )

        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=20.0)

        reloaded = store.load_task(task.task_id)
        assert reloaded.status == STATUS_COMPLETED
        assert reloaded.segments[0].attempts == 2
        assert mgr.current_worker is original_worker
        assert [entry['params']['temperature'] for entry in reloaded.segments[0].generation_attempts] == [.9, .7]

    def test_batch_quality_failure_only_retries_bad_segment_without_reload(self, manager_env, tmp_path, monkeypatch):
        mgr, store = manager_env
        trace = tmp_path / 'quality_trace.txt'
        monkeypatch.setenv('QWEN_TTS_TEST_TRACE', str(trace))
        mgr.ensure_worker_ready()
        original_worker = mgr.current_worker
        segments = ['第一段。', '第二段[QUALITY_ONCE]。', '第三段。']
        task = store.create_task(mode='voice_clone', text_raw=''.join(segments), text_normalized=''.join(segments), segments=segments, params={})
        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=20)
        reloaded = store.load_task(task.task_id)
        assert reloaded.status == STATUS_COMPLETED
        assert [seg.attempts for seg in reloaded.segments] == [1, 2, 1]
        assert mgr.current_worker is original_worker
        assert trace.read_text().splitlines() == ['synth_batch:3', 'synth_segment:1']
        assert [e['params']['temperature'] for e in reloaded.segments[1].generation_attempts] == [.9, .7]

    def test_manager_pauses_after_repeated_quality_failure(self, manager_env):
        mgr, store = manager_env
        mgr.batch_size = 1
        task = store.create_task(
            mode="voice_clone",
            text_raw="长文本[QUALITY_ALWAYS]。",
            text_normalized="长文本[QUALITY_ALWAYS]。",
            segments=["长文本[QUALITY_ALWAYS]。"],
            params={"language": "Auto"},
        )

        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=20.0)

        reloaded = store.load_task(task.task_id)
        assert reloaded.status == STATUS_PAUSED
        assert reloaded.segments[0].attempts == 2
        assert reloaded.done_count == 0
        segment_path = store.get_task_dir(task.task_id) / "segments" / "0000.wav"
        assert not is_valid_wav(segment_path)

        reloaded.segments[0].text = "质量问题修复后继续合成。"
        store.save_manifest(reloaded)
        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=20.0)

        resumed = store.load_task(task.task_id)
        assert resumed.status == STATUS_COMPLETED
        assert resumed.done_count == 1
        assert is_valid_wav(segment_path)

    def test_failure_on_3rd_segment_retains_1_and_2_and_pauses(self, manager_env):
        mgr, store = manager_env
        # Segment 0 and 1 normal; segment 2 permanently fails
        task = store.create_task(
            mode="voice_clone",
            text_raw="前两段正常。第二段正常。第三段彻底失败[FAIL_ALWAYS]。",
            text_normalized="前两段正常。第二段正常。第三段彻底失败[FAIL_ALWAYS]。",
            segments=["前两段正常。", "第二段正常。", "第三段彻底失败[FAIL_ALWAYS]。"],
            params={"language": "Auto"},
        )

        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=20.0)

        reloaded = store.load_task(task.task_id)
        assert reloaded.status == STATUS_PAUSED
        assert reloaded.done_count == 2
        assert reloaded.segments[0].status == SEG_DONE
        assert reloaded.segments[1].status == SEG_DONE
        assert reloaded.segments[2].status == SEG_FAILED or reloaded.segments[2].status != SEG_DONE
        assert "连续 2 次合成失败" in reloaded.status_message

        # Verify segments 0 and 1 WAV files exist and are valid on disk
        task_dir = store.get_task_dir(task.task_id)
        assert is_valid_wav(task_dir / "segments" / "0000.wav")
        assert is_valid_wav(task_dir / "segments" / "0001.wav")

        # Now test RESUME: fix segment 2 and continue
        reloaded.segments[2].text = "第三段修复后正常合成。"
        store.save_manifest(reloaded)

        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=20.0)

        resumed = store.load_task(task.task_id)
        assert resumed.status == STATUS_COMPLETED
        assert resumed.done_count == 3
        assert is_valid_wav(task_dir / "combined.wav")

    def test_manager_stall_recovery_kills_and_restarts(self, manager_env):
        mgr, store = manager_env
        mgr.stall_timeout_s = 1.0  # Trigger stall after 1s without progress

        task = store.create_task(
            mode="voice_clone",
            text_raw="第一段正常。第二段卡住[STALL]。",
            text_normalized="第一段正常。第二段卡住[STALL]。",
            segments=["第一段正常。", "第二段卡住[STALL]。"],
            params={"language": "Auto"},
        )

        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=25.0)

        reloaded = store.load_task(task.task_id)
        assert reloaded.status == STATUS_PAUSED
        assert reloaded.done_count == 1  # Segment 0 was saved before stall!
        assert "卡死" in reloaded.status_message

    def test_manager_cooperative_stop(self, manager_env):
        mgr, store = manager_env
        task = store.create_task(
            mode="voice_clone",
            text_raw="段落一。段落二。段落三。段落四。",
            text_normalized="段落一。段落二。段落三。段落四。",
            segments=["段落一。", "段落二。", "段落三。", "段落四。"],
            params={"language": "Auto"},
        )

        mgr.start_task(task.task_id)
        time.sleep(0.3)
        msg = mgr.request_stop(task.task_id)
        assert "停止指令" in msg

        mgr.task_thread.join(timeout=15.0)

        reloaded = store.load_task(task.task_id)
        assert reloaded.status == STATUS_PAUSED
        assert "已停止" in reloaded.status_message

    def test_single_gpu_concurrency_lock(self, manager_env):
        mgr, store = manager_env
        task1 = store.create_task(mode="voice_clone", text_raw="A", text_normalized="A", segments=["A"], params={})
        task2 = store.create_task(mode="voice_clone", text_raw="B", text_normalized="B", segments=["B"], params={})

        mgr.start_task(task1.task_id)
        with pytest.raises(RuntimeError, match="已有任务正在运行"):
            mgr.start_task(task2.task_id)

        mgr.task_thread.join(timeout=15.0)

    @pytest.mark.parametrize("stall_marker,expected_done", [("[STALL]", 0), ("[STALL_AFTER_FIRST]", 1)])
    def test_stalled_batch_stop_releases_gpu_without_reloading_model(
        self, manager_env, monkeypatch, stall_marker, expected_done,
    ):
        mgr, store = manager_env
        monkeypatch.setattr(manager_module, "DEFAULT_STOP_GRACE_S", 0.1)
        mgr.ensure_worker_ready()
        worker = mgr.current_worker
        generation = mgr.worker_generation
        task = store.create_task(
            mode="voice_clone", text_raw="一。二。", text_normalized="一。二。",
            segments=[f"一。{stall_marker}", "二。"], params={},
        )
        mgr.start_task(task.task_id)
        deadline = time.monotonic() + 5.0
        while mgr.current_stage != PHASE_GENERATING and time.monotonic() < deadline:
            time.sleep(0.01)
        assert mgr.current_stage == PHASE_GENERATING
        if expected_done:
            first_segment = store.get_task_dir(task.task_id) / "segments" / "0000.wav"
            while not first_segment.is_file() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert first_segment.is_file()

        mgr.request_stop(task.task_id)
        mgr.task_thread.join(timeout=1.5)

        assert not mgr.task_thread.is_alive()
        assert not worker.is_alive()
        assert mgr.worker_generation == generation
        paused = store.load_task(task.task_id)
        assert paused.status == STATUS_PAUSED
        assert paused.done_count == expected_done
        if expected_done:
            partial, count, _ = store.export_partial_wav(paused)
            assert count == 1
            assert is_valid_wav(partial)
        assert mgr.gpu_lock.acquire(blocking=False)
        mgr.gpu_lock.release()

    def test_oneshot_timeout_discards_worker_and_next_call_recovers(self, manager_env):
        mgr, _ = manager_env
        mgr.ensure_worker_ready()
        worker = mgr.current_worker

        with pytest.raises(TimeoutError):
            mgr.synth_oneshot_segment("custom_voice", "[STALL]", timeout_s=0.1)

        assert not worker.is_alive()
        assert mgr.current_worker is None
        wav, sr = mgr.synth_oneshot_segment("custom_voice", "你好。", timeout_s=3.0)
        assert sr == 24000
        assert wav.size == 4800
        assert mgr.current_worker is not worker

    def test_prompt_timeout_discards_worker_and_next_call_recovers(self, manager_env, tmp_path):
        mgr, _ = manager_env
        mgr.ensure_worker_ready()
        worker = mgr.current_worker
        out_path = tmp_path / "prompt.pt"

        with pytest.raises(TimeoutError):
            mgr.make_prompt_file("fixture.wav", "[STALL]", False, str(out_path), timeout_s=0.1)

        assert not worker.is_alive()
        assert mgr.current_worker is None
        assert mgr.make_prompt_file(
            "fixture.wav", "参考文字", False, str(out_path), timeout_s=3.0,
        ) == str(out_path)
        assert out_path.read_bytes() == b"prompt fixture"
        assert mgr.current_worker is not worker

    @pytest.mark.parametrize("batch_size,marker", [
        (6, "[OOM_GT_2]"), (6, "[FAIL_ONCE]"), (1, "[FAIL_ONCE]"),
    ])
    def test_stop_during_worker_retirement_skips_recovery(
        self, manager_env, monkeypatch, tmp_path, batch_size, marker,
    ):
        mgr, store = manager_env
        monkeypatch.setattr(manager_module, "DEFAULT_STOP_GRACE_S", 0.1)
        trace = tmp_path / "stop_recovery.txt"
        monkeypatch.setenv("QWEN_TTS_TEST_TRACE", str(trace))
        mgr.batch_size = batch_size
        mgr.ensure_worker_ready()
        generation = mgr.worker_generation
        worker = mgr.current_worker
        retire = worker.terminate_and_kill
        task = store.create_task(
            mode="voice_clone", text_raw="一。二。三。", text_normalized="一。二。三。",
            segments=[f"一。{marker}", "二。", "三。"], params={},
        )

        def stop_while_retiring(*args, **kwargs):
            mgr.request_stop(task.task_id)
            return retire(*args, **kwargs)

        monkeypatch.setattr(worker, "terminate_and_kill", stop_while_retiring)
        mgr.start_task(task.task_id)
        mgr.task_thread.join(timeout=10.0)

        assert not mgr.task_thread.is_alive()
        assert store.load_task(task.task_id).status == STATUS_PAUSED
        assert mgr.worker_generation == generation
        assert mgr.current_worker is None
        expected_command = "synth_segment:1" if batch_size == 1 else "synth_batch:3"
        assert trace.read_text(encoding="utf-8").splitlines() == [expected_command]

    def test_cancelled_batch_does_not_load_or_dispatch_worker(self, manager_env):
        mgr, store = manager_env
        mgr.stop_requested = True
        task = store.create_task(
            mode="voice_clone", text_raw="一。二。", text_normalized="一。二。",
            segments=["一。", "二。"], params={},
        )
        assert mgr._run_segment_batch(task, [0, 1], {}) == ("stopped", [], None)
        assert mgr.worker_generation == 0
        assert mgr.current_worker is None

    def test_stop_during_model_load_skips_batch_dispatch(self, manager_env, monkeypatch, tmp_path):
        mgr, store = manager_env
        trace = tmp_path / "stop_loading.txt"
        monkeypatch.setenv("QWEN_TTS_TEST_TRACE", str(trace))
        ready = mgr.ensure_worker_ready

        def stop_after_loading(*args, **kwargs):
            capabilities = ready(*args, **kwargs)
            mgr.stop_requested = True
            return capabilities

        monkeypatch.setattr(mgr, "ensure_worker_ready", stop_after_loading)
        task = store.create_task(
            mode="voice_clone", text_raw="一。二。", text_normalized="一。二。",
            segments=["一。", "二。"], params={},
        )
        assert mgr._run_segment_batch(task, [0, 1], {}) == ("stopped", [], None)
        assert not trace.exists()

def test_unexpected_task_error_preserves_traceback(manager_env, monkeypatch):
    mgr, store = manager_env
    task = store.create_task(mode='voice_clone', text_raw='测试', text_normalized='测试', segments=['测试'], params={})
    def fail():
        raise OSError(22, 'Invalid argument')
    monkeypatch.setattr(mgr, 'ensure_worker_ready', fail)
    mgr.start_task(task.task_id)
    mgr.task_thread.join(timeout=10)
    loaded = store.load_task(task.task_id)
    assert loaded.status == STATUS_PAUSED
    trace = (store.get_task_dir(task.task_id) / 'error_traceback.log').read_text(encoding='utf-8')
    assert 'Traceback (most recent call last)' in trace
    assert "OSError: [Errno 22] Invalid argument" in trace
    assert 'raise OSError' in trace
