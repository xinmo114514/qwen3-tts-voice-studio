# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""
InferenceManager for Qwen3 TTS.
Supervises the isolated worker subprocess, serializes GPU tasks,
monitors heartbeat progress, handles recovery, and orchestrates tasks.
"""

from __future__ import annotations

import collections
import datetime
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .audio_io import merge_wav_files, read_wav_pcm16
from ..text_utils import split_text_into_sentences
from .longform_speed import PAIRED, SENTENCE_PAIRS, SEQUENTIAL, plan_pairs, sentence_chunks
from .protocol import (
    CMD_LOAD_MODEL,
    CMD_MAKE_PROMPT,
    CMD_PING,
    CMD_SHUTDOWN,
    CMD_STOP,
    CMD_SYNTH_SEGMENT,
    CMD_SYNTH_BATCH,
    DEFAULT_LOAD_TIMEOUT_S,
    DEFAULT_MAX_RETRIES,
    DEFAULT_SEGMENT_TIMEOUT_S,
    DEFAULT_SILENCE_MS,
    DEFAULT_STALL_TIMEOUT_S,
    DEFAULT_STOP_GRACE_S,
    DEFAULT_TAIL_SILENCE_MS,
    EVT_MODEL_FAILED,
    EVT_MODEL_LOADED,
    EVT_MODEL_LOADING,
    EVT_PONG,
    EVT_PROMPT_DONE,
    EVT_PROMPT_FAILED,
    EVT_READY,
    EVT_SEGMENT_DONE,
    EVT_SEGMENT_FAILED,
    EVT_GENERATION_ATTEMPT,
    EVT_STAGE,
    EVT_STEP,
    EVT_STOPPED,
    PHASE_IDLE,
    PHASE_LOADING,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_PAUSED,
    STATUS_PENDING,
    STATUS_RUNNING,
    decode_json_line,
    encode_json_line,
    is_matching_event,
)
from .store import TaskRecord, TaskStore, get_default_jobs_root

CMD_SYNTH_ONESHOT = "synth_oneshot"
EVT_ONESHOT_DONE = "oneshot_done"
EVT_ONESHOT_FAILED = "oneshot_failed"


class WorkerHandle:
    """Encapsulates a running worker subprocess and its I/O threads."""

    def __init__(
        self,
        proc: subprocess.Popen,
        generation: int,
    ) -> None:
        self.proc = proc
        self.generation = generation
        self.event_queue: queue.Queue[Dict[str, Any]] = queue.Queue()
        self.stderr_tail: Deque[str] = collections.deque(maxlen=60)
        self.is_ready = threading.Event()
        self.is_loaded = threading.Event()
        self.load_error: Optional[str] = None
        self.capabilities: Dict[str, Any] = {}
        self.stdin_lock = threading.Lock()

        self._start_threads()

    def _start_threads(self) -> None:
        def _read_stdout():
            try:
                for line in self.proc.stdout:
                    evt = decode_json_line(line)
                    if evt:
                        evt_name = evt.get("event")
                        if evt_name == EVT_READY:
                            self.is_ready.set()
                        elif evt_name == EVT_MODEL_LOADED:
                            self.capabilities = evt.get("capabilities", {})
                            self.is_loaded.set()
                        elif evt_name == EVT_MODEL_FAILED:
                            self.load_error = evt.get("error", "未知模型加载错误")
                            self.is_loaded.set()
                        self.event_queue.put(evt)
            except Exception:
                pass
            finally:
                self.is_ready.set()
                self.is_loaded.set()

        def _read_stderr():
            try:
                for line in self.proc.stderr:
                    s = line.strip()
                    if s:
                        self.stderr_tail.append(s)
            except Exception:
                pass

        t_out = threading.Thread(target=_read_stdout, name=f"worker-{self.generation}-stdout", daemon=True)
        t_err = threading.Thread(target=_read_stderr, name=f"worker-{self.generation}-stderr", daemon=True)
        t_out.start()
        t_err.start()

    def send_command(self, cmd: Dict[str, Any]) -> None:
        """Send a JSON command line to the worker subprocess."""
        line = encode_json_line(cmd)
        with self.stdin_lock:
            if self.proc.poll() is None and self.proc.stdin:
                self.proc.stdin.write(line)
                self.proc.stdin.flush()

    def is_alive(self) -> bool:
        """Return True if the subprocess is currently running."""
        return self.proc.poll() is None

    def terminate_and_kill(self, grace_s: float = DEFAULT_STOP_GRACE_S) -> None:
        """Cooperatively terminate, wait up to grace_s, then forcefully kill."""
        if not self.is_alive():
            return

        try:
            self.proc.terminate()
        except Exception:
            pass

        t0 = time.time()
        while time.time() - t0 < grace_s:
            if not self.is_alive():
                break
            time.sleep(0.1)

        if self.is_alive():
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                else:
                    self.proc.kill()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=2.0)
            except Exception:
                pass


class InferenceManager:
    """
    Supervises the isolated worker subprocess, serializes GPU tasks,
    monitors heartbeat progress, handles recovery, and orchestrates tasks.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        dtype: Optional[str] = "auto",
        attn_implementation: Optional[str] = "auto",
        store: Optional[TaskStore] = None,
        stall_timeout_s: float = DEFAULT_STALL_TIMEOUT_S,
        segment_timeout_s: float = DEFAULT_SEGMENT_TIMEOUT_S,
        load_timeout_s: float = DEFAULT_LOAD_TIMEOUT_S,
        worker_cmd: Optional[List[str]] = None,
        batch_size: int = 6,
        warmup: bool = True,
    ) -> None:
        self.model_path = str(model_path)
        self.device = str(device)
        self.dtype = dtype
        self.attn_implementation = attn_implementation
        self.store = store or TaskStore(get_default_jobs_root())

        self.stall_timeout_s = float(stall_timeout_s)
        self.segment_timeout_s = float(segment_timeout_s)
        self.load_timeout_s = float(load_timeout_s)
        self.worker_cmd = worker_cmd
        self.batch_size = max(1, int(batch_size))
        self.warmup = bool(warmup)

        # Concurrency & Process lifecycle
        self.gpu_lock = threading.Lock()
        self.current_worker: Optional[WorkerHandle] = None
        self.worker_generation = 0
        self.capabilities: Dict[str, Any] = {}

        # Active Task execution state
        self.active_task_id: Optional[str] = None
        self.active_run_id: Optional[str] = None
        self.active_task: Optional[TaskRecord] = None
        self.repair_error: Optional[Tuple[str, str]] = None
        self.stop_requested = False
        self.task_thread: Optional[threading.Thread] = None

        # Live telemetry
        self.current_stage = PHASE_IDLE
        self.current_seg_index = 0
        self.current_step = 0
        self.current_seg_started = 0.0
        self.last_progress_time = 0.0
        self.last_error: Optional[str] = None
        self.status_message = "就绪"
        self.last_generation_diagnostics: List[Dict[str, Any]] = []

        # On manager initialization, reconcile leftover running tasks
        self.store.mark_stale_running_interrupted()

    def _spawn_worker(self) -> WorkerHandle:
        """Spawn a new worker subprocess."""
        self.worker_generation += 1
        repo_root = Path(__file__).resolve().parents[2]

        if self.worker_cmd:
            cmd = list(self.worker_cmd)
        else:
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "qwen_tts.jobs.worker",
            ]

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        curr_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_root};{curr_pp}" if curr_pp else str(repo_root)

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(repo_root),
            env=env,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

        handle = WorkerHandle(proc=proc, generation=self.worker_generation)
        # Importing torch/transformers through ``python -m qwen_tts.jobs.worker``
        # can exceed ten seconds on Windows before the worker emits READY.
        startup_timeout = min(max(self.load_timeout_s, 30.0), 120.0)
        if not handle.is_ready.wait(timeout=startup_timeout):
            handle.terminate_and_kill(1.0)
            raise RuntimeError(f"推理子进程未能正常启动 (PID {proc.pid})")

        return handle

    def ensure_worker_ready(self, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        """Ensure the worker process is running and the model is loaded."""
        timeout = timeout_s or self.load_timeout_s

        if self.current_worker and self.current_worker.is_alive() and self.current_worker.is_loaded.is_set():
            if not self.current_worker.load_error:
                return self.capabilities

        if self.current_worker and self.current_worker.is_alive():
            self.current_worker.terminate_and_kill(DEFAULT_STOP_GRACE_S)

        self.status_message = "正在启动推理进程并加载模型到 GPU..."
        self.current_stage = PHASE_LOADING
        self.current_worker = self._spawn_worker()

        self.current_worker.send_command({
            "cmd": CMD_LOAD_MODEL,
            "model_path": self.model_path,
            "device": self.device,
            "dtype": self.dtype,
            "attn_implementation": self.attn_implementation,
            "warmup": self.warmup,
        })

        if not self.current_worker.is_loaded.wait(timeout=timeout):
            err_tail = "\n".join(list(self.current_worker.stderr_tail)[-10:])
            self.current_worker.terminate_and_kill(DEFAULT_STOP_GRACE_S)
            self.current_worker = None
            raise TimeoutError(f"模型加载超时（超过 {int(timeout)} 秒）\n子进程输出:\n{err_tail}")

        if self.current_worker.load_error:
            err = self.current_worker.load_error
            err_tail = "\n".join(list(self.current_worker.stderr_tail)[-10:])
            self.current_worker.terminate_and_kill(DEFAULT_STOP_GRACE_S)
            self.current_worker = None
            raise RuntimeError(f"模型加载失败: {err}\n{err_tail}")

        self.capabilities = dict(self.current_worker.capabilities)
        self.status_message = "模型已就绪"
        self.current_stage = PHASE_IDLE
        return self.capabilities

    def _discard_worker(self, worker: WorkerHandle) -> None:
        """Retire an unresponsive worker before another GPU command is accepted."""
        try:
            worker.terminate_and_kill(DEFAULT_STOP_GRACE_S)
        finally:
            if self.current_worker is worker:
                self.current_worker = None

    def make_prompt_file(
        self,
        ref_audio_path: str,
        ref_text: Optional[str],
        x_vector_only: bool,
        out_path: str,
        timeout_s: float = 300.0,
    ) -> str:
        """Synchronously encode reference audio into a .pt prompt file via the worker."""
        with self.gpu_lock:
            self.ensure_worker_ready()
            assert self.current_worker is not None
            worker = self.current_worker

            worker.send_command({
                "cmd": CMD_MAKE_PROMPT,
                "ref_audio_path": str(ref_audio_path),
                "ref_text": ref_text,
                "x_vector_only": bool(x_vector_only),
                "out_path": str(out_path),
            })

            t0 = time.time()
            while time.time() - t0 < timeout_s:
                if not worker.is_alive():
                    raise RuntimeError("编码参考音频时推理进程异常退出")
                try:
                    evt = worker.event_queue.get(timeout=0.5)
                    evt_name = evt.get("event")
                    if evt_name == EVT_PROMPT_DONE:
                        return evt.get("out_path", str(out_path))
                    elif evt_name == EVT_PROMPT_FAILED:
                        raise RuntimeError(f"音色编码失败: {evt.get('error')}")
                except queue.Empty:
                    continue

            self._discard_worker(worker)
            raise TimeoutError(f"音色编码超时（超过 {int(timeout_s)} 秒）")

    def synth_oneshot_segment(
        self,
        mode: str,
        text: str,
        language: str = "Auto",
        speaker: Optional[str] = None,
        instruct: Optional[str] = None,
        gen_kwargs: Optional[Dict[str, Any]] = None,
        timeout_s: float = 300.0,
    ) -> Tuple[np.ndarray, int]:
        """One-shot synchronous segment synthesis for custom_voice or voice_design modes."""
        with self.gpu_lock:
            self.ensure_worker_ready()
            assert self.current_worker is not None
            worker = self.current_worker

            req_id = uuid.uuid4().hex[:8]
            self.last_generation_diagnostics = []
            repo_root = Path(__file__).resolve().parents[2]
            tmp_out = repo_root / "outputs" / f"oneshot_{req_id}.wav"

            worker.send_command({
                "cmd": CMD_SYNTH_ONESHOT,
                "req_id": req_id,
                "mode": mode,
                "text": text,
                "language": language,
                "speaker": speaker,
                "instruct": instruct,
                "out_path": str(tmp_out),
                "gen_kwargs": gen_kwargs or {},
            })

            t0 = time.time()
            try:
                while time.time() - t0 < timeout_s:
                    if not worker.is_alive():
                        raise RuntimeError("单段合成时推理子进程异常退出")
                    try:
                        evt = worker.event_queue.get(timeout=0.5)
                        if evt.get("req_id") == req_id:
                            if evt.get("event") == EVT_GENERATION_ATTEMPT:
                                self.last_generation_diagnostics.append({"attempt": evt.get("attempt"), "params": evt.get("params", {})})
                            elif evt.get("event") == EVT_ONESHOT_DONE:
                                wav, sr = read_wav_pcm16(evt["path"])
                                return wav, sr
                            elif evt.get("event") == EVT_ONESHOT_FAILED:
                                raise RuntimeError(f"合成失败: {evt.get('error')}")
                    except queue.Empty:
                        continue
                self._discard_worker(worker)
                raise TimeoutError("单段合成超时")
            finally:
                if tmp_out.is_file():
                    try:
                        tmp_out.unlink()
                    except OSError:
                        pass

    def request_stop(self, task_id: Optional[str] = None) -> str:
        """Cooperatively request the active task to stop and preserve results."""
        if not self.active_task_id:
            return "当前没有正在运行的任务"

        if task_id and task_id != self.active_task_id:
            return f"任务 {task_id} 当前未在运行"

        self.stop_requested = True
        if self.current_worker and self.current_worker.is_alive():
            self.current_worker.send_command({
                "cmd": CMD_STOP,
                "job_id": self.active_task_id,
                "run_id": self.active_run_id,
            })
        return "⏹️ 已发送停止指令，正在安全收尾保留已完成片段..."

    def start_task(self, task_id: str) -> bool:
        """Start executing a task asynchronously in a background thread."""
        task = self.store.load_task(task_id)
        if not task:
            raise ValueError(f"任务不存在: {task_id}")

        if not self.gpu_lock.acquire(blocking=False):
            raise RuntimeError(f"已有任务正在运行 ({self.active_task_id})，请稍候或点击停止")

        self.stop_requested = False
        self.last_error = None
        self.active_task_id = task_id
        self.active_task = task
        self.active_run_id = uuid.uuid4().hex[:8]

        t = threading.Thread(
            target=self._run_task_thread,
            args=(task_id,),
            name=f"task-exec-{task_id}",
            daemon=True,
        )
        self.task_thread = t
        t.start()
        return True

    @staticmethod
    def _prompt_source(task: TaskRecord, task_dir: Path) -> Dict[str, Any]:
        assets = task.input_assets
        if assets.get("prompt_file"):
            return {"prompt_path": str(task_dir / assets["prompt_file"])}
        if assets.get("ref_audio"):
            return {"ref_audio_path": str(task_dir / assets["ref_audio"]),
                    "ref_text": assets.get("ref_text"),
                    "x_vector_only": bool(assets.get("x_vector_only", False))}
        return {}

    def start_segment_repair(self, task_id: str, index: int, *, split: bool = False) -> None:
        """Regenerate a segment of a completed task without replacing its old files."""
        if not self.gpu_lock.acquire(blocking=False):
            raise RuntimeError("已有合成任务正在运行")
        try:
            task = self.store.load_task(task_id)
            if not task or task.status != STATUS_COMPLETED:
                raise ValueError("单段重生成只适用于已完成的任务")
            if not 0 <= index < task.total_segments:
                raise ValueError("片段编号超出范围")
            self.stop_requested = False
            self.last_error = None
            self.active_task_id = task_id
            self.active_task = task
            self.active_run_id = uuid.uuid4().hex
            self.repair_error = None
            self.task_thread = threading.Thread(
                target=self._repair_segment, args=(task, index, split), daemon=True,
            )
            self.task_thread.start()
        except Exception:
            self.active_task_id = self.active_task = self.active_run_id = None
            self.gpu_lock.release()
            raise

    def _repair_segment(self, task: TaskRecord, index: int, split: bool) -> None:
        try:
            task_dir = self.store.get_task_dir(task.task_id)
            seg = task.segments[index]
            seg.attempts += 1
            with tempfile.TemporaryDirectory(prefix="repair-", dir=task_dir) as temp:
                candidate = Path(temp) / "segment.wav"
                outcome, _, steps, error = self._generate_segment_attempt(
                    task, index, seg.attempts, self._prompt_source(task, task_dir),
                    candidate, quality_retry=True, split_retry=split,
                )
                if outcome != "done" or self.stop_requested:
                    raise RuntimeError(error or "重生成已停止")
                self.store.publish_segment_repair(task, index, candidate, steps)
            self.status_message = task.status_message
        except Exception as exc:
            self.last_error = f"单段重生成未替换原音频：{exc}"
            self.repair_error = (task.task_id, self.last_error)
            self.status_message = self.last_error
        finally:
            self.current_stage = PHASE_IDLE
            self.active_task_id = self.active_task = self.active_run_id = None
            self.gpu_lock.release()

    def _generate_segment_attempt(
        self, task: TaskRecord, index: int, attempt: int, prompt_source: Dict[str, Any],
        out_path: Path, *, quality_retry: bool, split_retry: bool,
        text: Optional[str] = None,
    ) -> Tuple[str, float, int, Optional[str]]:
        text = task.segments[index].text if text is None else text
        parts = (
            split_text_into_sentences(text, min(60, max(4, len(text) // 2)), 0)
            if split_retry else [text]
        )
        if len(parts) < 2:
            return self._run_single_segment(
                task, index, attempt, text, prompt_source, str(out_path), quality_retry,
            )
        total_steps = 0
        with tempfile.TemporaryDirectory(prefix="split-", dir=out_path.parent) as temp:
            paths = []
            for position, part in enumerate(parts):
                if self.stop_requested:
                    return "stopped", 0.0, total_steps, None
                path = Path(temp) / f"{position:04d}.wav"
                outcome, _, steps, error = self._run_single_segment(
                    task, index, attempt, part, prompt_source, str(path), quality_retry,
                )
                total_steps += steps
                if outcome != "done":
                    return outcome, 0.0, total_steps, error
                paths.append(path)
            if self.stop_requested:
                return "stopped", 0.0, total_steps, None
            _, _, duration = merge_wav_files(
                paths, out_path, silence_ms=min(150, int(task.params.get("silence_ms", DEFAULT_SILENCE_MS))),
                tail_silence_ms=0,
            )
        return "done", duration, total_steps, None

    def _run_adaptive_segments(self, task: TaskRecord, needed: Sequence[int], mode: str,
                               prompt_source: Dict[str, Any], task_dir: Path) -> Optional[bool]:
        """Return completed, paused, or None to resume with intact sequential segments."""
        texts: List[str] = []
        parents: List[int] = []
        slots_by_parent: Dict[int, List[int]] = {}
        for parent in needed:
            text = task.segments[parent].text
            parts = (sentence_chunks(text)
                     if mode == SENTENCE_PAIRS and task.params.get("do_auto_split", True) else [text])
            slots_by_parent[parent] = list(range(len(texts), len(texts) + len(parts)))
            texts.extend(parts)
            parents.extend([parent] * len(parts))

        completed: Dict[int, Tuple[float, int]] = {}
        batch_history: Dict[int, Dict[str, Any]] = {}
        with tempfile.TemporaryDirectory(prefix="speed-", dir=task_dir) as tmp:
            output_paths = [
                task_dir / "segments" / f"{parent:04d}.wav"
                if len(slots_by_parent[parent]) == 1 else Path(tmp) / f"{slot:04d}.wav"
                for slot, parent in enumerate(parents)
            ]

            def save_completed(slot: int, duration: float, steps: int) -> None:
                completed[slot] = (duration, steps)
                parent = parents[slot]
                siblings = slots_by_parent[parent]
                if not all(part in completed for part in siblings):
                    return
                path = task_dir / "segments" / f"{parent:04d}.wav"
                if len(siblings) > 1:
                    _, _, duration = merge_wav_files(
                        [output_paths[part] for part in siblings], path, silence_ms=0, tail_silence_ms=0,
                    )
                segment = task.segments[parent]
                segment.status = "done"
                segment.file = f"segments/{parent:04d}.wav"
                segment.duration_s = duration
                segment.steps = sum(completed[part][1] for part in siblings)
                segment.error = None
                self.store.save_manifest(task)

            for planned in plan_pairs(range(len(texts)), texts):
                if self.stop_requested:
                    break
                retry_slots = planned
                quality_failed = False
                tried_batch = len(planned) > 1
                if tried_batch:
                    for parent in set(parents[slot] for slot in planned):
                        task.segments[parent].status = STATUS_RUNNING
                        task.segments[parent].attempts += 1
                    self.store.save_manifest(task)
                    self.current_seg_index = parents[planned[0]]
                    self.current_step = 0
                    self.current_seg_started = self.last_progress_time = time.time()
                    outcome, results, error = self._run_segment_batch(
                        task, planned, prompt_source,
                        payload=[{"index": slot, "text": texts[slot], "out_path": str(output_paths[slot])}
                                 for slot in planned],
                        parent_indices=parents, batch_history=batch_history,
                    )
                    for slot, duration, steps in results:
                        save_completed(slot, duration, steps)
                    if outcome == "stopped" or self.stop_requested:
                        break
                    retry_slots = [slot for slot in planned if slot not in completed]
                    quality_failed = outcome == "quality_failed"
                    if outcome not in ("done", "quality_failed"):
                        task.batch_fallback = error or outcome
                        self.store.save_manifest(task)
                        if self.current_worker:
                            self._discard_worker(self.current_worker)
                        return None

                for slot in retry_slots:
                    parent = parents[slot]
                    seg = task.segments[parent]
                    seg.status = STATUS_RUNNING
                    quality_retry = quality_failed
                    split_retry = bool(batch_history.get(slot, {}).get("hit_token_limit"))
                    for attempt in range(2 if tried_batch else 1, DEFAULT_MAX_RETRIES + 2):
                        if self.stop_requested:
                            break
                        seg.attempts += 1
                        outcome, duration, steps, error = self._generate_segment_attempt(
                            task, parent, attempt, prompt_source, output_paths[slot],
                            text=texts[slot], quality_retry=quality_retry, split_retry=split_retry,
                        )
                        if outcome == "done":
                            save_completed(slot, duration, steps)
                            break
                        if outcome == "stopped" or self.stop_requested:
                            return False
                        seg.error = error
                        quality_retry = outcome == "quality_failed"
                        split_retry = quality_retry and self._last_attempt_hit_limit(seg)
                        if not quality_retry:
                            task.inference_failure = error or outcome
                            self.store.save_manifest(task)
                            if self.current_worker:
                                self._discard_worker(self.current_worker)
                    else:
                        self.last_error = seg.error
                        return False
        return not self.stop_requested and all(task.segments[index].status == "done" for index in needed)

    def _run_task_thread(self, task_id: str) -> None:
        """Background thread orchestrating task execution, retries, and watchdogs."""
        task = self.store.load_task(task_id)
        assert task is not None

        try:
            task.status = STATUS_RUNNING
            task.status_message = "正在准备模型与音色..."
            self.store.save_manifest(task)
            self.status_message = task.status_message

            self.ensure_worker_ready()

            needed_indices = self.store.verify_and_reconcile_segments(task)

            if not needed_indices:
                self.store.finalize_completed_task(task)
                self.status_message = task.status_message
                return

            task_dir = self.store.get_task_dir(task_id)
            silence_ms = int(task.params.get("silence_ms", DEFAULT_SILENCE_MS))
            tail_silence_ms = int(task.params.get("tail_silence_ms", DEFAULT_TAIL_SILENCE_MS))

            prompt_source = self._prompt_source(task, task_dir)

            batch_failed_indices = set()
            batch_quality_failed_indices = set()
            speed = task.params.get("longform_speed")
            if speed in (PAIRED, SENTENCE_PAIRS) and not task.batch_fallback:
                adaptive_result = self._run_adaptive_segments(task, needed_indices, speed, prompt_source, task_dir)
                if adaptive_result is False:
                    task.status = STATUS_PAUSED
                    task.status_message = f"任务已暂停，已保存 {task.done_count}/{task.total_segments} 段，可继续生成"
                    self.status_message = task.status_message
                    self.store.save_manifest(task)
                    return
                needed_indices = ([] if adaptive_result else
                                  self.store.verify_and_reconcile_segments(task))
            if speed not in (SEQUENTIAL, PAIRED, SENTENCE_PAIRS) and self.batch_size > 1 and len(needed_indices) > 1:
                remaining_indices: List[int] = []
                batches = [
                    needed_indices[pos:pos + self.batch_size]
                    for pos in range(0, len(needed_indices), self.batch_size)
                ]
                for batch_no, batch_indices in enumerate(batches):
                    if self.stop_requested:
                        remaining_indices.extend(batch_indices)
                        remaining_indices.extend(idx for batch in batches[batch_no + 1:] for idx in batch)
                        break

                    for batch_idx in batch_indices:
                        task.segments[batch_idx].status = STATUS_RUNNING
                        task.segments[batch_idx].attempts += 1
                    self.store.save_manifest(task)
                    self.status_message = (
                        f"🔊 正在批量合成第 {batch_indices[0] + 1}-"
                        f"{batch_indices[-1] + 1}/{task.total_segments} 段..."
                    )

                    outcome, results, err_msg = self._run_segment_batch(
                        task=task,
                        seg_indices=batch_indices,
                        prompt_source=prompt_source,
                    )
                    completed = set()
                    for done_idx, duration, steps in results:
                        completed.add(done_idx)
                        done_seg = task.segments[done_idx]
                        done_seg.status = "done"
                        done_seg.file = f"segments/{done_idx:04d}.wav"
                        done_seg.duration_s = duration
                        done_seg.steps = steps
                        done_seg.error = None
                    self.store.save_manifest(task)

                    if outcome == "stopped" or self.stop_requested:
                        task.status = STATUS_PAUSED
                        task.status_message = f"⏹️ 任务已停止，已完成 {task.done_count}/{task.total_segments} 段"
                        self.store.save_manifest(task)
                        self.status_message = task.status_message
                        return
                    if outcome == "done":
                        continue

                    failed_indices = [idx for idx in batch_indices if idx not in completed]
                    batch_failed_indices.update(failed_indices)
                    if outcome == "quality_failed":
                        batch_quality_failed_indices.update(failed_indices)
                    for failed_idx in failed_indices:
                        task.segments[failed_idx].status = STATUS_PENDING
                        task.segments[failed_idx].error = err_msg
                    remaining_indices.extend(failed_indices)
                    remaining_indices.extend(idx for batch in batches[batch_no + 1:] for idx in batch)
                    self.last_error = err_msg
                    self.status_message = "⚠️ 批量合成异常，正在降级为逐段重试..."
                    if outcome != "quality_failed":
                        if self.current_worker and self.current_worker.is_alive():
                            self.current_worker.terminate_and_kill(DEFAULT_STOP_GRACE_S)
                        self.current_worker = None
                        if not self.stop_requested:
                            self.ensure_worker_ready()
                    break

                needed_indices = remaining_indices

            for seg_idx in needed_indices:
                if self.stop_requested:
                    task.status = STATUS_PAUSED
                    task.status_message = f"⏹️ 任务已停止，已完成 {task.done_count}/{task.total_segments} 段"
                    self.store.save_manifest(task)
                    self.status_message = task.status_message
                    return

                seg = task.segments[seg_idx]
                seg.status = STATUS_RUNNING
                self.store.save_manifest(task)

                seg_out_path = task_dir / "segments" / f"{seg_idx:04d}.wav"
                max_attempts = 1 + DEFAULT_MAX_RETRIES
                attempts_this_run = 1 if seg_idx in batch_failed_indices else 0
                quality_retry = seg_idx in batch_quality_failed_indices
                split_retry = quality_retry and self._last_attempt_hit_limit(seg)
                success = False

                while attempts_this_run < max_attempts and not success:
                    if self.stop_requested:
                        break

                    seg.attempts += 1
                    attempts_this_run += 1
                    attempt = attempts_this_run
                    self.current_seg_index = seg_idx
                    self.current_step = 0
                    self.current_seg_started = time.time()
                    self.last_progress_time = time.time()

                    retry_str = f"（第 {attempt} 次尝试）" if attempt > 1 else ""
                    task.status_message = f"🔊 正在合成第 {seg_idx + 1}/{task.total_segments} 段 {retry_str}..."
                    self.status_message = task.status_message

                    outcome, duration, steps, err_msg = self._generate_segment_attempt(
                        task, seg_idx, attempt, prompt_source, seg_out_path,
                        quality_retry=quality_retry, split_retry=split_retry,
                    )

                    if outcome == "done":
                        seg.status = "done"
                        seg.file = f"segments/{seg_idx:04d}.wav"
                        seg.duration_s = duration
                        seg.steps = steps
                        seg.error = None
                        self.store.save_manifest(task)
                        success = True
                    elif outcome == "stopped":
                        task.status = STATUS_PAUSED
                        task.status_message = f"⏹️ 任务已停止，已完成 {task.done_count}/{task.total_segments} 段"
                        self.store.save_manifest(task)
                        self.status_message = task.status_message
                        return
                    else:
                        seg.error = err_msg
                        self.last_error = err_msg
                        if outcome != "quality_failed":
                            task.inference_failure = err_msg or outcome
                            self.store.save_manifest(task)
                        if self.stop_requested:
                            break

                        if attempt < max_attempts:
                            if outcome == "quality_failed":
                                quality_retry = True
                                split_retry = self._last_attempt_hit_limit(seg)
                                self.status_message = f"⚠️ 第 {seg_idx + 1} 段质量检查未通过，正在逐段重试..."
                                continue
                            quality_retry = False
                            self.status_message = f"⚠️ 第 {seg_idx + 1} 段合成异常 ({outcome})，正在自动重启推理进程并重试..."
                            if self.current_worker and self.current_worker.is_alive():
                                self.current_worker.terminate_and_kill(DEFAULT_STOP_GRACE_S)
                            self.current_worker = None
                            if self.stop_requested:
                                break
                            try:
                                self.ensure_worker_ready()
                            except Exception as re_err:
                                task.status = STATUS_PAUSED
                                task.status_message = f"❌ 重载模型失败: {re_err}"
                                self.store.save_manifest(task)
                                self.status_message = task.status_message
                                return
                        else:
                            task.status = STATUS_PAUSED
                            task.status_message = (
                                f"⚠️ 第 {seg_idx + 1} 段连续 2 次合成失败 ({outcome}: {err_msg})，"
                                f"任务已安全暂停，已保存前 {task.done_count} 段，可点击「继续/重试」手动重试"
                            )
                            self.store.save_manifest(task)
                            self.status_message = task.status_message
                            return

                if not success and self.stop_requested:
                    task.status = STATUS_PAUSED
                    task.status_message = f"⏹️ 任务已停止，已完成 {task.done_count}/{task.total_segments} 段"
                    self.store.save_manifest(task)
                    self.status_message = task.status_message
                    return

            self.status_message = "正在进行最终音频合并..."
            self.store.finalize_completed_task(
                task,
                silence_ms=silence_ms,
                tail_silence_ms=tail_silence_ms,
            )
            self.status_message = task.status_message

        except Exception as e:
            try:
                with (self.store.get_task_dir(task_id) / "error_traceback.log").open("a", encoding="utf-8") as log:
                    log.write(f"\n--- {datetime.datetime.now().isoformat(timespec='seconds')} ---\n")
                    log.write(traceback.format_exc())
            except OSError:
                pass
            task.status = STATUS_PAUSED
            task.status_message = f"❌ 任务出错中断: {type(e).__name__}: {e}，已完成片段已保留"
            self.last_error = str(e)
            self.store.save_manifest(task)
            self.status_message = task.status_message
        finally:
            self.current_stage = PHASE_IDLE
            self.active_task_id = None
            self.active_run_id = None
            self.active_task = None
            self.gpu_lock.release()

    def _record_generation_attempt(self, task: TaskRecord, event: Dict[str, Any]) -> None:
        """Persist effective settings for each affected segment, including retries."""
        indices = event.get("indices", [event.get("index", -1)])
        for idx in indices:
            if isinstance(idx, int) and 0 <= idx < len(task.segments):
                task.segments[idx].generation_attempts.append({
                    "run_id": event.get("run_id"),
                    "attempt": event.get("attempt", 1),
                    "params": dict(event.get("params", {})),
                })
        self.store.save_manifest(task)

    @staticmethod
    def _last_attempt_hit_limit(seg: Any) -> bool:
        return bool(seg.generation_attempts and seg.generation_attempts[-1].get("hit_token_limit"))

    def _record_generation_result(self, task: TaskRecord, event: Dict[str, Any]) -> None:
        updated = False
        for result in event.get("diagnostics", []):
            idx = result.get("index")
            if not isinstance(idx, int) or not 0 <= idx < task.total_segments:
                continue
            attempts = task.segments[idx].generation_attempts
            if attempts and attempts[-1]["run_id"] == event.get("run_id"):
                attempts[-1].update({
                    k: result[k] for k in ("generation_steps", "max_new_tokens", "eos_seen",
                                           "quality_error", "hit_token_limit") if k in result
                })
                updated = True
        if updated:
            self.store.save_manifest(task)

    def _run_single_segment(
        self,
        task: TaskRecord,
        seg_idx: int,
        attempt: int,
        text: str,
        prompt_source: Dict[str, Any],
        out_path: str,
        quality_retry: bool = False,
    ) -> Tuple[str, float, int, Optional[str]]:
        """
        Execute synthesis of one segment with the progress/stall watchdog.
        Returns (outcome, duration_s, step_count, error_message).
        """
        if self.stop_requested:
            return "stopped", 0.0, 0, None
        self.ensure_worker_ready()
        if self.stop_requested:
            return "stopped", 0.0, 0, None
        assert self.current_worker is not None
        worker = self.current_worker
        self.current_seg_index = seg_idx
        self.current_step = 0
        self.last_progress_time = self.current_seg_started = time.time()

        worker.send_command({
            "cmd": CMD_SYNTH_SEGMENT,
            "job_id": task.task_id,
            "run_id": self.active_run_id,
            "index": seg_idx,
            "attempt": attempt,
            "quality_retry": quality_retry,
            "text": text,
            "language": task.params.get("language", "Auto"),
            "prompt_source": prompt_source,
            "params": task.params,
            "out_path": out_path,
        })

        t_start = time.time()
        last_progress = time.time()
        steps = 0

        while True:
            now = time.time()

            if not worker.is_alive():
                err_tail = "\n".join(list(worker.stderr_tail)[-10:])
                return "worker_died", 0.0, steps, f"推理子进程崩溃或退出: {err_tail}"

            if self.stop_requested:
                worker.send_command({
                    "cmd": CMD_STOP,
                    "job_id": task.task_id,
                    "run_id": self.active_run_id,
                })
                t_stop_wait = time.time()
                while time.time() - t_stop_wait < DEFAULT_STOP_GRACE_S:
                    try:
                        evt = worker.event_queue.get(timeout=0.2)
                        if is_matching_event(evt, task.task_id, self.active_run_id):
                            if evt.get("event") == EVT_STOPPED:
                                return "stopped", 0.0, steps, None
                    except queue.Empty:
                        pass
                worker.terminate_and_kill(1.0)
                return "stopped", 0.0, steps, None

            # Watchdog 1: Continuous stall timeout
            if now - last_progress > self.stall_timeout_s:
                worker.send_command({
                    "cmd": CMD_STOP,
                    "job_id": task.task_id,
                    "run_id": self.active_run_id,
                })
                worker.terminate_and_kill(DEFAULT_STOP_GRACE_S)
                return "stalled", 0.0, steps, f"连续 {int(self.stall_timeout_s)} 秒无计算进展，判定为卡死"

            # Watchdog 2: Single segment hard wall-clock cap
            if now - t_start > self.segment_timeout_s:
                worker.send_command({
                    "cmd": CMD_STOP,
                    "job_id": task.task_id,
                    "run_id": self.active_run_id,
                })
                worker.terminate_and_kill(DEFAULT_STOP_GRACE_S)
                return "timeout", 0.0, steps, f"单段生成时间超出限制（{int(self.segment_timeout_s)} 秒）"

            try:
                evt = worker.event_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if not is_matching_event(evt, task.task_id, self.active_run_id):
                continue

            evt_name = evt.get("event")

            if evt_name == EVT_GENERATION_ATTEMPT:
                self._record_generation_attempt(task, evt)
                last_progress = time.time()
            elif evt_name == EVT_STAGE:
                self.current_stage = evt.get("stage", "")
                last_progress = time.time()
                self.last_progress_time = last_progress

            elif evt_name == EVT_STEP:
                steps = int(evt.get("steps", steps))
                self.current_step = steps
                last_progress = time.time()
                self.last_progress_time = last_progress

            elif evt_name == EVT_SEGMENT_DONE:
                self._record_generation_result(task, evt)
                dur = float(evt.get("duration_s", 0.0))
                steps = int(evt.get("steps", steps))
                return "done", dur, steps, None

            elif evt_name == EVT_STOPPED:
                return "stopped", 0.0, steps, None

            elif evt_name == EVT_SEGMENT_FAILED:
                self._record_generation_result(task, evt)
                err_msg = evt.get("error", "未知合成错误")
                outcome = "quality_failed" if evt.get("error_type") == "AudioQualityError" else "error"
                return outcome, 0.0, steps, err_msg

    def _run_segment_batch(
        self,
        task: TaskRecord,
        seg_indices: Sequence[int],
        prompt_source: Dict[str, Any],
        *,
        payload: Optional[List[Dict[str, Any]]] = None,
        parent_indices: Optional[Sequence[int]] = None,
        batch_history: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> Tuple[str, List[Tuple[int, float, int]], Optional[str]]:
        """Execute one model batch and collect one completion event per segment."""
        if self.stop_requested:
            return "stopped", [], None
        self.ensure_worker_ready()
        if self.stop_requested:
            return "stopped", [], None
        assert self.current_worker is not None
        worker = self.current_worker
        task_dir = self.store.get_task_dir(task.task_id)
        batch_payload = payload if payload is not None else [
            {
                "index": idx,
                "text": task.segments[idx].text,
                "out_path": str(task_dir / "segments" / f"{idx:04d}.wav"),
            }
            for idx in seg_indices
        ]
        if self.stop_requested:
            return "stopped", [], None
        worker.send_command({
            "cmd": CMD_SYNTH_BATCH,
            "job_id": task.task_id,
            "run_id": self.active_run_id,
            "attempt": max(task.segments[parent_indices[idx] if parent_indices is not None else idx].attempts
                           for idx in seg_indices),
            "segments": batch_payload,
            "language": task.params.get("language", "Auto"),
            "prompt_source": prompt_source,
            "params": task.params,
        })

        pending = set(int(idx) for idx in seg_indices)
        results: List[Tuple[int, float, int]] = []
        t_start = time.time()
        last_progress = t_start
        stop_started: Optional[float] = None

        def record_result(evt: Dict[str, Any]) -> None:
            if batch_history is None:
                self._record_generation_result(task, evt)
                return
            for diagnostic in evt.get("diagnostics", []):
                history = batch_history.get(diagnostic.get("index"))
                if history is not None:
                    history.update({k: v for k, v in diagnostic.items() if k != "index"})
            self.store.save_manifest(task)

        while pending:
            now = time.time()
            if not worker.is_alive():
                if self.stop_requested:
                    return "stopped", results, None
                err_tail = "\n".join(list(worker.stderr_tail)[-10:])
                return "worker_died", results, f"批量推理子进程退出: {err_tail}"
            if self.stop_requested:
                if stop_started is None:
                    stop_started = time.monotonic()
                    worker.send_command({"cmd": CMD_STOP, "job_id": task.task_id, "run_id": self.active_run_id})
                elif time.monotonic() - stop_started >= DEFAULT_STOP_GRACE_S:
                    self._discard_worker(worker)
                    return "stopped", results, None
            elif now - last_progress > self.stall_timeout_s:
                worker.terminate_and_kill(DEFAULT_STOP_GRACE_S)
                return "stalled", results, f"连续 {int(self.stall_timeout_s)} 秒无批量计算进展"
            if not self.stop_requested and now - t_start > self.segment_timeout_s:
                worker.terminate_and_kill(DEFAULT_STOP_GRACE_S)
                return "timeout", results, f"批量生成超过 {int(self.segment_timeout_s)} 秒"

            try:
                evt = worker.event_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not is_matching_event(evt, task.task_id, self.active_run_id):
                continue

            evt_name = evt.get("event")
            if evt_name == EVT_GENERATION_ATTEMPT:
                if parent_indices is None or batch_history is None:
                    self._record_generation_attempt(task, evt)
                else:
                    for slot in evt.get("indices", []):
                        batch_history[slot] = {
                            "run_id": evt["run_id"], "attempt": evt["attempt"],
                            "params": dict(evt["params"]), "speed_unit": slot,
                        }
                        task.segments[parent_indices[slot]].generation_attempts.append(batch_history[slot])
                    self.store.save_manifest(task)
                last_progress = time.time()
            elif evt_name in (EVT_STAGE, EVT_STEP):
                last_progress = time.time()
                self.last_progress_time = last_progress
                if evt_name == EVT_STAGE:
                    self.current_stage = evt.get("stage", "")
                else:
                    self.current_step = int(evt.get("steps", self.current_step))
            elif evt_name == EVT_SEGMENT_DONE:
                record_result(evt)
                idx = int(evt.get("index", -1))
                if idx in pending:
                    pending.remove(idx)
                    results.append((idx, float(evt.get("duration_s", 0.0)), int(evt.get("steps", 0))))
                    last_progress = time.time()
            elif evt_name == EVT_SEGMENT_FAILED:
                record_result(evt)
                if self.stop_requested:
                    self._discard_worker(worker)
                    return "stopped", results, None
                error = str(evt.get("error", "批量合成失败"))
                if payload is None and "out of memory" in error.lower() and len(seg_indices) > 1:
                    if worker.is_alive():
                        worker.terminate_and_kill(DEFAULT_STOP_GRACE_S)
                    self.current_worker = None
                    if self.stop_requested:
                        return "stopped", results, None
                    self.ensure_worker_ready()
                    next_size = 3 if len(seg_indices) > 3 else 1
                    resized_results = list(results)
                    completed = {item[0] for item in results}
                    retry_indices = [idx for idx in seg_indices if idx not in completed]
                    for pos in range(0, len(retry_indices), next_size):
                        if self.stop_requested:
                            return "stopped", resized_results, None
                        child_outcome, child_results, child_error = self._run_segment_batch(
                            task=task,
                            seg_indices=retry_indices[pos:pos + next_size],
                            prompt_source=prompt_source,
                        )
                        resized_results.extend(child_results)
                        if child_outcome != "done":
                            return child_outcome, resized_results, child_error
                    resized_results.sort(key=lambda item: item[0])
                    return "done", resized_results, None
                outcome = "quality_failed" if evt.get("error_type") == "AudioQualityError" else "failed"
                return outcome, results, error
            elif evt_name == EVT_STOPPED:
                return "stopped", results, None

        results.sort(key=lambda item: item[0])
        return "done", results, None

    def get_ui_snapshot(self, task_id: Optional[str] = None) -> Dict[str, Any]:
        """Produce a comprehensive, thread-safe status snapshot for the Gradio UI."""
        tid = task_id or self.active_task_id
        task = self.store.load_task(tid) if tid else None

        done = task.done_count if task else 0
        total = task.total_segments if task else 0
        pct = (float(done) / float(total)) if total > 0 else 0.0

        is_running = bool(self.active_task_id and self.active_task_id == tid)

        if is_running:
            elapsed = time.time() - self.current_seg_started if self.current_seg_started > 0 else 0.0
            stuck_s = time.time() - self.last_progress_time if self.last_progress_time > 0 else 0.0
            msg = (
                f"🔊 正在合成第 {self.current_seg_index + 1}/{total} 段\n"
                f"阶段: {self.current_stage} | 步数: {self.current_step} | 本段用时: {int(elapsed)}s | 距最近进展: {int(stuck_s)}s\n"
                f"已完成保存: {done}/{total} 段 ({int(pct * 100)}%)"
            )
        elif task:
            msg = f"{task.status_message}\n已完成保存: {done}/{total} 段 ({int(pct * 100)}%)"
            if self.repair_error and self.repair_error[0] == tid:
                msg += "\n" + self.repair_error[1]
        else:
            msg = self.status_message

        return {
            "task_id": tid,
            "status": task.status if task else STATUS_PENDING,
            "status_message": msg,
            "done_count": done,
            "total_count": total,
            "progress": pct,
            "is_running": is_running,
            "last_error": self.last_error or (task.last_error if task else None),
        }

