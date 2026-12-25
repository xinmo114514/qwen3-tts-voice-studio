# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""
Isolated inference worker subprocess entrypoint.
Loads the Qwen3 TTS model on the designated device, communicates with the parent
process over stdin/stdout via JSON lines, and executes speech synthesis tasks.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .audio_io import read_wav_pcm16, write_wav_pcm16_atomic
from .prompt_io import load_prompt_payload, save_prompt_payload
from .quality import (
    AudioQualityError,
    assess_audio_quality,
    generation_diagnostics,
    create_generation_end_tracker,
    append_generation_tracker,
    GENERATION_DEFAULTS,
    generation_params,
    resolve_generation_kwargs,
)
from .protocol import (
    CMD_LOAD_MODEL,
    CMD_MAKE_PROMPT,
    CMD_PING,
    CMD_SHUTDOWN,
    CMD_STOP,
    CMD_SYNTH_SEGMENT,
    CMD_SYNTH_BATCH,
    EVT_LOG,
    EVT_GENERATION_ATTEMPT,
    EVT_MODEL_FAILED,
    EVT_MODEL_LOADED,
    EVT_MODEL_LOADING,
    EVT_PONG,
    EVT_PROMPT_DONE,
    EVT_PROMPT_FAILED,
    EVT_READY,
    EVT_SEGMENT_DONE,
    EVT_SEGMENT_FAILED,
    EVT_STAGE,
    EVT_STEP,
    EVT_STOPPED,
    PHASE_DECODING,
    PHASE_ENCODING_PROMPT,
    PHASE_GENERATING,
    decode_json_line,
    encode_json_line,
)

CMD_SYNTH_ONESHOT = "synth_oneshot"
EVT_ONESHOT_DONE = "oneshot_done"
EVT_ONESHOT_FAILED = "oneshot_failed"


class WorkerServer:
    """Manages the worker lifecycle, command execution, and step progress emission."""

    def __init__(self) -> None:
        self.out_lock = threading.Lock()
        self.cmd_queue: queue.Queue[Dict[str, Any]] = queue.Queue()
        self.stop_event = threading.Event()
        self.shutdown_event = threading.Event()

        self.tts: Any = None
        self.model_path: str = ""
        self.device: str = "cuda:0"
        self.cached_prompts: Dict[str, Any] = {}

    def emit(self, event_data: Dict[str, Any]) -> None:
        """Thread-safe write of a JSON event line to stdout."""
        line = encode_json_line(event_data)
        with self.out_lock:
            sys.stdout.write(line)
            sys.stdout.flush()

    def _start_reader_thread(self) -> None:
        """Dedicated background thread reading commands from stdin."""
        def _read_loop():
            while not self.shutdown_event.is_set():
                try:
                    line = sys.stdin.readline()
                    if not line:  # EOF (parent died or closed stdin)
                        self.shutdown_event.set()
                        self.stop_event.set()
                        break
                    cmd_obj = decode_json_line(line)
                    if not cmd_obj:
                        continue

                    cmd_name = cmd_obj.get("cmd")
                    if cmd_name == CMD_STOP:
                        # Cooperative stop signaled immediately
                        self.stop_event.set()
                    elif cmd_name == CMD_SHUTDOWN:
                        self.stop_event.set()
                        self.shutdown_event.set()
                        self.cmd_queue.put(cmd_obj)
                    else:
                        self.cmd_queue.put(cmd_obj)
                except Exception:
                    break

        t = threading.Thread(target=_read_loop, name="worker-stdin-reader", daemon=True)
        t.start()

    def handle_load_model(self, cmd: Dict[str, Any]) -> None:
        """Load Qwen3TTSModel into GPU memory."""
        self.model_path = cmd.get("model_path", "")
        self.device = cmd.get("device", "cuda:0")
        dtype_str = cmd.get("dtype")
        attn_impl = cmd.get("attn_implementation")
        warmup = bool(cmd.get("warmup", True))

        self.emit({"event": EVT_MODEL_LOADING, "model_path": self.model_path})
        t0 = time.time()

        try:
            import torch
            from ..inference.qwen3_tts_model import Qwen3TTSModel
            from ..runtime import resolve_runtime_options

            torch.set_grad_enabled(False)
            torch.set_num_threads(min(4, os.cpu_count() or 4))
            if torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True

            runtime = resolve_runtime_options(
                device=self.device,
                dtype=dtype_str or "auto",
                attention=attn_impl or "auto",
                torch_module=torch,
            )

            load_kwargs: Dict[str, Any] = {
                "device_map": self.device,
                "dtype": runtime.dtype,
                "attn_implementation": runtime.attention,
            }

            self.tts = Qwen3TTSModel.from_pretrained(
                pretrained_model_name_or_path=self.model_path,
                **load_kwargs,
            )

            model_kind = getattr(self.tts.model, "tts_model_type", "base")
            langs = []
            if callable(getattr(self.tts.model, "get_supported_languages", None)):
                langs = list(self.tts.model.get_supported_languages() or [])

            spks = []
            if callable(getattr(self.tts.model, "get_supported_speakers", None)):
                spks = list(self.tts.model.get_supported_speakers() or [])

            warmup_error = None
            if warmup and model_kind == "base":
                try:
                    sr = 24000
                    duration = 0.75
                    samples = np.arange(int(sr * duration), dtype=np.float32) / float(sr)
                    ref_wav = (0.05 * np.sin(2.0 * np.pi * 180.0 * samples)).astype(np.float32)
                    prompt = self.tts.create_voice_clone_prompt(
                        ref_audio=(ref_wav, sr),
                        ref_text=None,
                        x_vector_only_mode=True,
                    )
                    self.tts.generate_voice_clone(
                        text="你好。",
                        language="Chinese" if "chinese" in {str(x).lower() for x in langs} else "Auto",
                        voice_clone_prompt=prompt,
                        max_new_tokens=64,
                        do_sample=False,
                        subtalker_dosample=False,
                    )
                except Exception as warmup_exc:
                    warmup_error = f"{type(warmup_exc).__name__}: {warmup_exc}"

            load_dur = round(time.time() - t0, 2)
            self.emit({
                "event": EVT_MODEL_LOADED,
                "load_s": load_dur,
                "capabilities": {
                    "tts_model_type": model_kind,
                    "languages": langs,
                    "speakers": spks,
                    "dtype": runtime.dtype_name,
                    "attention": runtime.attention,
                    "capability": list(runtime.capability) if runtime.capability else None,
                    "warmup_error": warmup_error,
                },
            })
        except Exception as e:
            self.emit({
                "event": EVT_MODEL_FAILED,
                "error": str(e),
                "error_type": type(e).__name__,
            })

    def handle_make_prompt(self, cmd: Dict[str, Any]) -> None:
        """Build voice clone prompt from audio and save to disk."""
        ref_audio_path = cmd.get("ref_audio_path", "")
        ref_text = cmd.get("ref_text")
        x_vector_only = bool(cmd.get("x_vector_only", False))
        out_path = cmd.get("out_path", "")

        try:
            if not self.tts:
                raise RuntimeError("模型尚未加载")

            self.emit({"event": EVT_STAGE, "stage": PHASE_ENCODING_PROMPT})
            wav, sr = read_wav_pcm16(ref_audio_path)

            items = self.tts.create_voice_clone_prompt(
                ref_audio=(wav, sr),
                ref_text=(ref_text.strip() if ref_text else None),
                x_vector_only_mode=x_vector_only,
            )

            save_prompt_payload(items, out_path)
            self.emit({"event": EVT_PROMPT_DONE, "out_path": out_path})
        except Exception as e:
            self.emit({
                "event": EVT_PROMPT_FAILED,
                "error": str(e),
                "error_type": type(e).__name__,
            })

    def handle_synth_segment(self, cmd: Dict[str, Any]) -> None:
        """Synthesize a single text segment and atomically persist WAV."""
        job_id = cmd.get("job_id", "")
        run_id = cmd.get("run_id", "")
        index = int(cmd.get("index", 0))
        text = cmd.get("text", "")
        language = cmd.get("language", "Auto")
        prompt_source = cmd.get("prompt_source", {})
        params = cmd.get("params", {})
        out_path = cmd.get("out_path", "")

        self.stop_event.clear()

        try:
            if not self.tts:
                raise RuntimeError("模型尚未加载")

            items = None
            prompt_path = prompt_source.get("prompt_path")
            if prompt_path and Path(prompt_path).is_file():
                cache_key = f"path:{prompt_path}:{os.path.getmtime(prompt_path)}"
                if cache_key in self.cached_prompts:
                    items = self.cached_prompts[cache_key]
                else:
                    items = load_prompt_payload(prompt_path)
                    self.cached_prompts[cache_key] = items
            else:
                ref_audio_path = prompt_source.get("ref_audio_path")
                ref_text = prompt_source.get("ref_text")
                xvec = bool(prompt_source.get("x_vector_only", False))
                cache_key = f"ref:{ref_audio_path}:{ref_text}:{xvec}"
                if cache_key in self.cached_prompts:
                    items = self.cached_prompts[cache_key]
                else:
                    self.emit({
                        "event": EVT_STAGE,
                        "job_id": job_id,
                        "run_id": run_id,
                        "index": index,
                        "stage": PHASE_ENCODING_PROMPT,
                    })
                    wav, sr = read_wav_pcm16(ref_audio_path)
                    items = self.tts.create_voice_clone_prompt(
                        ref_audio=(wav, sr),
                        ref_text=(ref_text.strip() if ref_text else None),
                        x_vector_only_mode=xvec,
                    )
                    self.cached_prompts[cache_key] = items

            from transformers.generation.stopping_criteria import (
                StoppingCriteria,
                StoppingCriteriaList,
            )

            server_ref = self
            last_emit_time = [0.0]

            class ProgressCriteria(StoppingCriteria):
                def __init__(self):
                    super().__init__()
                    self.steps = 0

                def __call__(self, input_ids, scores, **kwargs) -> bool:
                    self.steps += 1
                    now = time.time()
                    if self.steps == 1 or (now - last_emit_time[0]) >= 0.5:
                        last_emit_time[0] = now
                        server_ref.emit({
                            "event": EVT_STEP,
                            "job_id": job_id,
                            "run_id": run_id,
                            "index": index,
                            "steps": self.steps,
                            "t": now,
                        })

                    if server_ref.stop_event.is_set():
                        return True
                    return False

            criteria = ProgressCriteria()
            tracker = create_generation_end_tracker(self.tts)
            stopping_list = StoppingCriteriaList(
                [criteria] + ([tracker] if tracker is not None else [])
            )

            gen_kwargs = {
                "max_new_tokens": int(params.get("max_new_tokens", 6144)),
                "stopping_criteria": stopping_list,
            }
            for k in GENERATION_DEFAULTS:
                if k in params and params[k] is not None:
                    gen_kwargs[k] = params[k]
            gen_kwargs = resolve_generation_kwargs(self.tts, gen_kwargs, quality_retry=bool(cmd.get("quality_retry", False)))
            self.emit({"event": EVT_GENERATION_ATTEMPT, "job_id": job_id, "run_id": run_id,
                       "index": index, "attempt": int(cmd.get("attempt", 1)), "params": generation_params(gen_kwargs)})

            self.emit({
                "event": EVT_STAGE,
                "job_id": job_id,
                "run_id": run_id,
                "index": index,
                "stage": PHASE_GENERATING,
            })

            wavs, sr = self.tts.generate_voice_clone(
                text=text,
                language=language,
                voice_clone_prompt=items,
                **gen_kwargs,
            )

            if self.stop_event.is_set():
                self.emit({
                    "event": EVT_STOPPED,
                    "job_id": job_id,
                    "run_id": run_id,
                    "index": index,
                })
                return

            self.emit({
                "event": EVT_STAGE,
                "job_id": job_id,
                "run_id": run_id,
                "index": index,
                "stage": PHASE_DECODING,
            })

            eos_seen = tracker.eos_seen[0] if tracker is not None else None
            steps = tracker.sample_steps[0] if tracker is not None else criteria.steps
            out_wav = wavs[0] if wavs else None
            quality_error = "模型没有返回音频" if not wavs else assess_audio_quality(
                out_wav,
                sr,
                text,
                generation_steps=steps,
                max_new_tokens=gen_kwargs["max_new_tokens"],
                eos_seen=eos_seen,
            )
            diagnostic = generation_diagnostics(index, steps, gen_kwargs["max_new_tokens"], eos_seen, quality_error)
            if quality_error:
                self.emit({"event": EVT_SEGMENT_FAILED, "job_id": job_id, "run_id": run_id,
                           "index": index, "error": quality_error, "error_type": "AudioQualityError",
                           "diagnostics": [diagnostic]})
                return
            write_wav_pcm16_atomic(out_path, out_wav, sr)
            duration_s = float(len(out_wav)) / float(sr)
            self.emit({
                "event": EVT_SEGMENT_DONE,
                "job_id": job_id,
                "run_id": run_id,
                "index": index,
                "path": str(out_path),
                "duration_s": duration_s,
                "sample_rate": sr,
                "steps": steps,
                "diagnostics": [diagnostic],
            })
        except Exception as e:
            if self.stop_event.is_set():
                self.emit({"event": EVT_STOPPED, "job_id": job_id, "run_id": run_id, "index": index})
            else:
                self.emit({
                    "event": EVT_SEGMENT_FAILED,
                    "job_id": job_id,
                    "run_id": run_id,
                    "index": index,
                    "error": str(e),
                    "error_type": type(e).__name__,
                })

    def handle_synth_batch(self, cmd: Dict[str, Any]) -> None:
        """Synthesize multiple text segments in one model call."""
        job_id = cmd.get("job_id", "")
        run_id = cmd.get("run_id", "")
        segments = list(cmd.get("segments") or [])
        language = cmd.get("language", "Auto")
        prompt_source = cmd.get("prompt_source", {})
        params = cmd.get("params", {})
        first_index = int(segments[0].get("index", 0)) if segments else 0
        self.stop_event.clear()

        try:
            if not self.tts:
                raise RuntimeError("模型尚未加载")
            if not segments:
                raise ValueError("批量合成至少需要一个片段")

            prompt_path = prompt_source.get("prompt_path")
            if prompt_path and Path(prompt_path).is_file():
                cache_key = f"path:{prompt_path}:{os.path.getmtime(prompt_path)}"
                items = self.cached_prompts.get(cache_key)
                if items is None:
                    items = load_prompt_payload(prompt_path)
                    self.cached_prompts[cache_key] = items
            else:
                ref_audio_path = prompt_source.get("ref_audio_path")
                ref_text = prompt_source.get("ref_text")
                xvec = bool(prompt_source.get("x_vector_only", False))
                cache_key = f"ref:{ref_audio_path}:{ref_text}:{xvec}"
                items = self.cached_prompts.get(cache_key)
                if items is None:
                    self.emit({
                        "event": EVT_STAGE,
                        "job_id": job_id,
                        "run_id": run_id,
                        "index": first_index,
                        "stage": PHASE_ENCODING_PROMPT,
                    })
                    wav, ref_sr = read_wav_pcm16(ref_audio_path)
                    items = self.tts.create_voice_clone_prompt(
                        ref_audio=(wav, ref_sr),
                        ref_text=(ref_text.strip() if ref_text else None),
                        x_vector_only_mode=xvec,
                    )
                    self.cached_prompts[cache_key] = items

            from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

            server_ref = self
            last_emit_time = [0.0]

            class BatchProgressCriteria(StoppingCriteria):
                def __init__(self):
                    super().__init__()
                    self.steps = 0

                def __call__(self, input_ids, scores, **kwargs) -> bool:
                    self.steps += 1
                    now = time.time()
                    if self.steps == 1 or now - last_emit_time[0] >= 0.5:
                        last_emit_time[0] = now
                        server_ref.emit({
                            "event": EVT_STEP,
                            "job_id": job_id,
                            "run_id": run_id,
                            "index": first_index,
                            "indices": [int(item["index"]) for item in segments],
                            "steps": self.steps,
                            "t": now,
                        })
                    return server_ref.stop_event.is_set()

            criteria = BatchProgressCriteria()
            tracker = create_generation_end_tracker(self.tts, batch_size=len(segments))
            gen_kwargs = {
                "max_new_tokens": int(params.get("max_new_tokens", 6144)),
                "stopping_criteria": StoppingCriteriaList(
                    [criteria] + ([tracker] if tracker is not None else [])
                ),
            }
            for key in GENERATION_DEFAULTS:
                if key in params and params[key] is not None:
                    gen_kwargs[key] = params[key]
            gen_kwargs = resolve_generation_kwargs(self.tts, gen_kwargs)
            self.emit({"event": EVT_GENERATION_ATTEMPT, "job_id": job_id, "run_id": run_id,
                       "indices": [int(item["index"]) for item in segments], "attempt": int(cmd.get("attempt", 1)),
                       "params": generation_params(gen_kwargs)})

            self.emit({
                "event": EVT_STAGE,
                "job_id": job_id,
                "run_id": run_id,
                "index": first_index,
                "stage": PHASE_GENERATING,
            })
            wavs, sr = self.tts.generate_voice_clone(
                text=[str(item.get("text", "")) for item in segments],
                language=[language] * len(segments),
                voice_clone_prompt=items,
                **gen_kwargs,
            )
            if self.stop_event.is_set():
                self.emit({"event": EVT_STOPPED, "job_id": job_id, "run_id": run_id, "index": first_index})
                return
            if len(wavs) != len(segments):
                raise RuntimeError(f"批量输出数量不匹配: expected={len(segments)}, actual={len(wavs)}")

            self.emit({
                "event": EVT_STAGE,
                "job_id": job_id,
                "run_id": run_id,
                "index": first_index,
                "stage": PHASE_DECODING,
            })
            quality_failures = []
            failed_diagnostics = []
            eos_seen_flags = tracker.eos_seen if tracker is not None else [None] * len(segments)
            sample_steps = tracker.sample_steps if tracker is not None else [criteria.steps] * len(segments)
            for position, (item, out_wav) in enumerate(zip(segments, wavs)):
                index = int(item["index"])
                out_path = str(item["out_path"])
                quality_error = assess_audio_quality(
                    out_wav,
                    sr,
                    str(item.get("text", "")),
                    generation_steps=sample_steps[position],
                    max_new_tokens=gen_kwargs["max_new_tokens"],
                    eos_seen=eos_seen_flags[position],
                )
                diagnostic = generation_diagnostics(
                    index, sample_steps[position], gen_kwargs["max_new_tokens"],
                    eos_seen_flags[position], quality_error,
                )
                if quality_error:
                    quality_failures.append((index, quality_error))
                    failed_diagnostics.append(diagnostic)
                    continue
                write_wav_pcm16_atomic(out_path, out_wav, sr)
                self.emit({
                    "event": EVT_SEGMENT_DONE,
                    "job_id": job_id,
                    "run_id": run_id,
                    "index": index,
                    "path": out_path,
                    "duration_s": float(len(out_wav)) / float(sr),
                    "sample_rate": sr,
                    "steps": sample_steps[position],
                    "diagnostics": [diagnostic],
                })
            if quality_failures:
                failed_indices = [index for index, _ in quality_failures]
                details = "; ".join(
                    f"第 {index + 1} 段：{reason}" for index, reason in quality_failures
                )
                self.emit({
                    "event": EVT_SEGMENT_FAILED,
                    "job_id": job_id,
                    "run_id": run_id,
                    "index": failed_indices[0],
                    "indices": failed_indices,
                    "error": f"音频质量检查未通过：{details}",
                    "error_type": "AudioQualityError",
                    "diagnostics": failed_diagnostics,
                })
        except Exception as e:
            if self.stop_event.is_set():
                self.emit({"event": EVT_STOPPED, "job_id": job_id, "run_id": run_id, "index": first_index})
            else:
                self.emit({
                    "event": EVT_SEGMENT_FAILED,
                    "job_id": job_id,
                    "run_id": run_id,
                    "index": first_index,
                    "error": str(e),
                    "error_type": type(e).__name__,
                })

    def handle_synth_oneshot(self, cmd: Dict[str, Any]) -> None:
        """Handle synchronous one-shot synthesis for custom_voice or voice_design modes."""
        req_id = cmd.get("req_id", "")
        mode = cmd.get("mode", "custom_voice")
        text = cmd.get("text", "")
        language = cmd.get("language", "Auto")
        speaker = cmd.get("speaker")
        instruct = cmd.get("instruct")
        out_path = cmd.get("out_path", "")
        gen_kwargs = cmd.get("gen_kwargs", {})

        try:
            if not self.tts:
                raise RuntimeError("模型尚未加载")
            max_new_tokens = int(
                gen_kwargs.get("max_new_tokens")
                or (getattr(self.tts, "generate_defaults", {}) or {}).get("max_new_tokens", 4096)
            )
            quality_error = None
            out_wav = None
            tracker = None
            sr = 0
            for _attempt in range(2):
                tracker = create_generation_end_tracker(self.tts)
                resolved = resolve_generation_kwargs(self.tts, gen_kwargs, quality_retry=_attempt > 0)
                self.emit({"event": EVT_GENERATION_ATTEMPT, "req_id": req_id,
                           "attempt": _attempt + 1, "params": generation_params(resolved)})
                attempt_kwargs = append_generation_tracker(resolved, tracker)
                if mode == "custom_voice":
                    wavs, sr = self.tts.generate_custom_voice(
                        text=text,
                        language=language,
                        speaker=speaker,
                        instruct=instruct,
                        **attempt_kwargs,
                    )
                elif mode == "voice_design":
                    wavs, sr = self.tts.generate_voice_design(
                        text=text,
                        language=language,
                        instruct=instruct,
                        **attempt_kwargs,
                    )
                else:
                    raise ValueError(f"不支持的模式: {mode}")
                if not wavs:
                    quality_error = "模型没有返回音频"
                    continue
                out_wav = wavs[0]
                quality_error = assess_audio_quality(
                    out_wav,
                    sr,
                    text,
                    generation_steps=tracker.sample_steps[0] if tracker is not None else None,
                    max_new_tokens=max_new_tokens,
                    eos_seen=tracker.eos_seen[0] if tracker is not None else None,
                )
                if quality_error is None:
                    break
            if quality_error:
                raise AudioQualityError(f"音频质量检查连续两次未通过：{quality_error}")

            write_wav_pcm16_atomic(out_path, out_wav, sr)
            self.emit({
                "event": EVT_ONESHOT_DONE,
                "req_id": req_id,
                "path": str(out_path),
                "sample_rate": sr,
            })
        except Exception as e:
            self.emit({
                "event": EVT_ONESHOT_FAILED,
                "req_id": req_id,
                "error": str(e),
                "error_type": type(e).__name__,
            })

    def run(self) -> None:
        """Main execution loop of the worker process."""
        self._start_reader_thread()
        self.emit({"event": EVT_READY, "pid": os.getpid()})

        while not self.shutdown_event.is_set():
            try:
                cmd = self.cmd_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            cmd_name = cmd.get("cmd")
            if cmd_name == CMD_LOAD_MODEL:
                self.handle_load_model(cmd)
            elif cmd_name == CMD_MAKE_PROMPT:
                self.handle_make_prompt(cmd)
            elif cmd_name == CMD_SYNTH_SEGMENT:
                self.handle_synth_segment(cmd)
            elif cmd_name == CMD_SYNTH_BATCH:
                self.handle_synth_batch(cmd)
            elif cmd_name == CMD_SYNTH_ONESHOT:
                self.handle_synth_oneshot(cmd)
            elif cmd_name == CMD_PING:
                self.emit({"event": EVT_PONG})
            elif cmd_name == CMD_SHUTDOWN:
                break

        self.emit({"event": "exit", "pid": os.getpid()})


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen3 TTS Isolated Inference Worker")
    parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stdin.reconfigure(encoding="utf-8")

    server = WorkerServer()
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
