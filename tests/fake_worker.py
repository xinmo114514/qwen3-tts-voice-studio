# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""
Fake worker script for unit and regression testing of InferenceManager.
Simulates normal generation, failures, stalls, and stops without requiring GPU or PyTorch weights.
"""

import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import numpy as np

from qwen_tts.jobs.audio_io import write_wav_pcm16_atomic
from qwen_tts.jobs.protocol import (
    CMD_LOAD_MODEL,
    CMD_MAKE_PROMPT,
    CMD_PING,
    CMD_SHUTDOWN,
    CMD_STOP,
    CMD_SYNTH_SEGMENT,
    CMD_SYNTH_BATCH,
    EVT_MODEL_LOADED,
    EVT_MODEL_LOADING,
    EVT_PROMPT_DONE,
    EVT_PONG,
    EVT_READY,
    EVT_SEGMENT_DONE,
    EVT_SEGMENT_FAILED,
    EVT_GENERATION_ATTEMPT,
    EVT_STAGE,
    EVT_STEP,
    EVT_STOPPED,
    PHASE_GENERATING,
    decode_json_line,
    encode_json_line,
)


def emit(data):
    line = encode_json_line(data)
    sys.stdout.write(line)
    sys.stdout.flush()


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stdin.reconfigure(encoding="utf-8")

    cmd_queue = queue.Queue()
    stop_event = threading.Event()
    shutdown_event = threading.Event()

    def _read_stdin():
        for line in sys.stdin:
            cmd = decode_json_line(line)
            if cmd:
                if cmd.get("cmd") == CMD_STOP:
                    stop_event.set()
                elif cmd.get("cmd") == CMD_SHUTDOWN:
                    stop_event.set()
                    shutdown_event.set()
                    cmd_queue.put(cmd)
                    break
                else:
                    cmd_queue.put(cmd)

    t = threading.Thread(target=_read_stdin, daemon=True)
    t.start()

    emit({"event": EVT_READY, "pid": os.getpid()})

    while not shutdown_event.is_set():
        try:
            cmd = cmd_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        cname = cmd.get("cmd")
        trace_path = os.environ.get("QWEN_TTS_TEST_TRACE")
        if trace_path and cname in (CMD_SYNTH_SEGMENT, CMD_SYNTH_BATCH):
            batch_len = len(cmd.get("segments") or []) if cname == CMD_SYNTH_BATCH else 1
            with open(trace_path, "a", encoding="utf-8") as trace_file:
                trace_file.write(f"{cname}:{batch_len}\n")
        if cname == CMD_LOAD_MODEL:
            emit({"event": EVT_MODEL_LOADING})
            time.sleep(0.05)
            emit({
                "event": EVT_MODEL_LOADED,
                "load_s": 0.05,
                "capabilities": {
                    "tts_model_type": "base",
                    "languages": ["auto", "chinese", "english"],
                    "speakers": [],
                },
            })

        elif cname in (CMD_SYNTH_SEGMENT, CMD_SYNTH_BATCH):
            stop_event.clear()
            job_id = cmd.get("job_id", "")
            run_id = cmd.get("run_id", "")
            attempt = int(cmd.get("attempt", 1))

            if cname == CMD_SYNTH_BATCH:
                batch_segments = list(cmd.get("segments") or [])
            else:
                batch_segments = [{
                    "index": cmd.get("index", 0),
                    "text": cmd.get("text", ""),
                    "out_path": cmd.get("out_path", ""),
                }]

            index = int(batch_segments[0].get("index", 0)) if batch_segments else 0
            combined_text = "\n".join(str(item.get("text", "")) for item in batch_segments)
            settings = {'temperature': .9, 'do_sample': True, **cmd.get('params', {})}
            if cmd.get('quality_retry') and settings['do_sample']:
                settings['temperature'] = min(settings['temperature'], .7)
            emit({'event': EVT_GENERATION_ATTEMPT, 'job_id': job_id, 'run_id': run_id,
                  'indices': [int(item['index']) for item in batch_segments],
                  'attempt': attempt, 'params': settings})

            emit({"event": EVT_STAGE, "job_id": job_id, "run_id": run_id, "index": index, "stage": PHASE_GENERATING})

            # Check simulated stall
            if "[STALL]" in combined_text:
                time.sleep(30.0)
                continue

            # Check simulated failure
            if "[FAIL_ALWAYS]" in combined_text:
                emit({"event": EVT_SEGMENT_FAILED, "job_id": job_id, "run_id": run_id, "index": index, "error": "Simulated permanent failure"})
                continue

            if (("[OOM_GT_2]" in combined_text and len(batch_segments) > 2)
                    or ("[OOM_GT_1]" in combined_text and len(batch_segments) > 1)):
                emit({"event": EVT_SEGMENT_FAILED, "job_id": job_id, "run_id": run_id, "index": index, "error": "CUDA out of memory"})
                continue

            if "[FAIL_ONCE]" in combined_text and attempt == 1:
                emit({"event": EVT_SEGMENT_FAILED, "job_id": job_id, "run_id": run_id, "index": index, "error": "Simulated transient failure on attempt 1"})
                continue

            # Normal generation steps simulation
            interrupted = False
            for step in range(1, 11):
                if stop_event.is_set():
                    interrupted = True
                    break
                time.sleep(0.02)
                emit({"event": EVT_STEP, "job_id": job_id, "run_id": run_id, "index": index, "steps": step * 10, "t": time.time()})

            if interrupted or stop_event.is_set():
                emit({"event": EVT_STOPPED, "job_id": job_id, "run_id": run_id, "index": index})
            else:
                quality_failures = []
                diagnostics = []
                for item in batch_segments:
                    item_index = int(item.get("index", 0))
                    item_text = item.get('text', '')
                    if cmd.get("quality_retry") and "重生成必失败" in item_text:
                        quality_failures.append(item_index)
                        continue
                    if len(item_text) > 25 and "触顶样本" in item_text:
                        quality_failures.append(item_index)
                        diagnostics.append({"index": item_index, "generation_steps": 32,
                                            "max_new_tokens": 32, "eos_seen": False,
                                            "quality_error": "达到生成上限", "hit_token_limit": True})
                        continue
                    if '[QUALITY_ALWAYS]' in item_text or ('[QUALITY_ONCE]' in item_text and attempt == 1):
                        quality_failures.append(item_index)
                        continue
                    out_path = item.get("out_path", "")
                    t_arr = np.linspace(0, 0.2, 4800, dtype=np.float32)
                    wav = np.sin(2 * np.pi * (440 + item_index) * t_arr)
                    write_wav_pcm16_atomic(out_path, wav, 24000)
                    emit({
                        "event": EVT_SEGMENT_DONE,
                        "job_id": job_id,
                        "run_id": run_id,
                        "index": item_index,
                        "path": out_path,
                        "duration_s": 0.2,
                        "steps": 100,
                    })
                    if "[STALL_AFTER_FIRST]" in combined_text and item_index == index:
                        time.sleep(30.0)
                        break
                if quality_failures:
                    emit({'event': EVT_SEGMENT_FAILED, 'job_id': job_id, 'run_id': run_id,
                          'index': quality_failures[0], 'indices': quality_failures,
                          'error': '音频质量检查未通过：疑似截断', 'error_type': 'AudioQualityError',
                          'diagnostics': diagnostics})

        elif cname == "synth_oneshot":
            if "[STALL]" in cmd.get("text", ""):
                time.sleep(30.0)
                continue
            samples = np.arange(4800, dtype=np.float32) / 24000
            write_wav_pcm16_atomic(cmd["out_path"], 0.1 * np.sin(2 * np.pi * 440 * samples), 24000)
            emit({
                "event": "oneshot_done", "req_id": cmd["req_id"],
                "path": cmd["out_path"], "sample_rate": 24000,
            })

        elif cname == CMD_MAKE_PROMPT:
            if "[STALL]" in (cmd.get("ref_text") or ""):
                time.sleep(30.0)
                continue
            Path(cmd["out_path"]).write_bytes(b"prompt fixture")
            emit({"event": EVT_PROMPT_DONE, "out_path": cmd["out_path"]})

        elif cname == CMD_PING:
            emit({"event": EVT_PONG})

        elif cname == CMD_SHUTDOWN:
            break


if __name__ == "__main__":
    main()
