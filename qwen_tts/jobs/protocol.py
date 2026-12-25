# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""
Protocol definitions, message types, and constants for inter-process communication
between the WebUI parent process and isolated inference worker subprocesses.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

# ---- Task Status Constants ----
STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_PAUSED = "paused"
STATUS_INTERRUPTED = "interrupted"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

# ---- Segment Status Constants ----
SEG_PENDING = "pending"
SEG_RUNNING = "running"
SEG_DONE = "done"
SEG_FAILED = "failed"

# ---- Execution Phases ----
PHASE_IDLE = "idle"
PHASE_LOADING = "loading"
PHASE_ENCODING_PROMPT = "encoding_prompt"
PHASE_GENERATING = "generating"
PHASE_DECODING = "decoding"
PHASE_SAVING = "saving"
PHASE_DONE = "done"
PHASE_ERROR = "error"
PHASE_STOPPED = "stopped"

# ---- Parent -> Worker Commands ----
CMD_PING = "ping"
CMD_LOAD_MODEL = "load_model"
CMD_MAKE_PROMPT = "make_prompt"
CMD_LOAD_PROMPT = "load_prompt"
CMD_SYNTH_SEGMENT = "synth_segment"
CMD_SYNTH_BATCH = "synth_batch"
CMD_STOP = "stop"
CMD_SHUTDOWN = "shutdown"

# ---- Worker -> Parent Events ----
EVT_READY = "ready"
EVT_MODEL_LOADING = "model_loading"
EVT_MODEL_LOADED = "model_loaded"
EVT_MODEL_FAILED = "model_failed"
EVT_PROMPT_DONE = "prompt_done"
EVT_PROMPT_FAILED = "prompt_failed"
EVT_STAGE = "stage"
EVT_STEP = "step"
EVT_SEGMENT_DONE = "segment_done"
EVT_SEGMENT_FAILED = "segment_failed"
EVT_STOPPED = "stopped"
EVT_PONG = "pong"
EVT_LOG = "log"
EVT_GENERATION_ATTEMPT = "generation_attempt"

# ---- Default Timing Constants ----
DEFAULT_STALL_TIMEOUT_S = 180.0
DEFAULT_SEGMENT_TIMEOUT_S = 900.0
DEFAULT_LOAD_TIMEOUT_S = 600.0
DEFAULT_STOP_GRACE_S = 10.0
DEFAULT_SILENCE_MS = 300
DEFAULT_TAIL_SILENCE_MS = 120
DEFAULT_MAX_NEW_TOKENS = 6144
DEFAULT_MAX_RETRIES = 1


def encode_json_line(data: Dict[str, Any]) -> str:
    """Encode a dictionary as a single-line UTF-8 JSON string terminated with a newline."""
    return json.dumps(data, ensure_ascii=False) + "\n"


def decode_json_line(line: str) -> Optional[Dict[str, Any]]:
    """
    Decode a single line of JSON string into a dictionary.
    Returns None if the line is empty or not valid JSON.
    """
    s = (line or "").strip()
    if not s or not s.startswith("{") or not s.endswith("}"):
        return None
    try:
        data = json.loads(s)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return None


def is_matching_event(event: Dict[str, Any], job_id: Optional[str], run_id: Optional[str]) -> bool:
    """
    Verify if an event belongs to the expected job_id and run_id.
    Prevents stale events from killed or old worker runs from being processed.
    """
    if not isinstance(event, dict):
        return False

    evt_job = event.get("job_id")
    evt_run = event.get("run_id")

    if job_id is not None and evt_job is not None and evt_job != job_id:
        return False
    if run_id is not None and evt_run is not None and evt_run != run_id:
        return False
    return True
