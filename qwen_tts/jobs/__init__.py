# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""
Job persistence and isolated inference management for Qwen3 TTS WebUI.
"""

from .audio_io import (
    is_valid_wav,
    merge_wav_files,
    read_wav_pcm16,
    wav_info,
    write_wav_pcm16_atomic,
)
from .manager import InferenceManager, WorkerHandle
from .protocol import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_PAUSED,
    STATUS_PENDING,
    STATUS_RUNNING,
)
from .store import SegmentRecord, TaskRecord, TaskStore, compute_fingerprint, get_default_jobs_root

__all__ = [
    "TaskStore",
    "TaskRecord",
    "SegmentRecord",
    "InferenceManager",
    "WorkerHandle",
    "compute_fingerprint",
    "get_default_jobs_root",
    "write_wav_pcm16_atomic",
    "read_wav_pcm16",
    "is_valid_wav",
    "wav_info",
    "merge_wav_files",
]
