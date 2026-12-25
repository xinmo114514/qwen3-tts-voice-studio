# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""
Pure standard library + numpy audio I/O utilities for voice clone task storage.
Kept independent of PyTorch/Gradio for testability and robustness.
"""

from __future__ import annotations

import os
import wave
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from ..loudness import normalize_segment_loudness


def float_to_pcm16(wav: np.ndarray) -> np.ndarray:
    """Normalize and convert a float32 waveform in [-1.0, 1.0] to int16 PCM."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=-1)
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).round().astype("<i2")


def pcm16_to_float(raw: np.ndarray) -> np.ndarray:
    """Convert int16 PCM to float32 waveform in [-1.0, 1.0]."""
    return raw.astype(np.float32) / 32768.0


def write_wav_pcm16_atomic(
    path: Union[str, Path],
    wav: np.ndarray,
    sr: int,
) -> None:
    """
    Atomically write a 1-D float32 waveform as a 16-bit PCM mono WAV file.
    Writes to a temporary file first, then atomically replaces the target path.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")

    pcm = float_to_pcm16(wav)

    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def read_wav_pcm16(path: Union[str, Path]) -> Tuple[np.ndarray, int]:
    """Read a WAV file as 1-D float32 numpy array and sample rate."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"音频文件不存在: {p}")

    with wave.open(str(p), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        frames = wf.readframes(n_frames)

    if sampwidth == 2:
        raw = np.frombuffer(frames, dtype="<i2")
    elif sampwidth == 1:
        raw = (np.frombuffer(frames, dtype=np.uint8).astype(np.int16) - 128) * 256
    elif sampwidth == 4:
        raw = (np.frombuffer(frames, dtype="<i4") >> 16).astype("<i2")
    else:
        raise ValueError(f"不支持的位宽: {sampwidth * 8}bit")

    if n_channels > 1:
        raw = raw.reshape(-1, n_channels).mean(axis=1)

    return pcm16_to_float(raw), sr


def wav_info(path: Union[str, Path]) -> Tuple[int, int, float]:
    """
    Get (n_frames, sample_rate, duration_s) from WAV header without reading audio data.
    Raises if the header is invalid; use is_valid_wav to check data completeness.
    """
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 44:
        raise ValueError(f"无效的音频文件（不存在或大小过小）: {p}")

    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()

    if sr <= 0 or n_frames <= 0:
        raise ValueError(f"音频文件帧数或采样率无效: frames={n_frames}, sr={sr}")

    return n_frames, sr, float(n_frames) / float(sr)


def is_valid_wav(path: Union[str, Path], min_duration_s: float = 0.05) -> bool:
    """Check duration and the complete declared PCM payload with bounded memory."""
    try:
        _, _, dur = wav_info(path)
        if dur < min_duration_s:
            return False
        with wave.open(str(path), "rb") as wf:
            frame_bytes = wf.getnchannels() * wf.getsampwidth()
            remaining = wf.getnframes()
            while remaining:
                count = min(remaining, 65536)
                if len(wf.readframes(count)) != count * frame_bytes:
                    return False
                remaining -= count
        return True
    except Exception:
        return False


def merge_wav_files(
    paths: Sequence[Union[str, Path]],
    out_path: Union[str, Path],
    silence_ms: int = 300,
    sr: Optional[int] = None,
    tail_silence_ms: int = 120,
    normalize_loudness: bool = False,
) -> Tuple[int, int, float]:
    """
    Merge multiple WAV segment files into a single WAV file, inserting silence_ms
    between segments and tail_silence_ms at the end.
    With normalize_loudness=True, level decoded segments before writing the
    merged output. Source WAVs are never rewritten, including repeated exports.
    Writes atomically to out_path.
    Returns (total_frames, sample_rate, total_duration_s).
    """
    out_dest = Path(out_path)
    out_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_dest.with_name(f"{out_dest.name}.tmp.{os.getpid()}")

    segment_paths = [Path(p) for p in paths]
    if not segment_paths:
        raise ValueError("没有可合并的有效音频片段")
    for path in segment_paths:
        if not is_valid_wav(path):
            raise ValueError(f"不能合并不完整的音频片段：{path.name}")

    target_sr = sr
    if target_sr is None:
        target_sr = wav_info(segment_paths[0])[1]

    silence_len = max(0, int(target_sr * silence_ms / 1000))
    tail_len = max(0, int(target_sr * tail_silence_ms / 1000))
    silence_bytes = b"\x00\x00" * silence_len
    tail_bytes = b"\x00\x00" * tail_len

    total_frames = 0
    try:
        with wave.open(str(tmp_out), "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(int(target_sr))

            for idx, p in enumerate(segment_paths):
                wav_arr, file_sr = read_wav_pcm16(p)
                if file_sr != target_sr:
                    raise ValueError(f"采样率不匹配: {p} 为 {file_sr}Hz, 期望 {target_sr}Hz")
                if normalize_loudness:
                    wav_arr = normalize_segment_loudness(wav_arr, file_sr)
                pcm = float_to_pcm16(wav_arr)
                out_wf.writeframes(pcm.tobytes())
                total_frames += len(pcm)

                # Add silence between segments
                if idx < len(segment_paths) - 1 and silence_len > 0:
                    out_wf.writeframes(silence_bytes)
                    total_frames += silence_len

            if tail_len > 0:
                out_wf.writeframes(tail_bytes)
                total_frames += tail_len

        os.replace(tmp_out, out_dest)
        total_dur = float(total_frames) / float(target_sr)
        return total_frames, target_sr, total_dur
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
