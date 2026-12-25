"""Conservative, constant-gain segment levelling (RMS, not perceptual LUFS).

SPDX-License-Identifier: 0BSD
"""

from __future__ import annotations

import numpy as np


def normalize_segment_loudness(
    wav: np.ndarray,
    sample_rate: int,
    *,
    target_dbfs: float = -21.0,
    max_gain_db: float = 6.0,
    peak_dbfs: float = -1.0,
) -> np.ndarray:
    """Level active 20ms frames with one gain; preserve timing and dynamics.

    Frames below -45dBFS are excluded from the level estimate. A partial final
    frame is included with its actual sample count. Silent/empty signals pass
    through; invalid inputs are rejected rather than silently repaired.
    """
    audio = np.asarray(wav, dtype=np.float32)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Loudness input must be finite mono audio")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("Loudness sample rate must be a positive integer")
    if not all(np.isfinite(v) for v in (target_dbfs, max_gain_db, peak_dbfs)) or max_gain_db < 0 or peak_dbfs > 0:
        raise ValueError("Invalid loudness settings")
    if not audio.size:
        return audio.copy()

    frame_size = max(1, int(sample_rate * 0.02))
    starts = np.arange(0, audio.size, frame_size)
    counts = np.minimum(frame_size, audio.size - starts)
    energies = np.add.reduceat(np.square(audio, dtype=np.float64), starts)
    active = energies / counts >= 10 ** (-45.0 / 10.0)
    if not active.any():
        return audio.copy()

    rms = np.sqrt(energies[active].sum() / counts[active].sum())
    gain_db = np.clip(target_dbfs - 20.0 * np.log10(rms), -max_gain_db, max_gain_db)
    gain = min(10 ** (gain_db / 20.0), 10 ** (peak_dbfs / 20.0) / float(np.max(np.abs(audio))))
    return (audio * gain).astype(np.float32)
