# coding=utf-8
# Copyright (c) 2026 xinmo114514
# SPDX-License-Identifier: 0BSD
"""Persist the last reference separately from disposable uploads and TTS jobs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

from ..jobs.audio_io import read_wav_pcm16, write_wav_pcm16_atomic


def _read_complete_audio(path: Path) -> Tuple[np.ndarray, int]:
    wav, sr = read_wav_pcm16(path)
    with wave.open(str(path), "rb") as stream:
        if wav.size == 0 or wav.size != stream.getnframes() or sr <= 0:
            raise ValueError("Incomplete reference audio")
    return wav, sr


@dataclass
class ReferenceSnapshot:
    enabled: bool = False
    audio: Optional[Tuple[np.ndarray, int]] = None
    ref_text: str = ""
    x_vector_only: bool = False
    message: str = ""


class ReferenceMemoryStore:
    """One local preference; publish metadata only after its audio is durable."""

    def __init__(self, root: Union[str, Path]) -> None:
        self.root = Path(root).resolve()
        self._lock = threading.RLock()

    def load(self) -> ReferenceSnapshot:
        with self._lock:
            enabled = False
            try:
                config_path = self.root / "reference.json"
                if not config_path.exists():
                    return ReferenceSnapshot()
                data = json.loads(config_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or type(data.get("enabled")) is not bool:
                    raise ValueError("Invalid reference preferences")
                enabled = data["enabled"]
                if not enabled:
                    return ReferenceSnapshot()
                text = data.get("ref_text", "")
                xvec = data.get("x_vector_only", False)
                if not isinstance(text, str) or type(xvec) is not bool:
                    raise ValueError("Invalid reference text or mode")
                filename = data.get("audio_file")
                if filename is None:
                    return ReferenceSnapshot(
                        enabled=True, x_vector_only=xvec,
                        message="已开启记忆，请选择参考音频。",
                    )
                if not isinstance(filename, str) or not re.fullmatch(r"reference_[0-9a-f]{64}\.wav", filename):
                    raise ValueError("Invalid reference filename")
                audio_path = (self.root / filename).resolve()
                if audio_path.parent != self.root:
                    raise ValueError("Reference audio outside preference directory")
                wav, sr = _read_complete_audio(audio_path)
                return ReferenceSnapshot(
                    enabled=True, audio=(wav, sr), ref_text=text,
                    x_vector_only=xvec, message="已恢复上次的参考音频和文本。",
                )
            except Exception:
                # A corrupt optional preference must never prevent the UI loading.
                return ReferenceSnapshot(
                    enabled=enabled,
                    message="⚠️ 记忆文件读取失败，请重新选择参考音频并填写文本。",
                )

    def save(
        self,
        audio: Optional[Tuple[np.ndarray, int]],
        ref_text: str,
        x_vector_only: bool,
    ) -> None:
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            filename = None
            if audio is not None:
                wav, sr = audio
                wav = np.ascontiguousarray(wav, dtype=np.float32)
                sr = int(sr)
                if wav.ndim != 1 or wav.size == 0 or not np.isfinite(wav).all() or sr <= 0:
                    raise ValueError("参考音频为空或格式异常，请重新选择。")
                digest = hashlib.sha256(str(sr).encode("ascii") + b"\0" + wav.tobytes()).hexdigest()
                filename = f"reference_{digest}.wav"
                audio_path = self.root / filename
                try:
                    _read_complete_audio(audio_path)
                except (OSError, ValueError, EOFError, wave.Error):
                    write_wav_pcm16_atomic(audio_path, wav, sr)
            self._publish({
                "schema_version": 1,
                "enabled": True,
                "audio_file": filename,
                "ref_text": (ref_text or "") if audio is not None else "",
                "x_vector_only": bool(x_vector_only),
            })
            self._remove_unused_audio(filename)

    def disable(self) -> None:
        with self._lock:
            self._publish({"schema_version": 1, "enabled": False})
            self._remove_unused_audio(None)

    def update(
        self,
        audio: Optional[Tuple[np.ndarray, int]],
        ref_text: str,
        x_vector_only: bool,
    ) -> bool:
        """Edit an enabled preference, never opt in from a stale event snapshot."""
        with self._lock:
            config_path = self.root / "reference.json"
            if not config_path.exists():
                return False
            data = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("enabled") is not True:
                return False
            self.save(audio, ref_text, x_vector_only)
            return True

    def _publish(self, data: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        temp = self.root / f"reference.json.tmp.{uuid.uuid4().hex}"
        try:
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temp, self.root / "reference.json")
        finally:
            if temp.exists():
                temp.unlink()

    def _remove_unused_audio(self, current: Optional[str]) -> None:
        for path in self.root.glob("reference_*.wav"):
            if path.name != current:
                try:
                    path.unlink()
                except OSError:
                    # Locked stale files are harmless; try again on the next save.
                    pass
