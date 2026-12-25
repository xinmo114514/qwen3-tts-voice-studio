# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""
Persistent Task & Segment Store for Qwen3 TTS Voice Cloning.
Provides atomic manifest and WAV persistence, crash recovery, integrity checks,
and resume planning under outputs/voice_clone_jobs/<task_id>/.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .audio_io import (
    is_valid_wav,
    merge_wav_files,
    read_wav_pcm16,
    wav_info,
    write_wav_pcm16_atomic,
)
from .protocol import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_SEGMENT_TIMEOUT_S,
    DEFAULT_SILENCE_MS,
    DEFAULT_STALL_TIMEOUT_S,
    DEFAULT_TAIL_SILENCE_MS,
    SEG_DONE,
    SEG_FAILED,
    SEG_PENDING,
    SEG_RUNNING,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_PAUSED,
    STATUS_PENDING,
    STATUS_RUNNING,
)


def get_default_jobs_root() -> Path:
    """Return the configured default root path for voice clone tasks."""
    env_dir = os.environ.get("QWEN_TTS_JOBS_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    # Default: <repository>/outputs/voice_clone_jobs
    repo_root = Path(__file__).resolve().parents[2]
    return (repo_root / "outputs" / "voice_clone_jobs").resolve()


def generate_task_id() -> str:
    """Generate a readable timestamped unique task identifier: YYYYMMDD-HHMMSS-xxxx."""
    now_str = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    rand_hex = uuid.uuid4().hex[:6]
    return f"{now_str}-{rand_hex}"


def compute_fingerprint(
    mode: str,
    text_normalized: str,
    params: Dict[str, Any],
    ref_audio_hash: Optional[str] = None,
    ref_text: Optional[str] = None,
    x_vector_only: bool = False,
    prompt_file_hash: Optional[str] = None,
) -> str:
    """Compute a canonical SHA256 digest of input parameters for task deduplication."""
    canonical = {
        "mode": str(mode),
        "text_normalized": str(text_normalized).strip(),
        "params": {k: params[k] for k in sorted(params.keys()) if k not in ("stall_timeout_s", "segment_timeout_s")},
        "ref_audio_hash": ref_audio_hash or "",
        "ref_text": (ref_text or "").strip(),
        "x_vector_only": bool(x_vector_only),
        "prompt_file_hash": prompt_file_hash or "",
    }
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class SegmentRecord:
    index: int
    text: str
    status: str = SEG_PENDING
    file: Optional[str] = None  # relative to task directory, e.g. "segments/0000.wav"
    duration_s: float = 0.0
    sample_rate: int = 24000
    attempts: int = 0
    steps: int = 0
    error: Optional[str] = None
    generation_attempts: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> SegmentRecord:
        return cls(
            index=int(d.get("index", 0)),
            text=str(d.get("text", "")),
            status=str(d.get("status", SEG_PENDING)),
            file=d.get("file"),
            duration_s=float(d.get("duration_s", 0.0)),
            sample_rate=int(d.get("sample_rate", 24000)),
            attempts=int(d.get("attempts", 0)),
            steps=int(d.get("steps", 0)),
            error=d.get("error"),
            generation_attempts=list(d.get("generation_attempts") or []),
        )


@dataclass
class TaskRecord:
    schema_version: int = 1
    task_id: str = ""
    created_at: str = ""
    updated_at: str = ""
    mode: str = "voice_clone"  # "voice_clone" or "prompt_file"
    status: str = STATUS_PENDING
    fingerprint: str = ""
    status_message: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    input_assets: Dict[str, Any] = field(default_factory=dict)
    text: Dict[str, Any] = field(default_factory=dict)
    segments: List[SegmentRecord] = field(default_factory=list)
    combined: Optional[Dict[str, Any]] = None
    last_error: Optional[str] = None
    batch_fallback: Optional[str] = None
    inference_failure: Optional[str] = None

    @property
    def total_segments(self) -> int:
        return len(self.segments)

    @property
    def done_count(self) -> int:
        return sum(1 for s in self.segments if s.status == SEG_DONE)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["segments"] = [s.to_dict() for s in self.segments]
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> TaskRecord:
        segs = [SegmentRecord.from_dict(s) for s in d.get("segments", [])]
        return cls(
            schema_version=int(d.get("schema_version", 1)),
            task_id=str(d.get("task_id", "")),
            created_at=str(d.get("created_at", "")),
            updated_at=str(d.get("updated_at", "")),
            mode=str(d.get("mode", "voice_clone")),
            status=str(d.get("status", STATUS_PENDING)),
            fingerprint=str(d.get("fingerprint", "")),
            status_message=str(d.get("status_message", "")),
            params=dict(d.get("params", {})),
            input_assets=dict(d.get("input_assets", {})),
            text=dict(d.get("text", {})),
            segments=segs,
            combined=d.get("combined"),
            last_error=d.get("last_error"),
            batch_fallback=d.get("batch_fallback"),
            inference_failure=d.get("inference_failure"),
        )


class TaskStore:
    """Manages persistent task directories, manifests, and audio segments on disk."""

    def __init__(self, root: Optional[Union[str, Path]] = None) -> None:
        self.root = Path(root).resolve() if root else get_default_jobs_root()
        self.root.mkdir(parents=True, exist_ok=True)

    def get_task_dir(self, task_id: str) -> Path:
        """Resolve and validate task directory path."""
        if (
            not isinstance(task_id, str)
            or not task_id
            or task_id in (".", "..")
            or "/" in task_id
            or "\\" in task_id
        ):
            raise ValueError(f"非法的任务路径: {task_id}")
        p = (self.root / task_id).resolve()
        # Tasks are direct children; compare paths, not similarly named prefixes.
        if p.parent != self.root:
            raise ValueError(f"非法的任务路径: {task_id}")
        return p

    def create_task(
        self,
        mode: str,
        text_raw: str,
        text_normalized: str,
        segments: Sequence[str],
        params: Dict[str, Any],
        ref_audio_wav: Optional[np.ndarray] = None,
        ref_audio_sr: int = 24000,
        ref_text: Optional[str] = None,
        x_vector_only: bool = False,
        prompt_file_bytes: Optional[bytes] = None,
    ) -> TaskRecord:
        """Create a new task directory with input snapshots and manifest."""
        task_id = generate_task_id()
        task_dir = self.get_task_dir(task_id)
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "inputs").mkdir(parents=True, exist_ok=True)
        (task_dir / "segments").mkdir(parents=True, exist_ok=True)

        ref_hash = ""
        prompt_hash = ""
        input_assets: Dict[str, Any] = {
            "x_vector_only": bool(x_vector_only),
            "ref_text": (ref_text or "").strip(),
        }

        # Save raw and normalized text snapshots
        (task_dir / "inputs" / "text_raw.txt").write_text(text_raw, encoding="utf-8")
        (task_dir / "inputs" / "text_normalized.txt").write_text(text_normalized, encoding="utf-8")

        # Save ref audio if provided
        if ref_audio_wav is not None:
            ref_path = task_dir / "inputs" / "ref_audio.wav"
            write_wav_pcm16_atomic(ref_path, ref_audio_wav, ref_audio_sr)
            ref_hash = hashlib.sha256(ref_path.read_bytes()).hexdigest()
            input_assets["ref_audio"] = "inputs/ref_audio.wav"
            input_assets["ref_audio_sr"] = int(ref_audio_sr)
            input_assets["ref_audio_hash"] = ref_hash

        # Save prompt file if provided
        if prompt_file_bytes is not None:
            prompt_path = task_dir / "inputs" / "prompt.pt"
            prompt_path.write_bytes(prompt_file_bytes)
            prompt_hash = hashlib.sha256(prompt_file_bytes).hexdigest()
            input_assets["prompt_file"] = "inputs/prompt.pt"
            input_assets["prompt_file_hash"] = prompt_hash

        # Compute deduplication fingerprint
        fingerprint = compute_fingerprint(
            mode=mode,
            text_normalized=text_normalized,
            params=params,
            ref_audio_hash=ref_hash,
            ref_text=ref_text,
            x_vector_only=x_vector_only,
            prompt_file_hash=prompt_hash,
        )

        # Build segment records
        seg_records = [
            SegmentRecord(index=i, text=s, status=SEG_PENDING)
            for i, s in enumerate(segments)
        ]

        now_iso = datetime.datetime.now().isoformat(timespec="seconds")
        task = TaskRecord(
            task_id=task_id,
            created_at=now_iso,
            updated_at=now_iso,
            mode=mode,
            status=STATUS_PENDING,
            fingerprint=fingerprint,
            status_message="任务已创建，等待合成",
            params=dict(params),
            input_assets=input_assets,
            text={
                "raw_preview": text_raw[:60],
                "normalized_preview": text_normalized[:60],
                "total_chars": len(text_normalized),
            },
            segments=seg_records,
        )

        self.save_manifest(task)
        return task

    def save_manifest(self, task: TaskRecord) -> None:
        """Atomically write task.json manifest."""
        task_dir = self.get_task_dir(task.task_id)
        task.updated_at = datetime.datetime.now().isoformat(timespec="seconds")
        dest = task_dir / "task.json"
        tmp = task_dir / f"task.json.tmp.{os.getpid()}"

        raw = json.dumps(task.to_dict(), ensure_ascii=False, indent=2)
        try:
            tmp.write_text(raw, encoding="utf-8")
            os.replace(tmp, dest)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def load_task(self, task_id: str) -> Optional[TaskRecord]:
        """Load task record from task_id."""
        task_dir = self.get_task_dir(task_id)
        manifest_path = task_dir / "task.json"
        if not manifest_path.is_file():
            return None
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            return TaskRecord.from_dict(data)
        except Exception:
            return None

    def list_tasks(self, limit: int = 50) -> List[TaskRecord]:
        """List all tasks sorted by created_at descending."""
        if not self.root.exists():
            return []

        tasks: List[TaskRecord] = []
        for entry in self.root.iterdir():
            if entry.is_dir() and (entry / "task.json").is_file():
                t = self.load_task(entry.name)
                if t is not None:
                    tasks.append(t)

        tasks.sort(key=lambda x: x.created_at, reverse=True)
        return tasks[:limit]

    def mark_stale_running_interrupted(self) -> int:
        """
        Scan all tasks on startup. Any task in 'running' state was interrupted by process death.
        Marks its status as 'interrupted'.
        """
        count = 0
        for t in self.list_tasks(limit=500):
            if t.status == STATUS_RUNNING:
                t.status = STATUS_INTERRUPTED
                t.status_message = "服务重启或异常退出，任务已中断，已完成片段已保留，可继续合成"
                self.save_manifest(t)
                count += 1
        return count

    def verify_and_reconcile_segments(self, task: TaskRecord) -> List[int]:
        """
        Verify on-disk segment WAV files.
        - If manifest says done but file missing or corrupt -> reset to pending.
        - If manifest says pending but file is valid on disk -> mark done.
        Returns list of segment indices that still need synthesis.
        """
        task_dir = self.get_task_dir(task.task_id)
        dirty = False
        needed: List[int] = []

        for seg in task.segments:
            fallback = f"segments/{seg.index:04d}.wav"
            preferred = seg.file or fallback
            seg_file = task_dir / preferred
            if preferred != fallback and not is_valid_wav(seg_file):
                # A repaired file was removed; the original revision is still usable.
                seg_file = task_dir / fallback
            if is_valid_wav(seg_file):
                relative = seg_file.relative_to(task_dir).as_posix()
                if seg.status != SEG_DONE or seg.file != relative:
                    seg.status = SEG_DONE
                    seg.file = relative
                    _, sr, dur = wav_info(seg_file)
                    seg.sample_rate = sr
                    seg.duration_s = dur
                    dirty = True
            else:
                if seg.status == SEG_DONE:
                    seg.status = SEG_PENDING
                    dirty = True
                needed.append(seg.index)

        if dirty:
            self.save_manifest(task)
        return needed

    def write_segment_wav(
        self,
        task: TaskRecord,
        index: int,
        wav: np.ndarray,
        sr: int,
        steps: int = 0,
    ) -> Path:
        """Atomically persist a single synthesized segment and update manifest."""
        task_dir = self.get_task_dir(task.task_id)
        seg_path = task_dir / "segments" / f"{index:04d}.wav"

        write_wav_pcm16_atomic(seg_path, wav, sr)
        _, _, dur = wav_info(seg_path)

        if 0 <= index < len(task.segments):
            seg = task.segments[index]
            seg.status = SEG_DONE
            seg.file = f"segments/{index:04d}.wav"
            seg.duration_s = dur
            seg.sample_rate = sr
            seg.steps = steps
            seg.error = None
            self.save_manifest(task)

        return seg_path

    def export_partial_wav(
        self,
        task: TaskRecord,
        silence_ms: int = DEFAULT_SILENCE_MS,
        tail_silence_ms: int = DEFAULT_TAIL_SILENCE_MS,
    ) -> Tuple[Path, int, float]:
        """
        Merge all currently completed segment WAVs in original index order into partial.wav.
        Returns (partial_wav_path, done_count, total_duration_s).
        """
        task_dir = self.get_task_dir(task.task_id)
        done_paths = [
            task_dir / (s.file or f"segments/{s.index:04d}.wav")
            for s in task.segments
            if s.status == SEG_DONE and is_valid_wav(task_dir / (s.file or f"segments/{s.index:04d}.wav"))
        ]

        if not done_paths:
            raise ValueError("当前没有已完成的音频片段可供导出")

        out_path = task_dir / "partial.wav"
        frames, sr, dur = merge_wav_files(
            paths=done_paths,
            out_path=out_path,
            silence_ms=silence_ms,
            tail_silence_ms=tail_silence_ms,
            normalize_loudness=bool(task.params.get("normalize_loudness", False)),
        )
        return out_path, len(done_paths), dur

    def finalize_completed_task(
        self,
        task: TaskRecord,
        silence_ms: int = DEFAULT_SILENCE_MS,
        tail_silence_ms: int = DEFAULT_TAIL_SILENCE_MS,
    ) -> Tuple[Path, float]:
        """
        Verify all segments are done and merge them in strict index order into combined.wav.
        Sets task status to completed and saves manifest.
        """
        task_dir = self.get_task_dir(task.task_id)
        needed = self.verify_and_reconcile_segments(task)
        if needed:
            raise ValueError(f"无法完成合并：第 {needed} 段尚未完成或文件已损坏")

        all_paths = [task_dir / s.file for s in task.segments]
        out_path = task_dir / "combined.wav"
        frames, sr, dur = merge_wav_files(
            paths=all_paths,
            out_path=out_path,
            silence_ms=silence_ms,
            tail_silence_ms=tail_silence_ms,
            normalize_loudness=bool(task.params.get("normalize_loudness", False)),
        )

        task.status = STATUS_COMPLETED
        task.status_message = f"✅ 全部完成！共 {len(task.segments)} 段，总时长 {dur:.1f} 秒"
        task.combined = {
            "file": "combined.wav",
            "duration_s": dur,
            "sample_rate": sr,
        }
        self.save_manifest(task)
        return out_path, dur

    def publish_segment_repair(self, task: TaskRecord, index: int, candidate: Path, steps: int) -> None:
        """Publish a new segment and mix together via one atomic manifest update."""
        folder = self.get_task_dir(task.task_id)
        if not is_valid_wav(candidate):
            raise ValueError("重生成音频无效")
        revision = folder / "repairs" / uuid.uuid4().hex
        revision.mkdir(parents=True, exist_ok=False)
        segment, combined = revision / f"{index:04d}.wav", revision / "combined.wav"
        try:
            shutil.copyfile(candidate, segment)
            paths = [segment if s.index == index else folder / s.file for s in task.segments]
            _, sr, duration = merge_wav_files(
                paths, combined,
                silence_ms=int(task.params.get("silence_ms", DEFAULT_SILENCE_MS)),
                tail_silence_ms=int(task.params.get("tail_silence_ms", DEFAULT_TAIL_SILENCE_MS)),
                normalize_loudness=bool(task.params.get("normalize_loudness", False)),
            )
            _, seg_sr, seg_duration = wav_info(segment)
            seg = task.segments[index]
            seg.file = segment.relative_to(folder).as_posix()
            seg.sample_rate, seg.duration_s, seg.steps, seg.error = seg_sr, seg_duration, steps, None
            task.combined = {
                "file": combined.relative_to(folder).as_posix(),
                "duration_s": duration, "sample_rate": sr,
            }
            task.status_message = f"✅ 第 {index + 1} 段已重生成，总时长 {duration:.1f} 秒"
            self.save_manifest(task)
        except Exception:
            segment.unlink(missing_ok=True)
            combined.unlink(missing_ok=True)
            revision.rmdir()
            raise

    def delete_task(self, task_id: str) -> bool:
        """Explicitly delete a task directory and all its cached segments."""
        task_dir = self.get_task_dir(task_id)
        if task_dir.is_dir():
            shutil.rmtree(task_dir, ignore_errors=True)
            return True
        return False

    def find_resumable_task_by_fingerprint(self, fingerprint: str) -> Optional[TaskRecord]:
        """Find an existing incomplete task matching the given fingerprint."""
        if not fingerprint:
            return None
        for t in self.list_tasks(limit=100):
            if t.fingerprint == fingerprint and t.status in (STATUS_PAUSED, STATUS_INTERRUPTED, STATUS_FAILED):
                return t
        return None
