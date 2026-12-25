# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""Lightweight quality checks for generated WebUI audio."""

from __future__ import annotations

import re
from typing import Any, List, Optional

import numpy as np
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList


# Mirrors the inference wrapper's fallbacks; real models use their own resolver.
GENERATION_DEFAULTS = {
    "do_sample": True, "top_k": 50, "top_p": 1.0, "temperature": 0.9,
    "repetition_penalty": 1.3, "subtalker_dosample": True,
    "subtalker_top_k": 50, "subtalker_top_p": 1.0,
    "subtalker_temperature": 0.9, "max_new_tokens": 4096,
}


def resolve_generation_kwargs(tts: Any, kwargs: dict, *, quality_retry: bool = False) -> dict:
    """Preserve checkpoint defaults; cap only the main sampling retry temperature."""
    resolver = getattr(tts, "_merge_generate_kwargs", None)
    if callable(resolver):
        result = resolver(**dict(kwargs))
    else:
        defaults = getattr(tts, "generate_defaults", {}) or {}
        result = {key: defaults.get(key, value) for key, value in GENERATION_DEFAULTS.items()}
        result.update({key: value for key, value in kwargs.items() if value is not None})
    if quality_retry and result.get("do_sample", True):
        result["temperature"] = min(float(result["temperature"]), 0.7)
    return result


def generation_params(kwargs: dict) -> dict:
    """JSON-serializable sampling diagnostics without callbacks or tensors."""
    return {key: kwargs[key] for key in GENERATION_DEFAULTS if key in kwargs}


class AudioQualityError(ValueError):
    """Raised when generated audio is clearly invalid or likely truncated."""


class GenerationEndTracker(StoppingCriteria):
    """Record EOS observations per sample without changing generation behavior."""

    def __init__(self, eos_token_id: int, batch_size: int) -> None:
        super().__init__()
        self.eos_token_id = int(eos_token_id)
        self.batch_size = int(batch_size)
        self.steps = 0
        self._ended = None
        self._end_steps = None

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
        self.steps += 1
        if input_ids is not None and input_ids.ndim == 2 and input_ids.shape[1] > 0:
            current = input_ids[:, -1].eq(self.eos_token_id)
            if self._end_steps is None:
                self._end_steps = current.long() * self.steps
            else:
                self._end_steps = self._end_steps.masked_fill(current & ~self._ended, self.steps)
            self._ended = current if self._ended is None else (self._ended | current)
        return False

    @property
    def eos_seen(self) -> List[bool]:
        if self._ended is None:
            return [False] * self.batch_size
        values = self._ended.detach().to("cpu").tolist()
        return [bool(v) for v in values]

    @property
    def sample_steps(self) -> List[int]:
        if self._end_steps is None:
            return [self.steps] * self.batch_size
        return [int(v) or self.steps for v in self._end_steps.detach().to("cpu").tolist()]


def create_generation_end_tracker(tts: Any, batch_size: int = 1) -> Optional[GenerationEndTracker]:
    """Create an EOS tracker when the loaded model exposes its codec EOS id."""
    model_config = getattr(getattr(tts, "model", None), "config", None)
    talker_config = getattr(model_config, "talker_config", None)
    eos_token_id = getattr(talker_config, "codec_eos_token_id", None)
    if eos_token_id is None:
        return None
    return GenerationEndTracker(eos_token_id=eos_token_id, batch_size=batch_size)


def append_generation_tracker(gen_kwargs: dict, tracker: Optional[GenerationEndTracker]) -> dict:
    """Return generation kwargs with the tracker appended to existing criteria."""
    result = dict(gen_kwargs)
    if tracker is None:
        return result
    current = result.get("stopping_criteria")
    criteria = list(current) if current is not None else []
    criteria.append(tracker)
    result["stopping_criteria"] = StoppingCriteriaList(criteria)
    return result


def _spoken_units(text: str) -> tuple[int, int]:
    cjk_chars = sum(
        1 for ch in text
        if "\u3400" <= ch <= "\u4dbf"
        or "\u4e00" <= ch <= "\u9fff"
        or "\uf900" <= ch <= "\ufaff"
    )
    latin_words = len(re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", text))
    return cjk_chars, latin_words


def hit_generation_limit(steps: Optional[int], limit: Optional[int], eos_seen: Optional[bool]) -> bool:
    return steps is not None and limit is not None and limit > 0 and steps >= limit and eos_seen is False


def generation_diagnostics(index: int, steps: int, limit: int,
                           eos_seen: Optional[bool], error: Optional[str]) -> dict:
    return {"index": index, "generation_steps": steps, "max_new_tokens": limit,
            "eos_seen": eos_seen, "quality_error": error,
            "hit_token_limit": hit_generation_limit(steps, limit, eos_seen)}


def assess_audio_quality(
    wav: Any,
    sample_rate: int,
    text: str,
    *,
    generation_steps: Optional[int] = None,
    max_new_tokens: Optional[int] = None,
    eos_seen: Optional[bool] = None,
) -> Optional[str]:
    """Return a user-readable reason when audio is clearly invalid or suspect."""
    if not isinstance(sample_rate, (int, np.integer)) or int(sample_rate) <= 0:
        return "音频采样率无效"

    audio = np.asarray(wav)
    if audio.size == 0:
        return "生成音频为空"
    if not np.issubdtype(audio.dtype, np.number) or not np.isfinite(audio).all():
        return "生成音频包含非有限数值"
    audio = audio.astype(np.float32, copy=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    audio = audio.reshape(-1)

    if audio.size < max(1, int(sample_rate * 0.05)):
        return "生成音频过短（少于 0.05 秒）"
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if rms < 0.001:
        return "生成音频近乎静音"

    if hit_generation_limit(generation_steps, max_new_tokens, eos_seen):
        return f"生成触及 {int(max_new_tokens)} token 上限，未观察到正常结束标记，疑似截断"

    cjk_chars, latin_words = _spoken_units(str(text or ""))
    if cjk_chars >= 12 or latin_words >= 4:
        min_duration = 0.06 * cjk_chars + 0.12 * latin_words
        duration = audio.size / float(sample_rate)
        if duration < min_duration:
            return f"生成音频明显过短（{duration:.2f} 秒，文本估算下限 {min_duration:.2f} 秒）"
    return None

