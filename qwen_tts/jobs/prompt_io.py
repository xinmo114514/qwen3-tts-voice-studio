# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""
Helper utilities for serializing and deserializing VoiceClonePromptItem instances.
Used by the isolated worker and WebUI prompt-save features.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Union

import torch

from ..inference.qwen3_tts_model import VoiceClonePromptItem


def save_prompt_payload(items: List[VoiceClonePromptItem], path: Union[str, Path]) -> None:
    """Save VoiceClonePromptItem list into a .pt payload file atomically."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")

    payload = {"items": [asdict(it) for it in items]}
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def load_prompt_payload(path: Union[str, Path]) -> List[VoiceClonePromptItem]:
    """Load VoiceClonePromptItem list from a .pt payload file with validation."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"音色文件不存在: {p}")

    payload = torch.load(str(p), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "items" not in payload:
        raise ValueError("音色文件格式无效（缺少 items 键）")

    items_raw = payload["items"]
    if not isinstance(items_raw, list) or len(items_raw) == 0:
        raise ValueError("音色文件数据为空")

    items: List[VoiceClonePromptItem] = []
    for d in items_raw:
        if not isinstance(d, dict):
            raise ValueError("音色文件内部条目格式错误")

        ref_code = d.get("ref_code", None)
        if ref_code is not None and not torch.is_tensor(ref_code):
            ref_code = torch.tensor(ref_code)

        ref_spk = d.get("ref_spk_embedding", None)
        if ref_spk is None:
            raise ValueError("音色文件缺少说话人向量 (ref_spk_embedding)")
        if not torch.is_tensor(ref_spk):
            ref_spk = torch.tensor(ref_spk)

        items.append(
            VoiceClonePromptItem(
                ref_code=ref_code,
                ref_spk_embedding=ref_spk,
                x_vector_only_mode=bool(d.get("x_vector_only_mode", False)),
                icl_mode=bool(d.get("icl_mode", not bool(d.get("x_vector_only_mode", False)))),
                ref_text=d.get("ref_text", None),
            )
        )

    return items
