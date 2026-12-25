"""Hardware-aware inference runtime selection.

SPDX-License-Identifier: 0BSD
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class RuntimeOptions:
    dtype_name: str
    dtype: Any
    attention: str
    capability: Optional[tuple[int, int]]


_DTYPE_ALIASES = {
    "auto": "auto",
    "fp32": "float32",
    "float32": "float32",
    "fp16": "float16",
    "float16": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
}


def resolve_runtime_options(
    device: str,
    dtype: Optional[str] = "auto",
    attention: Optional[str] = "auto",
    *,
    torch_module=None,
    flash_available: Optional[bool] = None,
) -> RuntimeOptions:
    """Resolve portable CLI choices into torch dtype and attention backend."""
    if torch_module is None:
        import torch as torch_module

    dtype_key = _DTYPE_ALIASES.get(str(dtype or "auto").lower())
    if dtype_key is None:
        raise ValueError(f"不支持的 dtype: {dtype}")

    device_name = str(device or "cpu")
    cuda_requested = device_name.startswith("cuda") and torch_module.cuda.is_available()
    capability = torch_module.cuda.get_device_capability(device_name) if cuda_requested else None

    if dtype_key == "auto":
        dtype_key = "bfloat16" if capability and capability[0] >= 8 else "float32"

    attention_key = str(attention or "auto").lower()
    if attention_key not in {"auto", "sdpa", "eager", "flash_attention_2"}:
        raise ValueError(f"不支持的 attention backend: {attention}")
    if flash_available is None:
        flash_available = importlib.util.find_spec("flash_attn") is not None

    if attention_key == "auto":
        if not cuda_requested:
            attention_key = "eager"
        elif capability and capability[0] >= 8 and flash_available and dtype_key in {"float16", "bfloat16"}:
            attention_key = "flash_attention_2"
        else:
            attention_key = "sdpa"
    elif attention_key == "flash_attention_2" and (
        not capability or capability[0] < 8 or not flash_available
    ):
        raise ValueError("flash_attention_2 需要 Ampere 或更新架构并安装 flash-attn")
    if attention_key == "flash_attention_2" and dtype_key not in {"float16", "bfloat16"}:
        raise ValueError("flash_attention_2 需要 float16 或 bfloat16 数据类型")

    return RuntimeOptions(
        dtype_name=dtype_key,
        dtype=getattr(torch_module, dtype_key),
        attention=attention_key,
        capability=capability,
    )
