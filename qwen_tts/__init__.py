# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
qwen_tts: Qwen-TTS package.
"""

import importlib
from typing import Any

try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("qwen-tts")
except Exception:  # pragma: no cover - running from source without install
    __version__ = "0.2.0"

_LAZY_EXPORTS = {
    "Qwen3TTSModel": (".inference.qwen3_tts_model", "Qwen3TTSModel"),
    "VoiceClonePromptItem": (".inference.qwen3_tts_model", "VoiceClonePromptItem"),
    "Qwen3TTSTokenizer": (".inference.qwen3_tts_tokenizer", "Qwen3TTSTokenizer"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(__all__)


__all__ = [
    "__version__",
    "Qwen3TTSModel",
    "VoiceClonePromptItem",
    "Qwen3TTSTokenizer",
]
