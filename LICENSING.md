# Licensing

This repository is a modified fork of
[QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS). Different parts of
the repository carry different licenses.

## Apache License 2.0 (repository default)

The upstream Qwen3-TTS code, model integration code, and files that carry an
`SPDX-License-Identifier: Apache-2.0` header or an Alibaba Qwen copyright
notice are distributed under the Apache License 2.0. See [LICENSE](LICENSE)
and [NOTICE](NOTICE).

Unless a file is listed below, the repository's default license is
Apache-2.0.

## 0BSD (selected original additions)

The following original, standalone additions are released under the 0BSD
License. See [LICENSE-0BSD](LICENSE-0BSD).

- `start_webui.py`
- `start_webui_cn.bat`
- `qwen_tts/cli/reference_memory.py`
- `qwen_tts/cli/webui_cn.css`
- `qwen_tts/jobs/longform_speed.py`
- `qwen_tts/loudness.py`
- `qwen_tts/runtime.py`
- `tools/benchmark_longform_speed.py`
- `tools/validate_longform_quality.py`

These files contain their own `SPDX-License-Identifier: 0BSD` notice. The
0BSD grant does **not** apply to upstream code, to modified upstream files,
or to model weights. Combining a 0BSD-licensed file with Apache-2.0 code
does not change the license of the Apache-2.0 code.

## Model weights and third-party assets

Model weights are not distributed in this repository. They are downloaded
separately from their model repositories, and their use is governed by the
terms published with each model. Third-party Python packages retain their
own licenses.

## Why the root license is not 0BSD

The root [LICENSE](LICENSE) must remain Apache-2.0 because a substantial part
of the code is derived from Qwen3-TTS. Replacing it with 0BSD for the whole
repository would misrepresent the upstream authors' license. The 0BSD grant
above is limited to original files where that relicensing is permissible.
