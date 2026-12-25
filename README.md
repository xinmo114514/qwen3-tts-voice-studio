<div align="center">

# Qwen3-TTS Voice Studio

**中文优先的本地声音克隆与长文语音创作台**

用一段参考音频和一份文稿，在本地完成可中断、可续接、可逐段修复的语音合成。

[![License](https://img.shields.io/badge/License-Apache--2.0%20%2B%200BSD-2563eb?style=flat-square)](LICENSING.md)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Gradio](https://img.shields.io/badge/Gradio-5.50-FF7C00?style=flat-square&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20tested-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Upstream](https://img.shields.io/badge/Upstream-QwenLM%2FQwen3--TTS-6b7280?style=flat-square)](https://github.com/QwenLM/Qwen3-TTS)

[界面预览](#screenshots--界面预览) · [核心功能](#features--核心功能) · [快速开始](#quick-start--快速开始) · [使用教程](#usage--使用教程) · [技术架构](#architecture--技术架构) · [许可证](#license--许可证)

</div>

> **English overview:** Qwen3-TTS Voice Studio is a Chinese-first, local Gradio studio built on [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS). It focuses on long-form voice cloning that can survive interruptions: each segment is persisted, synthesis runs in an isolated worker process, completed jobs can be resumed, and individual segments can be inspected or regenerated. The repository also keeps the upstream Python library and fine-tuning code.

---

## Screenshots · 界面预览

以下截图来自本项目实际运行的中文 WebUI。演示使用一段由本地语音合成工具生成的虚拟参考音频，不包含真实人物录音或个人任务数据。

### Main Workspace · 克隆并合成

上传参考音频、填写对应文本，再输入待合成文稿。中文界面默认开启智能分段和数字规范朗读，长文本会按段保存。

![主工作台：参考音频、合成文本与任务管理](docs/images/workspace.png)

### Results · 合成结果

任务完成后，试听与下载区域会显示成品音频；任务状态区同步显示进度和结果摘要。

![合成完成后的试听区域与任务状态](docs/images/result.png)

### Task Management · 分段试听与重生成

历史任务按段保存。选择任务后可以查看每个片段的送模文本、生成步数、结束标记和分段音频，并只重生成选中的片段。

![任务管理：历史任务与分段试听重生成](docs/images/task-management.png)

### Voice Library · 保存与加载音色

将参考音频和文本编码为可复用的 `.pt` 音色文件，下次直接加载后合成新文稿。

![音色库：保存与加载音色文件](docs/images/voice-library.png)

---

## Introduction · 项目介绍

### 它解决什么问题

Qwen3-TTS 提供了高质量的声音克隆能力，但把模型变成日常可用的长文配音工具，还会遇到几类工程问题：

- 长文合成耗时较长，浏览器刷新、进程退出或单段卡死不应该让整篇工作归零。
- 中文数字、日期、百分比在语音里的读法经常不符合上下文。
- 长文中的个别片段可能静音、截断或生成异常，整篇重来代价很高。
- 用户需要看到任务进行到哪一段，并能停止、续接、导出或只修复失败片段。
- 本地部署时，参考音频和文稿属于私人数据，不应默认上传到第三方服务。

### 为什么开发这个项目

本项目最初用于本地中文配音生产：希望保留 Qwen3-TTS 的声音克隆质量，同时把“长文、可恢复、可检查、可修复”做成默认工作流，而不是依赖临时脚本。于是我们在上游代码之上增加了中文 Gradio 工作台、独立推理子进程、任务清单与分段落盘、中文数字规范化、质量检查、音量均衡和分段修复工具。

### 设计思路

- **先保存，再继续。** 每个片段单独写入 WAV，任务状态写入 `task.json`；重新启动后可以只处理未完成片段。
- **推理进程隔离。** WebUI 父进程只负责调度与展示，模型加载和生成放在独立 worker 中；worker 异常时可以重启并继续任务。
- **顺序交付不被打乱。** 实验性的双段并行只改变生成调度，合并、播放和导出仍按原稿顺序。
- **保守的质量处理。** 自动检查只基于波形、结束标记和生成状态做有限判断，不把“检测到结束标记”冒充逐字准确率。
- **修复不破坏成品。** 片段重生成先在旁边生成新版本，新分段和合并成品都写好后才替换旧版本。
- **本地优先。** 默认只监听 `127.0.0.1`；任务、参考音频记忆和音色文件都保存在本机目录。

### 适用场景

- 小说、文章、课程稿的中文长文配音
- 视频解说、播客或内部原型的快速试听
- 需要保留参考音色并反复制作多篇内容的本地工作流
- 研究中文 TTS 分段、数字读法和长文稳定性的实验

### 主要优势

- 中文界面，默认面向普通话长文工作流
- 参考音频、文稿和成品都在本地处理
- 任务可停止、可续接、可导出，已完成片段不重复生成
- 支持逐段试听和单段修复，不必整篇重跑
- 保留上游 Python 库与微调代码，便于继续二次开发

---

## Features · 核心功能

| 功能 | 说明 | 使用位置 |
| --- | --- | --- |
| 声音克隆工作台 | 上传或录制参考音频，填写参考文本；支持“仅用说话人向量”模式，适合没有逐字稿的参考音频 | 「克隆并合成」标签页 |
| 智能分段与数字规范朗读 | 按句子切分长文本，换行作为硬边界；规范中文年份、日期、百分比和明确数量，保留型号、编号和裸数字 | 「合成内容」区域 |
| 可恢复任务 | 每段独立落盘，支持停止、继续、导出已完成音频和删除任务；超时、卡死或异常退出后可续接 | 「任务管理」区域 |
| 独立推理进程 | 模型加载、编码和生成在子进程中执行；父进程监控心跳，异常时重建 worker | 自动启用，无需额外配置 |
| 分段试听与重生成 | 查看送模文本、生成步数、结束标记、分段音频；可只重生成选中片段，并可选择按更短的句子重生成 | 「分段试听与重生成」区域 |
| 音色库 | 将参考音频编码成 `.pt` 音色文件，之后加载即可合成新文本 | 「保存 / 加载音色」标签页 |
| 合成质量检查 | 检查空音频、非有限值、异常时长、静音和 token 上限截断；失败片段按策略重试一次 | 合成过程中自动执行 |
| 音量均衡 | 可选的轻量 RMS 均衡：目标 −21 dBFS、单段增益 ±6 dB、峰值限制 −1 dBFS；不做动态压缩或语速拉伸 | 「合成参数」→「音量均衡」 |
| 长文生成模式 | 默认逐段稳定；可选实验性的“相近短段双并行”和“长段按句双并行” | 「合成参数」→「长文生成模式」 |
| 参考音频记忆 | 可选记住上次参考音频与文本，刷新页面或重启后恢复；默认关闭 | 「参考声音」区域 |
| 模型与运行时选项 | 支持 Base 声音克隆，以及 CustomVoice、VoiceDesign 对应的中文界面；可配置设备、精度、注意力后端、批大小、预热、监听地址和端口 | 启动参数 / 环境变量 |
| 本地验证工具 | 生成长文速度 A/B 报告和中文朗读质量对照 WAV，便于人工试听，不修改旧任务 | `tools/` 目录 |

> **范围说明：** 本仓库的完整任务持久化、续接和分段修复流程主要针对 `Qwen3-TTS-12Hz-0.6B-Base` 验证。CustomVoice 和 VoiceDesign 复用同一中文界面框架，但未在本文档的验证环境中逐一进行真实模型听检。更大的 1.7B 模型请根据自己的显存和延迟要求自行评估。

### 质量检查不是逐字校验

自动质检能发现明显无效的音频和部分截断风险，但无法可靠判断多音字、漏词、重复或句尾语义是否完全正确。`manual_review: pending` 只表示文件已生成，不代表已经完成人工听检。正式发布前仍建议逐句试听。

---

## Architecture · 技术架构

### 技术栈

| 层级 | 技术 |
| --- | --- |
| 语言与包管理 | Python 3.9+（验证环境为 3.12.8），`setuptools`，`pyproject.toml` |
| 深度学习 | PyTorch 2.6.0+cu124（验证环境），Transformers 4.57.3，Accelerate 1.12.0，torchaudio |
| Web UI | Gradio 5.50.x，独立 CSS 主题 |
| 音频处理 | NumPy，librosa，SoundFile，标准库 `wave` |
| 模型推理 | Qwen3-TTS 模型实现与 tokenizer（来自上游），`onnxruntime`，`einops` |
| 测试 | pytest，假 worker 用于验证调度、续接、失败恢复与 UI 行为 |

### 模块关系

```mermaid
flowchart LR
    U[浏览器] --> UI["Gradio UI<br/>qwen_tts/cli/demo_cn.py"]
    UI --> M["InferenceManager<br/>qwen_tts/jobs/manager.py"]
    M <-->|"JSON 行协议<br/>stdin / stdout"| W["隔离推理 worker<br/>qwen_tts/jobs/worker.py"]
    W --> T["Qwen3TTSModel<br/>qwen_tts/inference"]
    M --> S["TaskStore<br/>qwen_tts/jobs/store.py"]
    S --> D[("task.json + segments/*.wav<br/>+ combined.wav")]
    UI --> R["ReferenceMemoryStore<br/>可选参考音频记忆"]
    M --> Q["质量检查 / 重试策略"]
    W --> Q
    W --> L["音量均衡 / 音频 I/O"]
```

### 主要模块

| 模块 | 职责 |
| --- | --- |
| `qwen_tts/cli/demo_cn.py` | 中文 Gradio 工作台：界面、参数、任务选择、状态刷新、分段试听与重生成 |
| `qwen_tts/jobs/manager.py` | 父进程调度：worker 生命周期、任务线程、进度监控、恢复与重试、任务合并 |
| `qwen_tts/jobs/worker.py` | 子进程推理：加载模型、编码参考音色、逐段/批量合成、上报事件 |
| `qwen_tts/jobs/store.py` | 任务清单、原子写入、任务目录、分段和成品管理 |
| `qwen_tts/jobs/protocol.py` | 父子进程消息类型、状态与默认超时 |
| `qwen_tts/jobs/quality.py` | 波形质量检查、EOS 追踪、生成参数解析 |
| `qwen_tts/jobs/audio_io.py` | PCM16 WAV 读写、试听转换、拼接等音频工具 |
| `qwen_tts/jobs/prompt_io.py` | `.pt` 音色文件的保存与加载校验 |
| `qwen_tts/jobs/longform_speed.py` | 实验性长文调度：相近短段配对、按自然句切分、顺序交付 |
| `qwen_tts/text_utils.py` | 句子分割、长句强制切分、换行硬边界与合并 |
| `qwen_tts/text_normalize.py` | 中文年份、日期、百分比和明确数量的读法规范化 |
| `qwen_tts/loudness.py` | 保守的恒定增益 RMS 均衡 |
| `qwen_tts/runtime.py` | 根据设备和精度选择 dtype 与注意力后端 |
| `qwen_tts/cli/reference_memory.py` | 参考音频记忆的本地持久化与完整性校验 |
| `start_webui.py` | 推荐的启动器：参数解析、环境变量、默认本地监听 |

---

## Quick Start · 快速开始

### 环境要求

- **操作系统：** Windows 10/11 已验证；Linux/macOS 可按相同 Python 流程安装。
- **Python：** 3.10–3.12 推荐，验证环境为 3.12.8；项目元数据要求 3.9+。
- **GPU：** 推荐 NVIDIA GPU。本文档的验证环境为 RTX 2060 SUPER 8 GB，使用 0.6B Base 模型。
- **CPU：** 可以运行，但长文合成会明显更慢；建议先用短句验证。
- **磁盘：** 预留数 GB 用于 Python 依赖和模型缓存；模型权重不包含在本仓库中。
- **其他：** 首次运行需要联网下载模型，或提前用 Hugging Face / ModelScope 下载到本地目录。`ffmpeg` 建议安装，用于处理非 WAV 上传格式。

### 1. 克隆仓库

```bash
git clone https://github.com/xinmo114514/qwen3-tts-voice-studio.git
cd qwen3-tts-voice-studio
```

### 2. 创建隔离的 Python 环境

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS：

```bash
source .venv/bin/activate
```

### 3. 安装 PyTorch 与项目

先在虚拟环境中安装与你的 GPU 匹配的 PyTorch，再安装本项目。以下是本项目验证过的 CUDA 12.4 组合：

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e ".[dev]"
```

没有 NVIDIA GPU 时，可改用 CPU 版 PyTorch：

```bash
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

> 如果安装后 Gradio 被升级到 6.x，而界面出现参数弃用或 API 变化，请回到 `gradio>=5.50,<6`。本仓库的 `pyproject.toml` 已限制该范围。

### 4. 启动 WebUI

默认使用 `Qwen/Qwen3-TTS-12Hz-0.6B-Base`，自动选择可用设备，并监听本机 `127.0.0.1:8000`：

```bash
python start_webui.py
```

启动后在浏览器打开：

```text
http://127.0.0.1:8000
```

首次合成时，worker 会从 Hugging Face 下载模型（如果本机缓存中还没有）。也可以用环境变量或命令行参数显式指定：

```bash
python start_webui.py \
  --model Qwen/Qwen3-TTS-12Hz-0.6B-Base \
  --device cuda:0 \
  --dtype auto \
  --attention auto \
  --batch-size 1 \
  --host 127.0.0.1 \
  --port 8000
```

Windows 用户也可以双击或运行：

```bat
start_webui_cn.bat
```

安装后还可以使用入口命令（等价于上游的中文界面入口）：

```bash
qwen-tts-studio Qwen/Qwen3-TTS-12Hz-0.6B-Base --device cuda:0 --port 8000
```

### 5. 离线准备模型（可选）

如果启动时下载较慢，可以预先下载 0.6B Base 模型：

```bash
python -m pip install -U "huggingface_hub[cli]"
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/Qwen3-TTS-12Hz-0.6B-Base
python start_webui.py --model models/Qwen3-TTS-12Hz-0.6B-Base
```

中国大陆网络也可以使用 ModelScope（来自上游说明）：

```bash
python -m pip install -U modelscope
modelscope download --model Qwen/Qwen3-TTS-12Hz-0.6B-Base --local_dir ./models/Qwen3-TTS-12Hz-0.6B-Base
python start_webui.py --model ./models/Qwen3-TTS-12Hz-0.6B-Base
```

### 配置项

`start_webui.py` 直接读取环境变量，不会自动加载 `.env` 文件。可复制 [`.env.example`](.env.example) 作为清单，在 shell 中自行导出。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `QWEN_TTS_MODEL` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | Hugging Face 模型 id 或本地目录 |
| `QWEN_TTS_DEVICE` | 自动检测 | 例如 `cuda:0`、`cpu` |
| `QWEN_TTS_DTYPE` | `auto` | `auto`、`bfloat16`、`float16`、`float32` |
| `QWEN_TTS_ATTN` | `auto` | `auto`、`sdpa`、`eager`、`flash_attention_2` |
| `QWEN_TTS_BATCH_SIZE` | `1` | 批处理段数上限 |
| `QWEN_TTS_WARMUP` | `true` | 是否在模型加载后做一次短预热 |
| `QWEN_TTS_JOBS_DIR` | `outputs/voice_clone_jobs` | 任务与音色文件的根目录 |
| `QWEN_TTS_HOST` | `127.0.0.1` | 监听地址；仅在明确需要局域网访问时使用 `0.0.0.0` |
| `QWEN_TTS_PORT` | `8000` | HTTP 端口 |
| `QWEN_TTS_CONCURRENCY` | `16` | Gradio 队列并发上限 |

PowerShell 示例：

```powershell
$env:QWEN_TTS_MODEL = "models/Qwen3-TTS-12Hz-0.6B-Base"
$env:QWEN_TTS_DEVICE = "cuda:0"
python start_webui.py
```

Bash 示例：

```bash
export QWEN_TTS_MODEL="models/Qwen3-TTS-12Hz-0.6B-Base"
export QWEN_TTS_DEVICE="cuda:0"
python start_webui.py
```

### 常见问题

**`CUDA out of memory`**

先关闭其他占用显存的程序，保持 `--batch-size 1`，尝试 `--dtype float16` 或 `--attention sdpa`。0.6B Base 模型比 1.7B 更适合 8 GB 显存。若仍然不足，可先用 `--device cpu --dtype float32 --attention eager` 验证流程。

**模型下载失败或很慢**

使用上面的 `hf download` 或 ModelScope 命令提前下载，再用 `--model` 指向本地目录。Hugging Face 的网络问题不是项目代码错误，通常需要检查代理、镜像或离线模型路径。

**提示 `flash_attention_2` 不可用**

`flash_attention_2` 需要 Ampere 或更新架构，并需要安装 `flash-attn`。不确定时使用 `--attention auto` 或 `--attention sdpa`。

**麦克风无法录音**

浏览器通常只在 `localhost` 或 HTTPS 下允许麦克风。使用 `127.0.0.1` 访问即可；如果从其他设备访问，请通过 HTTPS 反向代理，并自行评估访问控制。

**端口被占用**

```bash
python start_webui.py --port 8010
```

**界面参数弃用警告**

本项目面向 Gradio 5.x。请确认 `pip show gradio` 的版本在 `5.50` 到 `<6` 之间，然后重新执行 `python -m pip install -e .`。

**合成很慢**

CPU 推理会明显慢于 GPU；长文还会按段顺序执行。先确认启动日志中的设备和精度，再用短句测试。实验性的双并行模式可能改变耗时，但需要用自己的文本做 A/B 试听后再决定是否采用。

**任务暂停或失败**

在「任务管理」中刷新历史任务，选择目标任务后点击「继续 / 重试」。也可以展开「分段试听与重生成」，查看失败片段的生成记录，只重生成该片段。

---

## Usage · 使用教程

### 1. 准备参考音频

打开「克隆并合成」标签页，在「参考声音」区域上传一段清晰的音频，或使用浏览器录音。参考音频应尽量满足：

- 只有一位说话人，背景噪声少，没有音乐或混响
- 建议使用 3–15 秒的清晰语音；过短或过长的参考可能影响克隆稳定性
- 填写「参考音频文本」，内容应与音频实际说出的文字一致
- 如果只有音色样本、没有对应文字，可勾选「仅用说话人向量」；界面会提示克隆效果可能降低
- 仅使用你本人或已获得明确授权的声音，不要克隆未经同意的真实人物

如果希望下次打开页面时自动恢复参考音频和文本，可勾选「下次继续使用此参考音频和文本」。该功能默认关闭，数据保存在本机。

### 2. 输入待合成文稿

在「待合成文本」中输入要朗读的内容：

- 可直接粘贴整段文字，系统按句子自动切分；换行会被当作硬边界，不会跨行合并
- 「数字规范朗读」会把中文年份、日期、百分比和明确数量转换成更稳定的读法，例如 `12.05%` 会按“百分之十二点零五”处理
- 版本号、编号、型号和无语境的裸数字会尽量保留原样
- 确认语种设置；默认 `Auto` 适合中文，也可按模型支持的语言手动选择

### 3. 选择合成参数

展开「合成参数」可以调整：

- **长文生成模式：** 默认「逐段稳定」。两个并行选项是实验功能，建议先保持默认。
- **音量均衡：** 默认开启。它只在合并成品时做轻量 RMS 均衡，不会改写原始分段 WAV。
- **句间静音：** 默认 300 ms；按你的成片节奏调整。
- **单段最大生成长度：** 默认 6144 tokens；除非明确知道原因，不建议随意降低。

### 4. 开始合成并观察进度

点击「开始合成」。任务会：

1. 把参考音频和文本写入任务目录；
2. 在独立 worker 中加载模型并编码参考音色；
3. 按分段生成并逐段保存 WAV；
4. 对每段做基础质量检查，必要时重试一次；
5. 合并为成品，并在「试听与结果」区域显示音频与任务状态。

生成期间可以点击「停止并保留」暂停任务。已经完成的片段不会被丢弃，后续可以继续。

### 5. 管理历史任务

「任务管理 · 历史与断点续接」区域会列出本地任务。常用操作：

- **刷新列表：** 重新读取任务目录
- **继续 / 重试：** 从尚未完成的片段继续
- **停止并保留：** 请求停止当前生成，但保留已保存片段
- **导出已完成音频：** 获取当前已合并的成品
- **删除任务：** 删除该任务目录（会删除该任务的分段和成品，操作前请确认）

任务默认保存在 `outputs/voice_clone_jobs/<task_id>/`，也可以通过 `QWEN_TTS_JOBS_DIR` 修改根目录。

### 6. 试听和修复单个片段

展开「分段试听与重生成」：

1. 选择历史任务；
2. 点击「加载片段」；
3. 在「片段」下拉框中选择要检查的一段；
4. 查看「送模文本与生成记录」，其中会显示最近一次生成的步数、token 上限、结束标记以及质量错误（如有）；
5. 如有必要，勾选「按更短的句子重生成」并点击「重生成选中片段」。

重生成会先写新片段和新成品，成功后才替换旧版本；失败时旧成品仍可播放。

### 7. 保存和复用音色

切换到「保存 / 加载音色」标签页：

- 上传参考音频和参考文本，点击「保存音色文件」，下载得到的 `.pt` 文件；
- 下次在「加载音色并合成」中上传该 `.pt` 文件，输入新文稿即可合成。

> **安全提示：** `.pt` 文件是 PyTorch 序列化格式，加载器虽然使用了 `weights_only=True` 并做结构校验，但仍建议只加载你自己生成或可信来源的音色文件。不要打开来源不明的 `.pt` 文件。

### 8. 本地验证工具

这些工具用于实验和听检，不会修改历史任务。先准备已有的 WebUI 任务目录和本地模型目录。

长文速度 A/B：

```bash
python tools/benchmark_longform_speed.py \
  --model "<本地模型目录>" \
  --source "<历史任务目录 1>" "<历史任务目录 2>" \
  --out outputs/longform_speed_ab \
  --runs 3
```

中文长文质量对照：

```bash
python tools/validate_longform_quality.py \
  --baseline-ref fa49a94 \
  --model "<本地模型目录>" \
  --reference-task "<包含参考音频的任务目录>" \
  --out outputs/longform_ab \
  --runs 3
```

通用 TTS 性能基准：

```bash
python tools/benchmark_tts.py --model "<本地模型目录>" --device cuda:0 --runs 3 --output outputs/benchmark.json
```

更多说明见 [`docs/longform-speed.md`](docs/longform-speed.md)、[`docs/zh-longform-quality.md`](docs/zh-longform-quality.md) 和 [`docs/generation_quality.md`](docs/generation_quality.md)。

---

## Project Structure · 项目目录结构

```text
.
├── qwen_tts/
│   ├── cli/
│   │   ├── demo.py                 # 上游英文/通用 Gradio 示例
│   │   ├── demo_cn.py              # 中文 Voice Studio
│   │   ├── reference_memory.py     # 参考音频记忆
│   │   └── webui_cn.css            # 中文工作台样式
│   ├── jobs/
│   │   ├── manager.py              # 父进程任务调度与 worker 监控
│   │   ├── worker.py               # 隔离推理 worker
│   │   ├── store.py                # 任务清单与文件落盘
│   │   ├── protocol.py             # 父子进程协议
│   │   ├── quality.py              # 质量检查、EOS 与生成参数
│   │   ├── audio_io.py             # WAV 读写、试听转换与拼接
│   │   ├── prompt_io.py            # .pt 音色文件读写
│   │   └── longform_speed.py       # 实验性长文调度
│   ├── inference/                  # Qwen3-TTS 模型封装
│   ├── core/                       # 上游模型与 tokenizer 实现
│   ├── text_utils.py               # 分句与长句切分
│   ├── text_normalize.py           # 中文数字规范朗读
│   ├── loudness.py                 # RMS 音量均衡
│   └── runtime.py                  # dtype / attention 选择
├── tests/                          # pytest 自动测试（含假 worker）
├── tools/                          # 本地基准与听检工具
├── docs/                           # 质量、长文和截图文档
├── assets/                         # 上游附带资源
├── finetuning/                     # 上游微调代码
├── examples/                       # 上游使用示例
├── start_webui.py                  # 推荐启动器
├── start_webui_cn.bat              # Windows 启动脚本
├── pyproject.toml                  # 包元数据与依赖
├── .env.example                    # 配置变量示例
├── LICENSE                         # Apache-2.0（仓库默认）
├── LICENSE-0BSD                    # 0BSD（仅列出的原创独立文件）
├── LICENSING.md                    # 许可证范围说明
└── NOTICE                          # 上游归属与修改说明
```

以下目录是运行时产物，默认被 `.gitignore` 忽略：

```text
outputs/                 # 任务、成品、试听与基准输出
models/                  # 本地下载的模型（如使用）
.venv/                   # 虚拟环境
```

---

## Development & Contributing · 开发与贡献

### 本地开发

```bash
python -m pip install -e ".[dev]"
python -m pytest tests -q
```

当前测试套件在 Python 3.12.8、PyTorch 2.6.0+cu124、Gradio 5.50.0 下通过 **304 项测试**（验证日期：2026-12-26）。测试大量使用 `tests/fake_worker.py` 模拟推理进程，因此不要求每次都加载真实模型；真实音频质量仍需要人工试听。

### 提交 Issue

请使用 GitHub Issues 并尽量附上：

- 操作系统、Python、PyTorch、Gradio、Transformers 版本
- 模型 id 或本地模型类型（不要粘贴私人模型路径）
- 复现步骤、预期结果与实际结果
- 脱敏后的日志或错误堆栈
- 问题发生在 WebUI、任务管理、音频质量还是安装阶段

### 提交 Pull Request

1. 从 `main` 创建主题分支；
2. 保持改动聚焦，不顺手重构无关模块；
3. 为新行为补充测试，尤其是任务状态、续接、分段和质量检查；
4. 运行 `python -m pytest tests -q`；
5. 在 PR 描述中说明动机、行为变化、测试方式和是否影响旧任务兼容性；
6. 涉及界面变化的，附上脱敏后的截图或短说明。

更多约定见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。安全问题请不要公开提交 Issue，按 [`SECURITY.md`](SECURITY.md) 处理。

### 上游代码与 Python API

本仓库保留了上游 `qwen_tts` 的模型封装、推理 API、示例和微调代码。若你需要使用 `Qwen3TTSModel` 直接进行 CustomVoice、VoiceDesign、VoiceClone 或 tokenizer 编解码，请参考上游仓库的 [Python API 文档](https://github.com/QwenLM/Qwen3-TTS#python-package-usage)；本 README 重点说明中文 Voice Studio 的部署与工作流。

---

## License · 许可证

本仓库采用**分层许可证**，不能把整个仓库简单标记为 0BSD：

- **仓库默认：Apache License 2.0。** 上游 Qwen3-TTS 代码、模型封装、微调代码以及带 `SPDX-License-Identifier: Apache-2.0` 或 Alibaba Qwen 版权声明的文件，继续遵循 [`LICENSE`](LICENSE) 和 [`NOTICE`](NOTICE)。
- **部分原创独立文件：0BSD。** 仅限 [`LICENSING.md`](LICENSING.md) 明确列出的文件，例如启动器、中文界面样式、参考音频记忆、运行时选择、长文调度和本地验证工具，遵循 [`LICENSE-0BSD`](LICENSE-0BSD)。
- **模型权重：** 不随本仓库分发，使用条款以对应模型仓库发布的信息为准。

之所以不把根 `LICENSE` 替换为 0BSD，是因为本项目是 Qwen3-TTS 的衍生作品，上游代码的 Apache-2.0 授权不能被项目维护者单方面改写。0BSD 只适用于可以合法由本项目作者许可的原创独立部分。完整范围见 [`LICENSING.md`](LICENSING.md)。

---

## Acknowledgements · 致谢

- **[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)**：本项目的上游基础，感谢 Alibaba Qwen Team 开源的模型实现、推理代码、示例与微调工具。
- **Qwen3-TTS Technical Report**：模型方法与应用背景请引用原论文：

  ```bibtex
  @article{Qwen3-TTS,
    title={Qwen3-TTS Technical Report},
    author={Hangrui Hu and Xinfa Zhu and Ting He and Dake Guo and Bin Zhang and Xiong Wang and Zhifang Guo and Ziyue Jiang and Hongkun Hao and Zishan Guo and Xinyu Zhang and Pei Zhang and Baosong Yang and Jin Xu and Jingren Zhou and Junyang Lin},
    journal={arXiv preprint arXiv:2601.15621},
    year={2026}
  }
  ```

- **[Gradio](https://www.gradio.app/)**：本地 Web 界面与队列。
- **[PyTorch](https://pytorch.org/)**、**[Transformers](https://huggingface.co/docs/transformers)**、**[Accelerate](https://huggingface.co/docs/accelerate)**：模型加载与推理运行时。
- **[NumPy](https://numpy.org/)**、**[librosa](https://librosa.org/)**、**[SoundFile](https://python-soundfile.readthedocs.io/)**：音频处理。
- **pytest**：自动测试。

完整的第三方版权与许可证信息以其各自发行包中的声明为准；本仓库的 [`NOTICE`](NOTICE) 仅说明本项目与上游 Qwen3-TTS 的关系。
