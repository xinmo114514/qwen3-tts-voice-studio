# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
# 中文本地化版本 + 分段进度显示 + 长文本分割 + 断点续接与防卡死守护
"""
Qwen3 TTS WebUI - 中文界面（支持分段进度 + 智能文本分割 + 任务持久化与断点续接）
"""

import argparse
import html
import json
import logging
import os
import re
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import torch

from .reference_memory import ReferenceMemoryStore
from ..jobs.audio_io import float_to_pcm16, read_wav_pcm16, write_wav_pcm16_atomic
from ..jobs.manager import InferenceManager
from ..jobs.longform_speed import PAIRED, SENTENCE_PAIRS, SEQUENTIAL, SPEED_MODES
from ..jobs.protocol import DEFAULT_SEGMENT_TIMEOUT_S, DEFAULT_STALL_TIMEOUT_S, DEFAULT_TAIL_SILENCE_MS
from ..jobs.quality import (
    AudioQualityError,
    append_generation_tracker,
    assess_audio_quality,
    create_generation_end_tracker,
    generation_params,
    resolve_generation_kwargs,
)
from ..jobs.store import TaskRecord, TaskStore
from ..text_normalize import normalize_zh
from ..text_utils import (
    ensure_sentence_end as _ensure_sentence_end,
    merge_audio_segments,
    split_text_into_sentences,
)


def _title_case_display(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("_", " ")
    return " ".join([w[:1].upper() + w[1:] if w else "" for w in s.split()])


def _build_choices_and_map(items: Optional[List[str]]) -> Tuple[List[str], Dict[str, str]]:
    if not items:
        return [], {}
    display = [_title_case_display(x) for x in items]
    mapping = {d: r for d, r in zip(display, items)}
    return display, mapping


def _dtype_from_str(s: str) -> torch.dtype:
    s = (s or "").strip().lower()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16", "half"):
        return torch.float16
    if s in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"不支持的 dtype: {s}. 请使用 bfloat16/float16/float32.")


def _normalize_audio(wav, eps=1e-12, clip=True):
    x = np.asarray(wav)
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        if info.min < 0:
            y = x.astype(np.float32) / max(abs(info.min), info.max)
        else:
            mid = (info.max + 1) / 2.0
            y = (x.astype(np.float32) - mid) / mid
    elif np.issubdtype(x.dtype, np.floating):
        y = x.astype(np.float32)
        m = np.max(np.abs(y)) if y.size else 0.0
        if m <= 1.0 + 1e-6:
            pass
        else:
            y = y / (m + eps)
    else:
        raise TypeError(f"不支持的数据类型: {x.dtype}")
    if clip:
        y = np.clip(y, -1.0, 1.0)
    if y.ndim > 1:
        y = np.mean(y, axis=-1).astype(np.float32)
    return y


def _audio_to_tuple(audio: Any) -> Optional[Tuple[np.ndarray, int]]:
    if audio is None:
        return None
    if isinstance(audio, tuple) and len(audio) == 2 and isinstance(audio[0], int):
        sr, wav = audio
        wav = _normalize_audio(wav)
        return wav, int(sr)
    if isinstance(audio, dict) and "sampling_rate" in audio and "data" in audio:
        sr = int(audio["sampling_rate"])
        wav = _normalize_audio(audio["data"])
        return wav, sr
    return None


def _wav_to_gradio_audio(wav: np.ndarray, sr: int) -> Tuple[int, np.ndarray]:
    # Gradio peak-normalizes floating-point tuples. PCM16 preserves the exact
    # absolute level used by file exports, including the -1dBFS peak headroom.
    return sr, float_to_pcm16(wav)


# 长文本分割与音频合并的默认参数（与 voice_clone 路径 UI 滑块的默认值保持一致）
_SPLIT_MAX_CHARS = 300
_SILENCE_MS = 300
_TAIL_SILENCE_MS = 120
# 非智能分段路径的 token 估算上限（talker 窗口 32768，留出余量）
_MAX_EST_TOKENS = 30000
_TOKEN_PER_CHAR = 2  # 中文约 1.5~2 token/字，保守取 2


def _check_segment_lengths(texts: List[str]) -> None:
    """估算每段 token 数，超出模型窗口（32k）时给出中文可读错误。"""
    for seg in texts:
        est = len(seg) * _TOKEN_PER_CHAR + 64
        if est > _MAX_EST_TOKENS:
            raise ValueError(
                f"该段文本过长（约 {len(seg)} 字，估算约 {est} token），"
                f"超出模型 32k 窗口，请开启智能分段或缩短文本"
            )


def _split_by_newline(text: str) -> List[str]:
    """按换行硬分段；超长手动行也按约 300 字目标兜底拆分。"""
    texts: List[str] = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or not any(ch.isalnum() for ch in line):
            continue
        if len(line) > _SPLIT_MAX_CHARS:
            # 250 chars with the splitter's 20% slack gives a hard ceiling
            # near the established 300-char target while preserving newlines.
            texts.extend(split_text_into_sentences(
                line,
                max_chars_per_sentence=250,
                min_chars_per_sentence=0,
            ))
        else:
            texts.append(_ensure_sentence_end(line))
    _check_segment_lengths(texts)
    return texts


def _generate_with_quality_retry(
    generate_fn: Callable[..., Tuple[List[np.ndarray], int]],
    text: str,
    gen_kwargs: Optional[Dict[str, Any]] = None,
    **call_kwargs: Any,
) -> Tuple[np.ndarray, int]:
    """Generate one WebUI segment, retrying once if its audio fails checks."""
    base_kwargs = dict(gen_kwargs or {})
    base_kwargs.update(call_kwargs)
    tts = getattr(generate_fn, "__self__", None)
    last_reason: Optional[str] = None

    for _attempt in range(2):
        tracker = create_generation_end_tracker(tts)
        resolved = resolve_generation_kwargs(tts, base_kwargs, quality_retry=_attempt > 0)
        logging.getLogger(__name__).info("generation_attempt=%s params=%s", _attempt + 1, generation_params(resolved))
        current_kwargs = append_generation_tracker(resolved, tracker)
        wavs, sample_rate = generate_fn(text=text, **current_kwargs)
        if not wavs:
            last_reason = "模型没有返回音频"
        else:
            eos_seen = tracker.eos_seen[0] if tracker is not None else None
            last_reason = assess_audio_quality(
                wavs[0],
                sample_rate,
                text,
                generation_steps=tracker.sample_steps[0] if tracker is not None else None,
                max_new_tokens=_generation_token_limit(tts, resolved),
                eos_seen=eos_seen,
            )
            if last_reason is None:
                return np.asarray(wavs[0], dtype=np.float32), int(sample_rate)

    raise AudioQualityError(f"音频质量检查连续两次未通过：{last_reason}")


def _generation_token_limit(tts: Any, gen_kwargs: Dict[str, Any]) -> int:
    if gen_kwargs.get("max_new_tokens") is not None:
        return int(gen_kwargs["max_new_tokens"])
    defaults = getattr(tts, "generate_defaults", {}) or {}
    return int(defaults.get("max_new_tokens", 4096))


def _normalize_text(text: str, enabled: bool, language: str = "Auto") -> str:
    """Apply Mandarin readouts only to Chinese or appropriate auto input."""
    lang = language.casefold()
    if not enabled or lang not in {"auto", "chinese"}:
        return text
    if lang == "auto" and not re.search(r"[\u3400-\u9fff]", text) and any(ch.isalpha() for ch in text):
        return text
    return normalize_zh(text)


def _completed_audio_for_tick(task_dir: Path, task: Any, previous: Optional[str]):
    if not task.combined or not task.combined.get("file"):
        return gr.update(), previous
    path = task_dir / task.combined["file"]
    try:
        revision = f"{path}:{path.stat().st_mtime_ns}"
    except FileNotFoundError:
        return gr.update(), previous
    if revision == previous:
        return gr.update(), previous
    wav, sr = read_wav_pcm16(path)
    return _wav_to_gradio_audio(wav, sr), revision


def _extract_model_meta_from_config(ckpt: str) -> Dict[str, Any]:
    """从本地或 Hub 缓存的 config.json 读取元数据，不加载模型权重。"""
    p = Path(ckpt)
    cfg_file = p / "config.json"
    if not cfg_file.is_file():
        if p.is_dir():
            cands = list(p.glob("**/config.json"))
            if cands:
                cfg_file = cands[0]
        else:
            from transformers.utils.hub import cached_file

            config_path = cached_file(ckpt, "config.json")
            if config_path is None:
                raise ValueError(f"模型配置 config.json 未找到: {ckpt}")
            cfg_file = Path(config_path)

    if cfg_file.is_file():
        with open(cfg_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        mt = data.get("tts_model_type", "base")
        tc = data.get("talker_config", {})
        langs = ["auto"]
        codec_langs = tc.get("codec_language_id", {})
        for k in codec_langs.keys():
            if "dialect" not in k:
                langs.append(k)
        spks = list(tc.get("spk_id", {}).keys())
        return {"model_kind": mt, "languages": langs, "speakers": spks}

    return {"model_kind": "base", "languages": ["auto"], "speakers": []}


def _detect_model_kind(ckpt: str, tts: Any) -> str:
    if tts is not None and hasattr(tts, "model"):
        mt = getattr(tts.model, "tts_model_type", None)
        if mt in ("custom_voice", "voice_design", "base"):
            return mt
    meta = _extract_model_meta_from_config(ckpt)
    return meta["model_kind"]


def _studio_header(model_kind: str, ckpt: str) -> str:
    """Small, self-contained header; model metadata is always rendered as text."""
    modes = {
        "base": ("声音克隆", "用一段参考音频，赋予文字熟悉的声音。支持长文本合成与断点续接。"),
        "custom_voice": ("定制音色", "选择说话人，用语气指令为文字增添表达。"),
        "voice_design": ("音色设计", "描述你想要的声音，让文字拥有独特的表达。"),
    }
    mode, description = modes.get(model_kind, modes["base"])
    model_name = next(
        (part[len("models--"):].replace("--", "/") for part in Path(ckpt).parts if part.startswith("models--")),
        Path(ckpt).name or "未指定模型",
    )
    return f"""
<header class="tts-hero">
  <div class="tts-hero-copy">
    <div class="tts-eyebrow"><span class="tts-brand-mark" aria-hidden="true">Q</span> QWEN3 TTS <span class="tts-eyebrow-divider">/</span> VOICE STUDIO</div>
    <h1>语音创作台<span class="tts-mode-badge">{html.escape(mode)}</span></h1>
    <p>{html.escape(description)}</p>
    <div class="tts-model-line"><span>当前模型</span><code>{html.escape(model_name)}</code></div>
  </div>
  <div class="tts-sound-mark" aria-hidden="true">
    <svg viewBox="0 0 200 100" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M8 45v10m14-20v30m14-34v38m14-25v12m14-40v68m14-58v48m14-42v36m14-58v80m14-65v50m14-37v24m14-42v60m14-46v32m14-23v14m14-12v10" stroke="currentColor" stroke-width="6" stroke-linecap="round"/>
    </svg>
    <span>TEXT INTO VOICE</span>
  </div>
</header>"""


def _card_heading(title: str, description: str, step: Optional[str] = None) -> str:
    step_html = f'<span class="tts-step">{html.escape(step)}</span>' if step else ""
    return (
        f'<div class="tts-card-heading">{step_html}<div><h2>{html.escape(title)}</h2>'
        f'<p>{html.escape(description)}</p></div></div>'
    )


def build_demo(
    tts: Optional[Any] = None,
    ckpt: str = "",
    gen_kwargs_default: Optional[Dict[str, Any]] = None,
    manager: Optional[InferenceManager] = None,
) -> gr.Blocks:
    gen_kwargs_default = gen_kwargs_default or {}

    # 提取模型元数据（无需在主进程加载权重）
    if manager is not None:
        meta = _extract_model_meta_from_config(ckpt)
        model_kind = meta["model_kind"]
        supported_langs_raw = meta["languages"]
        supported_spks_raw = meta["speakers"]
    elif tts is not None:
        model_kind = _detect_model_kind(ckpt, tts)
        supported_langs_raw = None
        if callable(getattr(tts.model, "get_supported_languages", None)):
            supported_langs_raw = tts.model.get_supported_languages()
        supported_spks_raw = None
        if callable(getattr(tts.model, "get_supported_speakers", None)):
            supported_spks_raw = tts.model.get_supported_speakers()
    else:
        raise ValueError("必须提供 tts 或 manager 参数")

    lang_choices_disp, lang_map = _build_choices_and_map([x for x in (supported_langs_raw or [])])
    spk_choices_disp, spk_map = _build_choices_and_map([x for x in (supported_spks_raw or [])])

    def _gen_common_kwargs() -> Dict[str, Any]:
        return dict(gen_kwargs_default)

    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        font=[gr.themes.Font(name) for name in ["Segoe UI", "Microsoft YaHei", "PingFang SC", "sans-serif"]],
        font_mono=[gr.themes.Font(name) for name in ["Cascadia Code", "Consolas", "monospace"]],
        radius_size="lg",
    ).set(
        body_background_fill="#f5f7fc",
        body_background_fill_dark="#101827",
        body_text_color="#18243b",
        body_text_color_dark="#e8eef9",
        block_background_fill="transparent",
        block_background_fill_dark="transparent",
        block_border_width="0px",
        block_border_width_dark="0px",
        block_shadow="none",
        block_shadow_dark="none",
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        block_label_text_color="#62718a",
        block_label_text_color_dark="#b0bdd3",
        block_label_padding="0px",
        block_label_border_width="0px",
        block_label_border_width_dark="0px",
        block_label_text_size="12px",
        block_title_text_weight="600",
        input_background_fill="#f8faff",
        input_background_fill_dark="#152136",
        input_border_color="#dce3f0",
        input_border_color_dark="#34445c",
        button_primary_background_fill="#4f5de4",
        button_primary_background_fill_hover="#404ecb",
        button_primary_background_fill_dark="#6674f4",
        button_primary_background_fill_hover_dark="#7b87ff",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_primary_border_color="#4f5de4",
        button_primary_border_color_dark="#6674f4",
        button_secondary_background_fill="#f0f3fa",
        button_secondary_background_fill_hover="#e5eaf5",
        button_secondary_background_fill_dark="#26344a",
        button_secondary_background_fill_hover_dark="#34445c",
        button_large_text_size="16px",
    )
    css = Path(__file__).with_name("webui_cn.css").read_text(encoding="utf-8")

    with gr.Blocks(theme=theme, css=css, title="Qwen3 TTS · 语音创作台") as demo:
        gr.HTML(_studio_header(model_kind, ckpt), elem_classes="tts-header", padding=False)
        with gr.Accordion("模型信息", open=False, elem_classes="tts-model-details"):
            gr.HTML(f'<div class="tts-model-path"><span>模型路径</span><code>{html.escape(ckpt)}</code></div>', padding=False)
        # ── 模式 1: 定制音色 (custom_voice) ───────────────────────────────────
        if model_kind == "custom_voice":
            with gr.Row(elem_classes="tts-workspace"):
                with gr.Column(scale=3, elem_classes=["tts-card", "tts-input-card"]):
                    gr.HTML(_card_heading("合成内容", "选择说话人，输入文本与表达方式。", "01"), padding=False)
                    text_in = gr.Textbox(
                        label="待合成文本",
                        lines=4,
                        placeholder="输入要合成语音的文本...",
                        elem_classes="tts-script",
                    )
                    with gr.Row():
                        lang_in = gr.Dropdown(
                            label="语种",
                            choices=lang_choices_disp,
                            value="Auto",
                            interactive=True,
                        )
                        spk_in = gr.Dropdown(
                            label="说话人",
                            choices=spk_choices_disp,
                            value="Vivian",
                            interactive=True,
                        )
                    instruct_in = gr.Textbox(
                        label="控制指令（可选）",
                        lines=2,
                        placeholder="例如：用伤心的语气说",
                    )
                    normalize_in = gr.Checkbox(
                        label="数字规范朗读",
                        value=True,
                        info="把「2020年」读成「二零二零年」、「3月15日」读成「三月十五日」",
                    )
                    loudness_in = gr.Checkbox(label="音量均衡", value=True, info="轻度统一各段音量，保留原始语速与情绪起伏。")
                    btn = gr.Button("开始合成", variant="primary", elem_classes="tts-primary")
                with gr.Column(scale=2, elem_classes=["tts-card", "tts-result-card"]):
                    gr.HTML(_card_heading("试听与结果", "合成完成后，可在这里试听与下载。", "02"), padding=False)
                    audio_out = gr.Audio(label="合成结果", type="numpy", elem_classes="tts-result-audio")
                    err = gr.Textbox(label="任务状态", lines=2, interactive=False, elem_classes="tts-status")
                    gr.Markdown("每一段文本都会依次合成，完成后自动合并为完整音频。", elem_classes="tts-hint")

            def run_instruct(text: str, lang_disp: str, spk_disp: str, instruct: str, do_normalize: bool, do_loudness: bool = True, progress=gr.Progress()):
                try:
                    if not text or not text.strip():
                        return None, "⚠️ 请输入要合成的文本"
                    if not spk_disp:
                        return None, "⚠️ 请选择说话人"
                    language = lang_map.get(lang_disp, "Auto")
                    speaker = spk_map.get(spk_disp, spk_disp)
                    kwargs = _gen_common_kwargs()

                    text = _normalize_text(text, do_normalize, language)
                    texts = _split_by_newline(text)
                    progress(0, desc="⏳ 准备中...")

                    all_wavs = []
                    for i, seg in enumerate(texts):
                        progress((i + 1) / len(texts), f"🔊 合成中 {i+1}/{len(texts)}")
                        if manager is not None:
                            wav, sr = manager.synth_oneshot_segment(
                                mode="custom_voice",
                                text=seg,
                                language=language,
                                speaker=speaker,
                                instruct=(instruct or "").strip() or None,
                                gen_kwargs=kwargs,
                            )
                        else:
                            wav, sr = _generate_with_quality_retry(
                                tts.generate_custom_voice,
                                seg,
                                kwargs,
                                language=language,
                                speaker=speaker,
                                instruct=(instruct or "").strip() or None,
                            )
                        all_wavs.append(wav)

                    combined = merge_audio_segments(all_wavs, silence_ms=_SILENCE_MS, sr=sr, tail_silence_ms=_TAIL_SILENCE_MS, normalize_loudness=do_loudness)
                    return _wav_to_gradio_audio(combined, sr), f"✅ 全部完成！共 {len(texts)} 段"
                except Exception as e:
                    return None, f"❌ 错误: {type(e).__name__}: {e}"

            btn.click(
                run_instruct,
                inputs=[text_in, lang_in, spk_in, instruct_in, normalize_in, loudness_in],
                outputs=[audio_out, err],
            )

        # ── 模式 2: 音色设计 (voice_design) ───────────────────────────────────
        elif model_kind == "voice_design":
            with gr.Row(elem_classes="tts-workspace"):
                with gr.Column(scale=3, elem_classes=["tts-card", "tts-input-card"]):
                    gr.HTML(_card_heading("设计你的声音", "输入文本，用自然语言描述音色与语气。", "01"), padding=False)
                    text_in = gr.Textbox(
                        label="待合成文本",
                        lines=4,
                        value="It's in the top drawer... wait, it's empty? No way, that's impossible! I'm sure I put it there!",
                        elem_classes="tts-script",
                    )
                    with gr.Row():
                        lang_in = gr.Dropdown(
                            label="语种",
                            choices=lang_choices_disp,
                            value="Auto",
                            interactive=True,
                        )
                    design_in = gr.Textbox(
                        label="音色描述指令",
                        lines=3,
                        value="用一种难以置信的、略带恐慌的语气说。",
                    )
                    normalize_in = gr.Checkbox(
                        label="数字规范朗读",
                        value=True,
                        info="把「2020年」读成「二零二零年」、「3月15日」读成「三月十五日」",
                    )
                    loudness_in = gr.Checkbox(label="音量均衡", value=True, info="轻度统一各段音量，保留原始语速与情绪起伏。")
                    btn = gr.Button("开始合成", variant="primary", elem_classes="tts-primary")
                with gr.Column(scale=2, elem_classes=["tts-card", "tts-result-card"]):
                    gr.HTML(_card_heading("试听与结果", "合成完成后，可在这里试听与下载。", "02"), padding=False)
                    audio_out = gr.Audio(label="合成结果", type="numpy", elem_classes="tts-result-audio")
                    err = gr.Textbox(label="任务状态", lines=2, interactive=False, elem_classes="tts-status")
                    gr.Markdown("修改音色描述，可以探索不同的声音与表达方式。", elem_classes="tts-hint")

            def run_voice_design(text: str, lang_disp: str, design: str, do_normalize: bool, do_loudness: bool = True, progress=gr.Progress()):
                try:
                    if not text or not text.strip():
                        return None, "⚠️ 请输入要合成的文本"
                    if not design or not design.strip():
                        return None, "⚠️ 请填写音色描述指令"
                    language = lang_map.get(lang_disp, "Auto")
                    kwargs = _gen_common_kwargs()

                    text = _normalize_text(text, do_normalize, language)
                    texts = _split_by_newline(text)
                    all_wavs = []
                    for i, seg in enumerate(texts):
                        progress((i + 1) / len(texts), f"🔊 合成中 {i+1}/{len(texts)}")
                        if manager is not None:
                            wav, sr = manager.synth_oneshot_segment(
                                mode="voice_design",
                                text=seg,
                                language=language,
                                instruct=design.strip(),
                                gen_kwargs=kwargs,
                            )
                        else:
                            wav, sr = _generate_with_quality_retry(
                                tts.generate_voice_design,
                                seg,
                                kwargs,
                                language=language,
                                instruct=design.strip(),
                            )
                        all_wavs.append(wav)

                    combined = merge_audio_segments(all_wavs, silence_ms=_SILENCE_MS, sr=sr, tail_silence_ms=_TAIL_SILENCE_MS, normalize_loudness=do_loudness)
                    return _wav_to_gradio_audio(combined, sr), f"✅ 全部完成！共 {len(texts)} 段"
                except Exception as e:
                    return None, f"❌ 错误: {type(e).__name__}: {e}"

            btn.click(
                run_voice_design,
                inputs=[text_in, lang_in, design_in, normalize_in, loudness_in],
                outputs=[audio_out, err],
            )

        # ── 模式 3: 声音克隆 (base) ──────────────────────────────────────────
        else:
            def _build_task_controls(prefix: str):
                with gr.Accordion("任务管理 · 历史与断点续接", open=True, elem_id=f"{prefix}-tasks", elem_classes="tts-tasks"):
                    gr.Markdown("长文本按段保存。停止后仍保留已完成内容，可继续合成或导出。", elem_classes="tts-hint")
                    with gr.Row():
                        task_dropdown = gr.Dropdown(
                            label="历史任务",
                            choices=[],
                            value=None,
                            interactive=True,
                            scale=4,
                        )
                        refresh_btn = gr.Button("刷新列表", scale=1)
                    with gr.Row(elem_classes="tts-task-actions"):
                        resume_btn = gr.Button("继续 / 重试", variant="secondary")
                        stop_btn = gr.Button("停止并保留", variant="stop", elem_classes="tts-stop")
                        export_btn = gr.Button("导出已完成音频")
                        delete_btn = gr.Button("删除任务", elem_classes="tts-danger")
                    with gr.Row():
                        partial_file = gr.File(label="已完成音频下载", height=100, elem_classes="tts-download-file")
                    with gr.Accordion("分段试听与重生成", open=False):
                        with gr.Row():
                            segment_picker = gr.Dropdown(label="片段", choices=[], interactive=True, scale=4)
                            segment_refresh = gr.Button("加载片段", scale=1)
                        segment_text = gr.Textbox(label="送模文本与生成记录", interactive=False, lines=4)
                        segment_audio = gr.Audio(label="分段音频", interactive=False)
                        split_repair = gr.Checkbox(label="按更短的句子重生成", value=True)
                        repair_btn = gr.Button("重生成选中片段")
                    with gr.Accordion("超时与自动恢复设置", open=False, elem_classes="tts-advanced"):
                        with gr.Row():
                            stall_slider = gr.Slider(
                                label="⏱️ 无进展判定卡死时间（秒）",
                                minimum=30,
                                maximum=600,
                                value=180,
                                step=10,
                                info="在此时间内若无任何 token 生成步数进展，将触发安全恢复并重试",
                            )
                            segment_slider = gr.Slider(
                                label="⏱️ 单段最长生成限制（秒）",
                                minimum=120,
                                maximum=1800,
                                value=900,
                                step=30,
                                info="单段文本合成若超过此时长限制，将触发安全恢复并重试",
                            )
                return (
                    task_dropdown,
                    refresh_btn,
                    resume_btn,
                    stop_btn,
                    export_btn,
                    delete_btn,
                    partial_file,
                    stall_slider,
                    segment_slider,
                    (segment_picker, segment_refresh, segment_text, segment_audio, split_repair, repair_btn),
                )

            with gr.Tabs(elem_classes="tts-tabs"):
                # ── Tab 1: 🎯 克隆并合成 ────────────────────────────────────
                with gr.Tab("克隆并合成"):
                    with gr.Row(elem_classes="tts-workspace"):
                        with gr.Column(scale=3, elem_classes=["tts-card", "tts-reference-card"]):
                            gr.HTML(_card_heading("参考声音", "上传或录制一段清晰的声音。", "01"), padding=False)
                            ref_audio = gr.Audio(
                                label="参考音频",
                                interactive=False,
                            )
                            ref_text = gr.Textbox(
                                label="参考音频文本",
                                interactive=False,
                                lines=2,
                                placeholder='请填写参考音频对应的文字（必填，除非勾选"仅用说话人向量"）',
                            )
                            xvec_only = gr.Checkbox(
                                label="仅用说话人向量",
                                value=False,
                                interactive=False,
                                info="开启后无需参考文本，但克隆效果可能降低。",
                            )
                            remember_ref = gr.Checkbox(
                                label="下次继续使用此参考音频和文本",
                                value=False,
                                interactive=False,
                                info="勾选后自动记住；刷新页面或重启程序后恢复。取消后停止记忆。",
                            )
                            reference_status = gr.Markdown("正在读取参考记忆…", elem_classes="tts-hint")

                        with gr.Column(scale=5, elem_classes=["tts-card", "tts-input-card"]):
                            gr.HTML(_card_heading("合成内容", "输入新文本，长内容会自动分段处理。", "02"), padding=False)
                            text_in = gr.Textbox(
                                label="待合成文本",
                                lines=6,
                                elem_classes="tts-script",
                                placeholder="输入要合成语音的文本\n支持按换行分段，也可输入整段文字自动按句子分割\n长文本将逐段自动存盘，即使卡死或退出也能继续！",
                            )
                            with gr.Row(elem_classes="tts-options"):
                                lang_in = gr.Dropdown(
                                    label="语种",
                                    choices=lang_choices_disp,
                                    value="Auto",
                                    interactive=True,
                                )
                                auto_split = gr.Checkbox(
                                    label="智能分段",
                                    value=True,
                                    info="自动按句子分割长文本（约300字/段）",
                                )
                                normalize_in = gr.Checkbox(
                                    label="数字规范朗读",
                                    value=True,
                                    info="规范化日期、百分比和明确数量，保留型号及编号。",
                                )
                            with gr.Accordion("合成参数", open=False, elem_classes="tts-advanced"):
                                longform_speed_in = gr.Dropdown(
                                    label="长文生成模式", value=SEQUENTIAL,
                                    choices=[("逐段稳定", SEQUENTIAL), ("相近短段双并行（实验）", PAIRED),
                                             ("长段按句双并行（实验）", SENTENCE_PAIRS)],
                                    info="仍按原文顺序输出；长段按句模式仅在启用智能分段时拆句。",
                                )
                                loudness_in = gr.Checkbox(label="音量均衡", value=True, info="只在合并时调整音量，原始分段音频保持不变。")
                                silence_ms = gr.Slider(
                                    label="句间静音",
                                    minimum=0,
                                    maximum=500,
                                    value=300,
                                    step=50,
                                    info="句子之间的静音时长（毫秒）",
                                )
                                max_tokens = gr.Slider(
                                    label="单段最大生成长度",
                                    minimum=1024,
                                    maximum=8192,
                                    value=6144,
                                    step=256,
                                    info="每段文本的最大生成token数（越大可生成更长句子）",
                                )
                            btn = gr.Button("开始合成", variant="primary", elem_classes="tts-primary")

                        with gr.Column(scale=4, elem_classes=["tts-card", "tts-result-card"]):
                            gr.HTML(_card_heading("试听与结果", "合成完成后，可在这里试听与下载。", "03"), padding=False)
                            audio_out = gr.Audio(label="合成结果", type="numpy", elem_classes="tts-result-audio")
                            err = gr.Textbox(label="任务状态", lines=4, interactive=False, elem_classes="tts-status")
                            gr.Markdown("任务进度会自动刷新。需要中途停止或续接时，请使用下方任务管理。", elem_classes="tts-hint")

                    (
                        task_dd,
                        ref_b,
                        res_b,
                        stp_b,
                        exp_b,
                        del_b,
                        part_f,
                        stall_s,
                        seg_s,
                        segment_controls,
                    ) = _build_task_controls("c1")

                # ── Tab 2: 💾 保存/加载音色 ─────────────────────────────────
                with gr.Tab("保存 / 加载音色"):
                    with gr.Row(elem_classes="tts-workspace"):
                        with gr.Column(scale=3, elem_classes=["tts-card", "tts-reference-card"]):
                            gr.HTML(_card_heading("保存音色", "把参考声音保存成可重复使用的音色文件。"), padding=False)
                            ref_audio_s = gr.Audio(label="参考音频", type="numpy")
                            ref_text_s = gr.Textbox(
                                label="参考音频文本",
                                lines=2,
                                placeholder='请填写参考音频对应的文字（必填，除非勾选"仅用说话人向量"）',
                            )
                            xvec_only_s = gr.Checkbox(
                                label="仅用说话人向量",
                                value=False,
                                info="开启后无需参考文本，但克隆效果可能降低。",
                            )
                            save_btn = gr.Button("保存音色文件", variant="primary", elem_classes="tts-primary")
                            prompt_file_out = gr.File(label="音色文件", height=110, elem_classes="tts-download-file")

                        with gr.Column(scale=5, elem_classes=["tts-card", "tts-input-card"]):
                            gr.HTML(_card_heading("加载音色并合成", "上传已保存的音色文件，直接开始新的创作。"), padding=False)
                            prompt_file_in = gr.File(label="上传音色文件", height=110)
                            text_in2 = gr.Textbox(
                                label="待合成文本",
                                lines=6,
                                elem_classes="tts-script",
                                placeholder="输入要合成语音的文本\n支持按换行分段，也可输入整段文字自动按句子分割",
                            )
                            with gr.Row(elem_classes="tts-options"):
                                lang_in2 = gr.Dropdown(
                                    label="语种",
                                    choices=lang_choices_disp,
                                    value="Auto",
                                    interactive=True,
                                )
                                auto_split2 = gr.Checkbox(
                                    label="智能分段",
                                    value=True,
                                    info="自动按句子分割长文本",
                                )
                                normalize_in2 = gr.Checkbox(
                                    label="数字规范朗读",
                                    value=True,
                                    info="规范化日期、百分比和明确数量，保留型号及编号。",
                                )
                            with gr.Accordion("合成参数", open=False, elem_classes="tts-advanced"):
                                longform_speed_in2 = gr.Dropdown(
                                    label="长文生成模式", value=SEQUENTIAL,
                                    choices=[("逐段稳定", SEQUENTIAL), ("相近短段双并行（实验）", PAIRED),
                                             ("长段按句双并行（实验）", SENTENCE_PAIRS)],
                                    info="仍按原文顺序输出；长段按句模式仅在启用智能分段时拆句。",
                                )
                                loudness_in2 = gr.Checkbox(label="音量均衡", value=True, info="只在合并时调整音量，原始分段音频保持不变。")
                                silence_ms2 = gr.Slider(
                                    label="句间静音",
                                    minimum=0,
                                    maximum=500,
                                    value=300,
                                    step=50,
                                    info="句子之间的静音时长（毫秒）",
                                )
                                max_tokens2 = gr.Slider(
                                    label="单段最大生成长度",
                                    minimum=1024,
                                    maximum=8192,
                                    value=6144,
                                    step=256,
                                    info="每段文本的最大生成token数（越大可生成更长句子）",
                                )
                            gen_btn2 = gr.Button("开始合成", variant="primary", elem_classes="tts-primary")

                        with gr.Column(scale=4, elem_classes=["tts-card", "tts-result-card"]):
                            gr.HTML(_card_heading("试听与结果", "保存与合成状态会显示在这里。"), padding=False)
                            audio_out2 = gr.Audio(label="合成结果", type="numpy", elem_classes="tts-result-audio")
                            err2 = gr.Textbox(label="任务状态", lines=4, interactive=False, elem_classes="tts-status")
                            gr.Markdown("音色文件可以重复使用。长文本任务同样支持停止、续接与部分导出。", elem_classes="tts-hint")

                    (
                        task_dd2,
                        ref_b2,
                        res_b2,
                        stp_b2,
                        exp_b2,
                        del_b2,
                        part_f2,
                        stall_s2,
                        seg_s2,
                        segment_controls2,
                    ) = _build_task_controls("c2")

            # ── 任务管理器事件绑定 ──────────────────────────────────────────
            if manager is None:
                raise RuntimeError("base 模式必须提供 manager")

            reference_store = ReferenceMemoryStore(manager.store.root.parent / "reference_memory")

            def restore_reference():
                snapshot = reference_store.load()
                audio = None
                if snapshot.audio is not None:
                    wav, sr = snapshot.audio
                    audio = _wav_to_gradio_audio(wav, sr)
                return (
                    gr.update(value=audio, interactive=True),
                    gr.update(value=snapshot.ref_text, interactive=True),
                    gr.update(value=snapshot.x_vector_only, interactive=True),
                    gr.update(value=snapshot.enabled, interactive=True),
                    snapshot.message or "自动记忆未开启。",
                )

            def _persist_reference(ref_aud, ref_txt: str, use_xvec: bool, enabled: bool, opt_in: bool = False):
                if not enabled:
                    return "自动记忆未开启。"
                try:
                    audio = _audio_to_tuple(ref_aud)
                    if opt_in:
                        reference_store.save(audio, ref_txt, use_xvec)
                    elif not reference_store.update(audio, ref_txt, use_xvec):
                        return "自动记忆未开启。"
                    if audio is None:
                        return "已开启记忆，请选择参考音频。"
                    if not use_xvec and not (ref_txt or "").strip():
                        return "参考音频已记住，请填写对应文本；填写后自动保存。"
                    return "已记住当前参考音频和文本，下次打开自动恢复。"
                except Exception as e:
                    return f"⚠️ 保存参考记忆失败：{type(e).__name__}。请检查存储目录后重新勾选。"

            def remember_reference(ref_aud, ref_txt: str, use_xvec: bool, enabled: bool):
                return _persist_reference(ref_aud, ref_txt, use_xvec, enabled)

            def toggle_reference_memory(ref_aud, ref_txt: str, use_xvec: bool, enabled: bool):
                if enabled:
                    return _persist_reference(ref_aud, ref_txt, use_xvec, True, opt_in=True)
                try:
                    reference_store.disable()
                    return "已关闭自动记忆，下次打开不再恢复；当前输入保持不变。"
                except Exception as e:
                    return f"⚠️ 关闭参考记忆失败：{type(e).__name__}。请检查存储目录后再次取消勾选。"

            def replace_reference_audio(ref_aud, use_xvec: bool, enabled: bool):
                return remember_reference(ref_aud, "", use_xvec, enabled)

            reference_event_options = dict(
                concurrency_id="reference_memory", concurrency_limit=1,
                trigger_mode="multiple", show_progress="hidden", api_name=False,
            )
            reference_inputs = [ref_audio, ref_text, xvec_only, remember_ref]
            remember_ref.input(
                toggle_reference_memory, inputs=reference_inputs,
                outputs=[reference_status], **reference_event_options,
            )
            # Clear immediately in the browser, not after audio decoding/disk I/O:
            # a delayed backend response must never erase newly typed text.
            ref_audio.input(
                fn=None, inputs=None, outputs=[ref_text], js="() => ['']", queue=False,
            )
            ref_audio.input(
                replace_reference_audio, inputs=[ref_audio, xvec_only, remember_ref],
                outputs=[reference_status], **reference_event_options,
            )
            ref_text.input(
                remember_reference, inputs=reference_inputs,
                outputs=[reference_status], **reference_event_options,
            )
            xvec_only.input(
                remember_reference, inputs=reference_inputs,
                outputs=[reference_status], **reference_event_options,
            )
            demo.load(
                restore_reference,
                outputs=[ref_audio, ref_text, xvec_only, remember_ref, reference_status],
                **reference_event_options,
            )

            def _get_task_choices():
                tasks = manager.store.list_tasks(limit=40)
                choices = []
                for t in tasks:
                    time_short = t.created_at[5:16] if len(t.created_at) >= 16 else t.created_at
                    txt_prev = t.text.get("normalized_preview", "")[:12]
                    label = f"{time_short} | {t.done_count}/{t.total_segments}段 | {t.status} | {txt_prev}"
                    choices.append((label, t.task_id))
                val = choices[0][1] if choices else None
                return choices, val

            def refresh_choices():
                choices, val = _get_task_choices()
                return gr.update(choices=choices, value=val)

            def run_stop(selected_id):
                return manager.request_stop(selected_id)

            def run_resume(selected_id, stall_s_val, seg_s_val):
                if not selected_id:
                    return "⚠️ 请先在下拉列表中选择要继续或重试的任务"
                manager.stall_timeout_s = float(stall_s_val)
                manager.segment_timeout_s = float(seg_s_val)
                try:
                    manager.start_task(selected_id)
                    return f"✅ 已继续启动任务 {selected_id}..."
                except Exception as e:
                    return f"❌ 启动失败: {e}"

            def run_export(selected_id):
                if not selected_id:
                    return None, "⚠️ 请先在下拉列表中选择任务"
                task = manager.store.load_task(selected_id)
                if not task:
                    return None, "⚠️ 任务不存在"
                try:
                    silence = int(task.params.get("silence_ms", 300))
                    tail = int(task.params.get("tail_silence_ms", 120))
                    out_path, count, dur = manager.store.export_partial_wav(
                        task,
                        silence_ms=silence,
                        tail_silence_ms=tail,
                    )
                    return str(out_path), f"✅ 已成功导出前 {count} 段音频（时长 {dur:.1f} 秒）"
                except Exception as e:
                    return None, f"❌ 导出失败: {e}"

            def run_delete(selected_id):
                if not selected_id:
                    return gr.update(), "⚠️ 请先选择要删除的任务"
                if manager.active_task_id == selected_id:
                    return gr.update(), "⚠️ 正在运行的任务无法直接删除，请先点击停止"
                manager.store.delete_task(selected_id)
                choices, val = _get_task_choices()
                return gr.update(choices=choices, value=val), f"🗑️ 任务 {selected_id} 已删除"

            # ── 开始合成（Tab 1）──
            def run_voice_clone(
                ref_aud, ref_txt: str, use_xvec: bool, text: str, lang_disp: str,
                do_auto_split: bool, do_normalize: bool, silence_dur: int, max_new_tokens: int,
                stall_s_val: int, seg_s_val: int,
                do_loudness: bool = True,
                longform_speed: str = SEQUENTIAL,
            ):
                try:
                    if not text or not text.strip():
                        return None, "⚠️ 请输入待合成的文本", gr.update()
                    at = _audio_to_tuple(ref_aud)
                    if at is None:
                        return None, "⚠️ 请上传参考音频", gr.update()
                    if (not use_xvec) and (not ref_txt or not ref_txt.strip()):
                        return None, (
                            '⚠️ 未勾选"仅用说话人向量"时，必须提供参考音频文本\n'
                            '如果不知道参考文本，请勾选"仅用说话人向量"（效果会较差）'
                        ), gr.update()

                    language = lang_map.get(lang_disp, "Auto")
                    raw_text = text.strip()
                    text_norm = _normalize_text(raw_text, do_normalize, language)

                    if do_auto_split:
                        texts = split_text_into_sentences(text_norm, max_chars_per_sentence=_SPLIT_MAX_CHARS)
                    else:
                        texts = _split_by_newline(text_norm)

                    if not texts:
                        return None, "⚠️ 没有有效文本段落", gr.update()

                    params = {
                        **generation_params(_gen_common_kwargs()),
                        "language": language,
                        "max_new_tokens": max_new_tokens,
                        "silence_ms": silence_dur,
                        "tail_silence_ms": _TAIL_SILENCE_MS,
                        "do_auto_split": do_auto_split,
                        "do_normalize": do_normalize,
                        "longform_speed": longform_speed if longform_speed in SPEED_MODES else SEQUENTIAL,
                        "normalize_loudness": bool(do_loudness),
                    }

                    wav_arr, sr = at
                    task = manager.store.create_task(
                        mode="voice_clone",
                        text_raw=raw_text,
                        text_normalized=text_norm,
                        segments=texts,
                        params=params,
                        ref_audio_wav=wav_arr,
                        ref_audio_sr=sr,
                        ref_text=(ref_txt.strip() if ref_txt else None),
                        x_vector_only=bool(use_xvec),
                    )

                    manager.stall_timeout_s = float(stall_s_val)
                    manager.segment_timeout_s = float(seg_s_val)
                    manager.start_task(task.task_id)

                    choices, val = _get_task_choices()
                    return None, f"✅ 已成功创建并启动任务 {task.task_id}（共 {task.total_segments} 段）...", gr.update(choices=choices, value=task.task_id)
                except Exception as e:
                    return None, f"❌ 启动失败: {type(e).__name__}: {e}", gr.update()

            btn.click(
                run_voice_clone,
                inputs=[
                    ref_audio, ref_text, xvec_only, text_in, lang_in,
                    auto_split, normalize_in, silence_ms, max_tokens,
                    stall_s, seg_s, loudness_in, longform_speed_in,
                ],
                outputs=[audio_out, err, task_dd],
            )

            # ── 保存音色文件（Tab 2 左侧）──
            def save_prompt(ref_aud, ref_txt: str, use_xvec: bool):
                try:
                    at = _audio_to_tuple(ref_aud)
                    if at is None:
                        return None, "⚠️ 请上传参考音频"
                    if (not use_xvec) and (not ref_txt or not ref_txt.strip()):
                        return None, '⚠️ 未勾选"仅用说话人向量"时，必须提供参考音频文本'

                    wav_arr, sr = at
                    repo_root = Path(__file__).resolve().parents[2]
                    tmp_dir = repo_root / "outputs" / "tmp_prompts"
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    tmp_wav = tmp_dir / f"ref_{uuid.uuid4().hex[:8]}.wav"
                    write_wav_pcm16_atomic(tmp_wav, wav_arr, sr)

                    out_pt = tmp_dir / f"voice_clone_prompt_{uuid.uuid4().hex[:8]}.pt"
                    saved_path = manager.make_prompt_file(
                        ref_audio_path=str(tmp_wav),
                        ref_text=ref_txt,
                        x_vector_only=use_xvec,
                        out_path=str(out_pt),
                    )
                    return saved_path, "✅ 音色文件已保存"
                except Exception as e:
                    return None, f"❌ 错误: {type(e).__name__}: {e}"

            save_btn.click(
                save_prompt,
                inputs=[ref_audio_s, ref_text_s, xvec_only_s],
                outputs=[prompt_file_out, err2],
            )

            # ── 加载音色并合成（Tab 2 右侧）──
            def load_prompt_and_gen(
                file_obj, text: str, lang_disp: str, do_auto_split: bool, do_normalize: bool,
                silence_dur: int, max_new_tokens: int, stall_s_val: int, seg_s_val: int,
                do_loudness: bool = True,
                longform_speed: str = SEQUENTIAL,
            ):
                try:
                    if file_obj is None:
                        return None, "⚠️ 请上传音色文件", gr.update()
                    if not text or not text.strip():
                        return None, "⚠️ 请输入待合成的文本", gr.update()

                    file_path = getattr(file_obj, "name", None) or getattr(file_obj, "path", None) or str(file_obj)
                    with open(file_path, "rb") as f:
                        prompt_bytes = f.read()

                    language = lang_map.get(lang_disp, "Auto")
                    raw_text = text.strip()
                    text_norm = _normalize_text(raw_text, do_normalize, language)

                    if do_auto_split:
                        texts = split_text_into_sentences(text_norm, max_chars_per_sentence=_SPLIT_MAX_CHARS)
                    else:
                        texts = _split_by_newline(text_norm)

                    if not texts:
                        return None, "⚠️ 没有有效文本段落", gr.update()

                    params = {
                        **generation_params(_gen_common_kwargs()),
                        "language": language,
                        "max_new_tokens": max_new_tokens,
                        "silence_ms": silence_dur,
                        "tail_silence_ms": _TAIL_SILENCE_MS,
                        "do_auto_split": do_auto_split,
                        "do_normalize": do_normalize,
                        "longform_speed": longform_speed if longform_speed in SPEED_MODES else SEQUENTIAL,
                        "normalize_loudness": bool(do_loudness),
                    }

                    task = manager.store.create_task(
                        mode="prompt_file",
                        text_raw=raw_text,
                        text_normalized=text_norm,
                        segments=texts,
                        params=params,
                        prompt_file_bytes=prompt_bytes,
                    )

                    manager.stall_timeout_s = float(stall_s_val)
                    manager.segment_timeout_s = float(seg_s_val)
                    manager.start_task(task.task_id)

                    choices, val = _get_task_choices()
                    return None, f"✅ 已成功创建并启动任务 {task.task_id}（共 {task.total_segments} 段）...", gr.update(choices=choices, value=task.task_id)
                except Exception as e:
                    return None, f"❌ 启动失败: {type(e).__name__}: {e}", gr.update()

            gen_btn2.click(
                load_prompt_and_gen,
                inputs=[
                    prompt_file_in, text_in2, lang_in2, auto_split2,
                    normalize_in2, silence_ms2, max_tokens2, stall_s2, seg_s2, loudness_in2, longform_speed_in2,
                ],
                outputs=[audio_out2, err2, task_dd2],
            )

            # ── 按钮事件绑定 (Tab 1 & Tab 2) ──
            ref_b.click(refresh_choices, outputs=[task_dd])
            res_b.click(run_resume, inputs=[task_dd, stall_s, seg_s], outputs=[err])
            stp_b.click(run_stop, inputs=[task_dd], outputs=[err])
            exp_b.click(run_export, inputs=[task_dd], outputs=[part_f, err])
            del_b.click(run_delete, inputs=[task_dd], outputs=[task_dd, err])

            ref_b2.click(refresh_choices, outputs=[task_dd2])
            res_b2.click(run_resume, inputs=[task_dd2, stall_s2, seg_s2], outputs=[err2])
            stp_b2.click(run_stop, inputs=[task_dd2], outputs=[err2])
            exp_b2.click(run_export, inputs=[task_dd2], outputs=[part_f2, err2])
            del_b2.click(run_delete, inputs=[task_dd2], outputs=[task_dd2, err2])

            def segment_choices(task_id):
                task = manager.store.load_task(task_id) if task_id else None
                choices = [
                    (f"第 {seg.index + 1} 段 · {seg.text[:30]}", str(seg.index))
                    for seg in (task.segments if task else []) if seg.status == "done"
                ]
                return gr.update(choices=choices, value=None)

            def play_segment(task_id, index):
                task = manager.store.load_task(task_id) if task_id else None
                if not task or index is None or not 0 <= int(index) < task.total_segments:
                    return "", None
                seg = task.segments[int(index)]
                last = seg.generation_attempts[-1] if seg.generation_attempts else {}
                eos = {True: "是", False: "否", None: "未知"}.get(last.get("eos_seen"), "未知")
                note = (f"最近生成：步数 {last.get('generation_steps', '未知')} / "
                        f"上限 {last.get('max_new_tokens', '未知')}，结束标记：{eos}")
                if last.get("quality_error"):
                    note += f"；{last['quality_error']}"
                path = manager.store.get_task_dir(task_id) / (seg.file or f"segments/{seg.index:04d}.wav")
                audio = None
                if seg.status == "done" and path.is_file():
                    wav, sr = read_wav_pcm16(path)
                    audio = _wav_to_gradio_audio(wav, sr)
                return f"{seg.text}\n\n{note}", audio

            def repair_segment(task_id, index, split):
                if not task_id or index is None:
                    return "请先选择任务与片段"
                try:
                    manager.start_segment_repair(task_id, int(index), split=bool(split))
                except (ValueError, RuntimeError) as exc:
                    return str(exc)
                return f"正在重生成第 {int(index) + 1} 段。成功后将自动发布新成品。"

            for controls, dropdown, status in (
                (segment_controls, task_dd, err), (segment_controls2, task_dd2, err2),
            ):
                picker, refresh, detail, audio, shorter, repair = controls
                dropdown.change(segment_choices, inputs=[dropdown], outputs=[picker])
                refresh.click(segment_choices, inputs=[dropdown], outputs=[picker])
                picker.change(play_segment, inputs=[dropdown, picker], outputs=[detail, audio])
                repair.click(repair_segment, inputs=[dropdown, picker, shorter], outputs=[status])

            # ── 1秒定时器实时状态刷新与音频自动呈现 ──
            timer = gr.Timer(1.0)
            audio_revision1, audio_revision2 = gr.State(None), gr.State(None)

            def on_tick(sel_id, previous):
                snap = manager.get_ui_snapshot(sel_id)
                status_msg = snap["status_message"]
                audio_val = gr.update()
                if snap["status"] == "completed":
                    task = manager.store.load_task(snap["task_id"])
                    if task:
                        audio_val, previous = _completed_audio_for_tick(
                            manager.store.get_task_dir(task.task_id), task, previous,
                        )
                return status_msg, audio_val, previous

            timer.tick(on_tick, inputs=[task_dd, audio_revision1], outputs=[err, audio_out, audio_revision1])
            timer.tick(on_tick, inputs=[task_dd2, audio_revision2], outputs=[err2, audio_out2, audio_revision2])

            # 页面初次加载时拉取历史任务列表
            demo.load(refresh_choices, outputs=[task_dd])
            demo.load(refresh_choices, outputs=[task_dd2])

        with gr.Accordion("使用说明与免责声明", open=False, elem_classes="tts-disclaimer"):
            gr.Markdown(
                """
    本服务生成的音频由人工智能自动合成，仅供体验与展示模型效果之用。内容可能存在不准确或不当之处，不代表开发者或运营方立场，不构成任何专业建议。用户需自行承担使用、传播或依赖该音频的一切风险与责任。严禁利用本服务生成违法、有害、诽谤、欺诈、深度伪造或侵犯他人隐私/肖像/著作权/商标等内容。
    """
            )

    return demo


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="qwen-tts-demo-cn",
        description="Qwen3 TTS 中文界面启动器",
    )
    parser.add_argument("checkpoint_pos", nargs="?", default=None, help="模型路径或 HuggingFace repo id")
    parser.add_argument("-c", "--checkpoint", default=None, help="模型路径或 HuggingFace repo id")
    parser.add_argument("--device", default="cuda:0", help="设备 (默认: cuda:0)")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "bf16", "float16", "fp16", "float32", "fp32"], help="数据类型 (默认: auto)")
    parser.add_argument("--attention", default="auto", choices=["auto", "sdpa", "eager", "flash_attention_2"], help="注意力后端 (默认: auto)")
    parser.add_argument("--warmup/--no-warmup", dest="warmup", default=True, action=argparse.BooleanOptionalAction, help="模型加载后预热 (默认: 启用)")
    parser.add_argument("--batch-size", type=int, default=6, help="长文本批量段数 (默认: 6，设为 1 禁用批量)")
    parser.add_argument("--ip", default="0.0.0.0", help="监听 IP (默认: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="端口 (默认: 8000)")
    parser.add_argument("--share/--no-share", dest="share", default=False, action=argparse.BooleanOptionalAction, help="公开链接 (默认: 关闭)")
    parser.add_argument("--concurrency", type=int, default=16, help="并发数 (默认: 16)")

    args = parser.parse_args(argv)
    if not args.checkpoint and not args.checkpoint_pos:
        parser.print_help()
        return 0

    ckpt = args.checkpoint or args.checkpoint_pos
    # 初始化进程隔离推理引擎
    manager = InferenceManager(
        model_path=ckpt,
        device=args.device,
        dtype=args.dtype,
        attn_implementation=args.attention,
        warmup=args.warmup,
        batch_size=args.batch_size,
    )

    demo = build_demo(ckpt=ckpt, gen_kwargs_default={}, manager=manager)

    print(f"\n🎙️ Qwen3 TTS 中文界面已启动!")
    print(f"📍 访问地址: http://127.0.0.1:{args.port}")
    print(f"🖥️  设备: {args.device} | 类型: {args.dtype} | 注意力: {args.attention} | 批量: {args.batch_size}\n")

    demo.queue(default_concurrency_limit=int(args.concurrency)).launch(
        server_name=args.ip,
        server_port=args.port,
        share=args.share,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
