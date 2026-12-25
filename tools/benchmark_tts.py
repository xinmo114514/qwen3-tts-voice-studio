"""Reproducible Qwen3-TTS inference benchmark for local CUDA hardware."""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np


SINGLE_TEXT = "今天天气不错，我们一起出去走走吧。"
LONG_TEXT = "今天天气不错，我们一起出去走走吧。晚上想吃什么好呢？不如去吃火锅吧，大家一起热闹热闹。"
SIX_SEGMENTS = [
    "今天天气真不错。",
    "我们出去走走吧。",
    "晚上想吃什么好呢？",
    "不如去吃火锅吧。",
    "大家一起热闹热闹。",
    "顺便叫上小明。",
]


def validate_wavs(wavs: Sequence[np.ndarray], sample_rate: int, expected_count: int) -> Dict[str, Any]:
    arrays = [np.asarray(wav) for wav in wavs]
    finite = all(bool(np.isfinite(wav).all()) for wav in arrays)
    nonempty = all(wav.size > 0 for wav in arrays)
    count_ok = len(arrays) == int(expected_count)
    rate_ok = int(sample_rate) == 24000
    return {
        "valid": finite and nonempty and count_ok and rate_ok,
        "finite": finite,
        "nonempty": nonempty,
        "count_ok": count_ok,
        "sample_rate_ok": rate_ok,
        "sample_rate": int(sample_rate),
        "count": len(arrays),
    }


def summarize_runs(runs: Sequence[Dict[str, float]]) -> Dict[str, float]:
    walls = [float(run["wall_s"]) for run in runs]
    audios = [float(run["audio_s"]) for run in runs]
    rtfs = [wall / max(audio, 1e-9) for wall, audio in zip(walls, audios)]
    peaks = [float(run.get("peak_vram_gb", 0.0)) for run in runs]
    return {
        "wall_s_median": round(statistics.median(walls), 4),
        "audio_s_median": round(statistics.median(audios), 4),
        "rtf_median": round(statistics.median(rtfs), 4),
        "peak_vram_gb_max": round(max(peaks, default=0.0), 4),
    }


def _default_model_path() -> str:
    root = os.path.expanduser(
        r"~\.cache\huggingface\hub\models--Qwen--Qwen3-TTS-12Hz-0.6B-Base\snapshots"
    )
    candidates = sorted(glob.glob(os.path.join(root, "*")))
    if not candidates:
        raise FileNotFoundError("请通过 --model 指定本地模型目录")
    return candidates[-1]


def _synthetic_reference(sr: int = 24000, seconds: float = 4.0) -> np.ndarray:
    samples = np.arange(int(sr * seconds), dtype=np.float32) / float(sr)
    rng = np.random.default_rng(20260917)
    return (
        0.25 * np.sin(2.0 * np.pi * 145.0 * samples)
        + 0.02 * rng.standard_normal(samples.size)
    ).astype(np.float32)


def _timed_generation(torch, call, expected_count: int) -> tuple[Dict[str, float], Dict[str, Any]]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    wavs, sample_rate = call()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - started
    audio_s = sum(len(wav) for wav in wavs) / float(sample_rate)
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    return (
        {"wall_s": wall_s, "audio_s": audio_s, "peak_vram_gb": peak},
        validate_wavs(wavs, sample_rate, expected_count),
    )


def _chunks(values: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for pos in range(0, len(values), max(1, int(size))):
        yield values[pos:pos + max(1, int(size))]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Qwen3-TTS 本地性能基准")
    parser.add_argument("--model", default=None, help="本地模型目录")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="auto", choices=["auto", "fp32", "float32", "fp16", "float16", "bf16", "bfloat16"])
    parser.add_argument("--attention", default="auto", choices=["auto", "sdpa", "eager", "flash_attention_2"])
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    import torch
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
    from qwen_tts.runtime import resolve_runtime_options

    torch.set_num_threads(min(4, os.cpu_count() or 4))
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    runtime = resolve_runtime_options(args.device, args.dtype, args.attention, torch_module=torch)
    model_path = args.model or _default_model_path()

    load_started = time.perf_counter()
    tts = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map=args.device,
        dtype=runtime.dtype,
        attn_implementation=runtime.attention,
    )
    load_s = time.perf_counter() - load_started
    ref = _synthetic_reference()

    prompt_runs = []
    prompt = None
    for _ in range(args.runs):
        torch.manual_seed(20260917)
        started = time.perf_counter()
        prompt = tts.create_voice_clone_prompt(
            ref_audio=(ref, 24000), ref_text=None, x_vector_only_mode=True
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prompt_runs.append({"wall_s": time.perf_counter() - started, "audio_s": 1.0, "peak_vram_gb": 0.0})
    assert prompt is not None

    encoded = tts.model.speech_tokenizer.encode([ref], sr=24000).audio_codes
    codec_runs = []
    codec_validation = None
    tts.model.speech_tokenizer.decode([{"audio_codes": encoded[0]}])
    for _ in range(args.runs):
        run, codec_validation = _timed_generation(
            torch,
            lambda: tts.model.speech_tokenizer.decode([{"audio_codes": encoded[0]}]),
            1,
        )
        codec_runs.append(run)

    def measure(name: str, call, expected_count: int) -> Dict[str, Any]:
        runs = []
        validation = None
        torch.manual_seed(20260916)
        call()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for run_index in range(args.runs):
            torch.manual_seed(20260917 + run_index)
            run, validation = _timed_generation(torch, call, expected_count)
            runs.append(run)
        return {"summary": summarize_runs(runs), "runs": runs, "validation": validation}

    common = {
        "language": "Chinese",
        "voice_clone_prompt": prompt,
        "max_new_tokens": max(16, int(args.max_new_tokens)),
    }
    results: Dict[str, Any] = {
        "environment": {
            "model": str(model_path),
            "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "capability": list(runtime.capability) if runtime.capability else None,
            "dtype": runtime.dtype_name,
            "attention": runtime.attention,
            "batch_size": max(1, args.batch_size),
            "runs": args.runs,
        },
        "load_s": round(load_s, 4),
        "prompt_encode": summarize_runs(prompt_runs),
        "codec_decode": {"summary": summarize_runs(codec_runs), "validation": codec_validation},
        "single": measure("single", lambda: tts.generate_voice_clone(text=SINGLE_TEXT, **common), 1),
        "long": measure("long", lambda: tts.generate_voice_clone(text=LONG_TEXT, **common), 1),
    }

    def sequential_six():
        all_wavs: List[np.ndarray] = []
        sample_rate = 24000
        for text in SIX_SEGMENTS:
            wavs, sample_rate = tts.generate_voice_clone(text=text, **common)
            all_wavs.extend(wavs)
        return all_wavs, sample_rate

    def configured_six():
        all_wavs: List[np.ndarray] = []
        sample_rate = 24000
        for group in _chunks(SIX_SEGMENTS, args.batch_size):
            wavs, sample_rate = tts.generate_voice_clone(text=list(group), **common)
            all_wavs.extend(wavs)
        return all_wavs, sample_rate

    results["sequential_six"] = measure("sequential_six", sequential_six, 6)
    results["configured_six"] = measure("configured_six", configured_six, 6)
    results["batch_six"] = measure(
        "batch_six", lambda: tts.generate_voice_clone(text=SIX_SEGMENTS, **common), 6
    )

    output = Path(args.output) if args.output else Path(
        f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n结果已保存: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
