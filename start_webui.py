# coding=utf-8
# Copyright (c) 2026 xinmo114514
# SPDX-License-Identifier: 0BSD
"""Launch the Chinese Qwen3-TTS Voice Studio.

Configuration can be supplied through command-line flags or environment
variables. See ``.env.example`` and the README for examples.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"


def _default_device() -> str:
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="start_webui.py",
        description="Launch the Chinese Qwen3-TTS Voice Studio.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("QWEN_TTS_MODEL", DEFAULT_MODEL),
        help="Hugging Face model id or local model directory (default: %(default)s).",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("QWEN_TTS_DEVICE") or _default_device(),
        help="Inference device, for example cuda:0 or cpu (default: auto-detected).",
    )
    parser.add_argument(
        "--dtype",
        default=os.environ.get("QWEN_TTS_DTYPE", "auto"),
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Model precision (default: %(default)s).",
    )
    parser.add_argument(
        "--attention",
        default=os.environ.get("QWEN_TTS_ATTN", "auto"),
        choices=["auto", "sdpa", "eager", "flash_attention_2"],
        help="Attention backend (default: %(default)s).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("QWEN_TTS_BATCH_SIZE", "1")),
        help="Maximum number of segments per batch (default: %(default)s).",
    )
    parser.add_argument(
        "--warmup",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("QWEN_TTS_WARMUP", True),
        help="Run a short warm-up synthesis after loading the model.",
    )
    parser.add_argument(
        "--jobs-dir",
        default=os.environ.get("QWEN_TTS_JOBS_DIR"),
        help="Directory for resumable jobs and saved voices (default: outputs/voice_clone_jobs).",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("QWEN_TTS_HOST", "127.0.0.1"),
        help="Interface to bind. Use 0.0.0.0 only when LAN access is intended (default: %(default)s).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("QWEN_TTS_PORT", "8000")),
        help="HTTP port (default: %(default)s).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Ask Gradio for a temporary public link (disabled by default).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=int(os.environ.get("QWEN_TTS_CONCURRENCY", "16")),
        help="Gradio queue concurrency (default: %(default)s).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    if not 0 <= args.port <= 65535:
        raise SystemExit("--port must be between 0 and 65535")

    model = Path(args.model).expanduser()
    ckpt = str(model.resolve()) if model.exists() else args.model
    if args.jobs_dir:
        os.environ["QWEN_TTS_JOBS_DIR"] = str(Path(args.jobs_dir).expanduser().resolve())

    from qwen_tts.cli.demo_cn import build_demo
    from qwen_tts.jobs.manager import InferenceManager

    print("Initializing isolated inference worker...")
    manager = InferenceManager(
        model_path=ckpt,
        device=args.device,
        dtype=args.dtype,
        attn_implementation=args.attention,
        batch_size=args.batch_size,
        warmup=args.warmup,
    )
    demo = build_demo(ckpt=ckpt, gen_kwargs_default={}, manager=manager)

    display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    print("\n" + "=" * 56)
    print("Qwen3-TTS Voice Studio is ready")
    print(f"Local URL:   http://{display_host}:{args.port}")
    print(f"Model:       {ckpt}")
    print(f"Runtime:     device={args.device}, dtype={args.dtype}, attention={args.attention}")
    if args.host in {"0.0.0.0", "::"}:
        print("LAN access:  enabled (the server is reachable from your local network)")
    print("=" * 56 + "\n")

    demo.queue(default_concurrency_limit=args.concurrency).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
