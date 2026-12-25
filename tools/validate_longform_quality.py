"""Generate local A/B WAVs for manual Mandarin listening, without touching old jobs.

SPDX-License-Identifier: 0BSD
"""
import argparse
import json
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwen_tts.jobs.audio_io import read_wav_pcm16
from qwen_tts.jobs.manager import InferenceManager
from qwen_tts.jobs.store import TaskStore
from qwen_tts.text_normalize import normalize_zh
from qwen_tts.text_utils import split_text_into_sentences

CORPUS = (
    "银行行长步行到会场，随后重新称重。\n"
    "把音乐带给快乐的人。\n"
    "同比增长12.05%，共10008人。\n"
    "先别走呢。把这份报告交给他吧，别忘了。"
)


def load_baseline(ref, name):
    module = types.ModuleType(f"qwen_tts._quality_baseline_{name}")
    source = subprocess.check_output(["git", "show", f"{ref}:qwen_tts/{name}.py"], cwd=ROOT)
    exec(compile(source, module.__name__, "exec"), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference-task", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--xvec-seconds", type=float, default=0,
                        help="Optional quick check: use the first N seconds for speaker embedding only.")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    baseline_normalize = load_baseline(args.baseline_ref, "text_normalize").normalize_zh
    baseline_split = load_baseline(args.baseline_ref, "text_utils").split_text_into_sentences
    args.out.mkdir(parents=True, exist_ok=False)
    reference = json.loads((args.reference_task / "task.json").read_text(encoding="utf-8"))["input_assets"]
    wav, sr = read_wav_pcm16(args.reference_task / reference["ref_audio"])
    xvec_only = bool(reference.get("x_vector_only")) or args.xvec_seconds > 0
    if args.xvec_seconds > 0:
        wav = wav[:int(args.xvec_seconds * sr)]
    store = TaskStore(args.out / "jobs")
    manager = InferenceManager(args.model, store=store, warmup=False, batch_size=args.batch_size)
    report = {
        "model": args.model, "baseline_ref": args.baseline_ref, "source": CORPUS,
        "manual_review": "pending", "x_vector_only": xvec_only, "reference_duration_s": len(wav) / sr,
        "batch_size": args.batch_size, "runs": [],
    }
    try:
        for run in range(1, args.runs + 1):
            for label, normalizer, splitter in (
                ("baseline", baseline_normalize, baseline_split),
                ("optimized", normalize_zh, split_text_into_sentences),
            ):
                print(f"{run}/{args.runs} {label}", flush=True)
                normalized = normalizer(CORPUS)
                task = store.create_task(
                    mode="voice_clone", text_raw=CORPUS, text_normalized=normalized,
                    segments=splitter(normalized, 300), params={"language": "Chinese", "max_new_tokens": 6144},
                    ref_audio_wav=wav, ref_audio_sr=sr, ref_text=reference.get("ref_text"),
                    x_vector_only=xvec_only,
                )
                started = time.monotonic()
                manager.start_task(task.task_id)
                manager.task_thread.join(timeout=900)
                if manager.task_thread.is_alive():
                    manager.request_stop(task.task_id)
                    manager.task_thread.join(timeout=20)
                    raise RuntimeError("Validation run timed out")
                result = store.load_task(task.task_id)
                report["runs"].append({
                    "run": run, "variant": label, "status": result.status,
                    "elapsed_s": round(time.monotonic() - started, 1),
                    "task": str(store.get_task_dir(task.task_id)),
                    "combined": result.combined,
                    "segments": [seg.to_dict() for seg in result.segments],
                    "listening": dict.fromkeys(
                        ("number_errors", "polyphone_errors", "bad_pauses", "mid_sentence_omissions", "tail_omissions"),
                    ),
                })
                (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                if result.status != "completed":
                    raise RuntimeError(result.status_message)
    finally:
        if manager.current_worker and manager.current_worker.is_alive():
            manager.current_worker.terminate_and_kill(1)


if __name__ == "__main__":
    main()
