"""Benchmark actual long-form tasks, retaining audio for blind listening.

SPDX-License-Identifier: 0BSD
"""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwen_tts.jobs.audio_io import read_wav_pcm16
from qwen_tts.jobs.longform_speed import PAIRED, SENTENCE_PAIRS, SEQUENTIAL, SPEED_MODES
from qwen_tts.jobs.manager import InferenceManager
from qwen_tts.jobs.store import TaskStore
from qwen_tts.text_normalize import normalize_zh
from qwen_tts.text_utils import split_text_into_sentences

ONE_PARAGRAPH = (
    "请把名单交给志愿者核对登记。"
    "报名人数是10008人，不含嘉宾。"
    "比去年增长了12.05%，仍需复核。"
    "银行行长步行来到会场检查物资。"
    "工作人员重新称重，以免写反。"
    "请分开记录，最后一句也不能漏。"
    "登记完就通知大家去下一站。"
    "保管好领到的票据。"
    "最后请大家围到门口听完整安排，确认每一组都拿到了对应的物资之后，"
    "再按先后顺序出发，遇到临时情况请及时联系现场志愿者，切记不要擅自更换集合地点，"
    "如果到达后发现队友还没跟上，就在路牌前等候，不要自己折返，也不要把登记凭证交给其他队伍。"
)


def monitor_vram(stop, samples, gpu):
    while not stop.is_set():
        try:
            result = subprocess.check_output(
                ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                timeout=4, stderr=subprocess.DEVNULL,
            )
            samples.append(int(result.strip()))
        except (OSError, subprocess.SubprocessError, ValueError):
            return
        stop.wait(1)


def summary(rows, cases, modes, repeats):
    expected = {(case, mode, repeat) for case in cases for mode in modes for repeat in range(1, repeats + 1)}
    observed = {(row["case"], row["mode"], row["repeat"]) for row in rows}
    medians = {
        case: {mode: median(values) for mode in modes
               if (values := [r["elapsed_s"] for r in rows if r["case"] == case and r["mode"] == mode
                              and r["status"] == "completed"])}
        for case in cases
    }
    passed = []
    if expected == observed and SEQUENTIAL in modes:
        for mode in (PAIRED, SENTENCE_PAIRS):
            if mode not in modes:
                continue
            compared = [r for r in rows if r["mode"] in (SEQUENTIAL, mode)]
            if any(r["status"] != "completed" or r["batch_fallback"] or r.get("inference_failure") for r in compared):
                continue
            base = [medians[case][SEQUENTIAL] for case in cases]
            trial = [medians[case][mode] for case in cases]
            if all(t <= b for t, b in zip(trial, base)) and sum(trial) <= .85 * sum(base):
                passed.append(mode)
    return {"complete": expected == observed, "medians_s": medians,
            "speed_gate_candidates": passed, "listening_gate": "pending", "promoted_default": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", type=Path, nargs=2, required=True, help="Two existing WebUI job folders")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--cases", choices=("mixed6", "mixed10", "one_paragraph"), nargs="+",
                        default=["mixed6", "mixed10", "one_paragraph"])
    parser.add_argument("--modes", choices=SPEED_MODES, nargs="+", default=list(SPEED_MODES))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--deadline-s", type=int, default=2400, help="Hard wall-clock budget per job")
    args = parser.parse_args()
    if args.runs < 1 or args.deadline_s < 1 or len(set(args.cases)) != len(args.cases) or len(set(args.modes)) != len(args.modes):
        parser.error("Use positive budgets and list each case/mode only once")

    source = dict(zip(("mixed6", "mixed10"), args.source))
    source["one_paragraph"] = args.source[1]
    case_data = {}
    for case in args.cases:
        folder = source[case]
        manifest = json.loads((folder / "task.json").read_text(encoding="utf-8"))
        assets = manifest["input_assets"]
        ref, sr = read_wav_pcm16(folder / assets["ref_audio"])
        if case == "one_paragraph":
            raw = ONE_PARAGRAPH
            normalized = normalize_zh(raw)
            texts = split_text_into_sentences(normalized, 300)
        else:
            raw = (folder / "inputs/text_raw.txt").read_text(encoding="utf-8")
            normalized = (folder / "inputs/text_normalized.txt").read_text(encoding="utf-8")
            texts = [seg["text"] for seg in manifest["segments"]]
        case_data[case] = (raw, normalized, texts, manifest["params"], assets, ref, sr)

    args.out.mkdir(parents=True, exist_ok=False)
    store = TaskStore(args.out / "jobs")
    rows = []
    for rep in range(1, args.runs + 1):
        for offset, case in enumerate(args.cases):
            raw, normalized, texts, params, assets, ref, sr = case_data[case]
            # Rotate which mode comes first; cold worker load is measured separately.
            rotation = (rep + offset - 1) % len(args.modes)
            order = args.modes[rotation:] + args.modes[:rotation]
            for mode in order:
                print(f"{rep}/{args.runs} {case} {mode}", flush=True)
                manager = InferenceManager(args.model, device=f"cuda:{args.gpu}", store=store, batch_size=1)
                try:
                    start = time.monotonic()
                    caps = manager.ensure_worker_ready()
                    load_s = time.monotonic() - start
                    samples = []
                    stop = threading.Event()
                    sampler = threading.Thread(target=monitor_vram, args=(stop, samples, args.gpu), daemon=True)
                    sampler.start()
                    try:
                        start = time.monotonic()
                        task = store.create_task("voice_clone", raw, normalized, texts, {**params, "longform_speed": mode},
                                                 ref_audio_wav=ref, ref_audio_sr=sr, ref_text=assets.get("ref_text"),
                                                 x_vector_only=bool(assets.get("x_vector_only")))
                        manager.start_task(task.task_id)
                        manager.task_thread.join(args.deadline_s)
                        elapsed = time.monotonic() - start
                        timed_out = manager.task_thread.is_alive()
                        if timed_out:
                            manager.request_stop(task.task_id)
                            manager.task_thread.join(15)
                    finally:
                        stop.set()
                        sampler.join(5)

                    saved = store.load_task(task.task_id)
                    audio = (saved.combined or {}).get("duration_s")
                    rows.append({
                        "case": case, "mode": mode, "repeat": rep, "load_s": round(load_s, 3),
                        "elapsed_s": round(elapsed, 3), "audio_s": audio,
                        "rtf": round(elapsed / audio, 3) if audio else None,
                        "gpu_peak_sampled_mib": max(samples, default=None),
                        "status": "benchmark_timeout" if timed_out else saved.status,
                        "batch_fallback": saved.batch_fallback,
                        "inference_failure": saved.inference_failure,
                        "reference_s": len(ref) / sr, "x_vector_only": bool(assets.get("x_vector_only")),
                        "steps": [seg.steps for seg in saved.segments],
                        "attempts": [seg.generation_attempts for seg in saved.segments],
                        "artifacts": str(store.get_task_dir(saved.task_id)), "capabilities": caps,
                    })
                    result = {"runs": rows, **summary(rows, args.cases, args.modes, args.runs)}
                    (args.out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(f"  {rows[-1]['status']}: {elapsed:.1f}s, audio={audio}", flush=True)
                finally:
                    if manager.current_worker and manager.current_worker.is_alive():
                        manager.current_worker.terminate_and_kill(1)


if __name__ == "__main__":
    main()
