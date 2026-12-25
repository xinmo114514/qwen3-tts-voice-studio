from tools.benchmark_longform_speed import ONE_PARAGRAPH, summary
from qwen_tts.jobs.longform_speed import sentence_chunks
from qwen_tts.text_normalize import normalize_zh
from qwen_tts.text_utils import split_text_into_sentences


def test_no_newline_case_actually_exercises_experimental_sentence_splitting():
    assert "\n" not in ONE_PARAGRAPH
    segments = split_text_into_sentences(normalize_zh(ONE_PARAGRAPH), 300)
    assert any(len(sentence_chunks(seg)) > 1 for seg in segments)


def test_speed_gate_requires_complete_fault_free_runs_and_15_percent():
    modes = ("sequential", "paired", "sentence_pairs")
    cases = ("mixed6", "mixed10", "one_paragraph")
    times = dict(zip(modes, ((100, 100, 100), (80, 80, 80), (70, 70, 101))))
    rows = [
        {"case": case, "mode": mode, "repeat": rep, "status": "completed",
         "elapsed_s": times[mode][index], "batch_fallback": None}
        for index, case in enumerate(cases) for mode in modes for rep in range(1, 4)
    ]
    result = summary(rows, cases, modes, 3)
    assert result["speed_gate_candidates"] == ["paired"]
    assert result["promoted_default"] is None
    assert result["listening_gate"] == "pending"
    assert summary(rows[:-1], cases, modes, 3)["speed_gate_candidates"] == []
    next(row for row in rows if row["mode"] == "paired")["inference_failure"] = "recovered stall"
    assert summary(rows, cases, modes, 3)["speed_gate_candidates"] == []
