import pytest

from qwen_tts.jobs.longform_speed import plan_pairs, sentence_chunks


def test_pairs_choose_nearest_length_in_next_four_pending_segments():
    texts = ["甲" * n for n in (80, 160, 100, 161, 82, 82)]
    assert list(plan_pairs(list(range(6)), texts)) == [[0, 4], [1], [2, 5], [3]]


@pytest.mark.parametrize("lengths, expected", [
    ((80, 120), [[0, 1]]),
    ((79, 120), [[0], [1]]),
    ((90, 121), [[0], [1]]),
    ((80, 180, 181, 182, 183, 82), [[0], [1], [2], [3], [4], [5]]),
])
def test_pairing_limits(lengths, expected):
    assert list(plan_pairs(list(range(len(lengths))), ["甲" * n for n in lengths])) == expected


def test_pairing_keeps_gaps_for_resumed_jobs():
    assert list(plan_pairs([0, 3, 5], ["甲" * 80] * 6)) == [[0, 3], [5]]


def test_sentence_chunks_use_natural_boundaries_without_rewriting():
    first = "“真的？我确认了。”她回答。"
    second = "数量是12.5%（包含什么？需要说明），不能在这里断开。"
    third = "请保存这份文件，别忘了检查最后一句，谢谢大家。" * 5
    assert sentence_chunks(first + " " + second + third) == [first, second, *["请保存这份文件，别忘了检查最后一句，谢谢大家。"] * 5]
    assert sentence_chunks("甲" * 119 + "。") == ["甲" * 119 + "。"]
    assert sentence_chunks("甲" * 250 + "，" + "乙" * 50 + "。") == ["甲" * 250 + "，" + "乙" * 50 + "。"]


@pytest.mark.parametrize("quote", ['"', '＂', "'"])
def test_symmetric_quoted_questions_stay_with_attribution(quote):
    first = f"{quote}真的？我确认了。{quote}她回答。"
    sentence = "甲" * 40 + "。"
    assert sentence_chunks(first + sentence * 3) == [first, sentence, sentence, sentence]
