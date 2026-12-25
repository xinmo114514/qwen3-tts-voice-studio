# coding=utf-8
"""Unit tests for qwen_tts.text_utils sentence-splitting utilities."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np
from qwen_tts.text_utils import (
    ensure_sentence_end,
    split_line_by_punctuation,
    split_text_into_sentences,
    merge_audio_segments,
    _is_abbrev_or_number_period,
)


# ── ensure_sentence_end ───────────────────────────────────────────────────────

class TestEnsureSentenceEnd:
    def test_already_has_period(self):
        assert ensure_sentence_end("Hello.") == "Hello."

    def test_already_has_cn_period(self):
        assert ensure_sentence_end("你好。") == "你好。"

    def test_already_has_exclamation(self):
        assert ensure_sentence_end("Hello!") == "Hello!"

    def test_adds_period_english(self):
        assert ensure_sentence_end("Hello") == "Hello."

    def test_adds_period_chinese(self):
        assert ensure_sentence_end("你好") == "你好。"

    def test_quote_wrapping_cn(self):
        # ends with closing quote but inner content lacks punctuation
        result = ensure_sentence_end("他说“好的”")
        assert result.endswith("。") or result.endswith(".")

    def test_empty(self):
        assert ensure_sentence_end("") == ""

    def test_whitespace_only(self):
        r = ensure_sentence_end("   ")
        assert r.strip() == ""

    # ── tail pause-mark handling (clipped-tail-syllable fix) ──────────────────

    def test_trailing_comma_cn_no_malformed(self):
        # Regression: a sentence ending on a Chinese comma must NOT become "，。"
        # (which makes TTS clip the final syllable with comma prosody).
        assert ensure_sentence_end("好的，") == "好的。"

    def test_trailing_comma_en(self):
        assert ensure_sentence_end("wait,") == "wait."

    def test_trailing_semicolon_cn(self):
        assert ensure_sentence_end("话；") == "话。"

    def test_trailing_colon_cn(self):
        assert ensure_sentence_end("他说：") == "他说。"

    def test_trailing_enumeration_comma(self):
        assert ensure_sentence_end("苹果、香蕉、") == "苹果、香蕉。"

    def test_pause_then_closing_quote(self):
        # dangling pause inside, closing quote outside -> "，”" becomes "”。"
        r = ensure_sentence_end("都结束了，”")
        assert "，。" not in r and "，." not in r
        assert r.endswith("。")

    def test_ellipsis_preserved(self):
        # intentional trailing-off must be kept (it is valid terminal punctuation)
        assert ensure_sentence_end("他低声说……") == "他低声说……"

    def test_dash_preserved(self):
        assert ensure_sentence_end("戛然而止——") == "戛然而止——"

    def test_only_pause_marks_unchanged(self):
        # nothing but pause marks -> no real content to terminate, leave as-is
        assert ensure_sentence_end("，，，") == "，，，"


# ── _is_abbrev_or_number_period ───────────────────────────────────────────────

class TestIsAbbrevOrNumberPeriod:
    def test_decimal(self):
        assert _is_abbrev_or_number_period("3.14", 1) is True

    def test_known_abbrev(self):
        assert _is_abbrev_or_number_period("Dr.", 2) is True

    def test_single_letter(self):
        # "U." in "U.S."
        assert _is_abbrev_or_number_period("U.", 1) is True

    def test_real_sentence_end(self):
        # "end." — "end" not in abbrev list
        assert _is_abbrev_or_number_period("end.", 3) is False

    def test_file_extension(self):
        # Regression: the dot inside "README.md" is a token separator, not a
        # sentence boundary (previously split mid-extension).
        assert _is_abbrev_or_number_period("README.md", 6) is True
        assert _is_abbrev_or_number_period("file.txt", 4) is True
        assert _is_abbrev_or_number_period("No.5", 2) is True

    def test_cjk_period_not_protected(self):
        # The extension rule is ASCII-only: CJK "点.第" must stay a boundary.
        assert _is_abbrev_or_number_period("这是第一点.第二点", 5) is False

    def test_missing_space_after_period_is_boundary(self):
        # Regression: "25.He" used to be read as a token ("file.ext" rule),
        # silently merging two sentences. An uppercase letter starts a new one.
        assert _is_abbrev_or_number_period("I am 25.He is 30.", 7) is False
        assert _is_abbrev_or_number_period("ends.Next", 4) is False
        assert _is_abbrev_or_number_period("one.Sentence", 3) is False

    def test_lowercase_token_still_protected(self):
        # The token rule must keep working for real extensions / versions.
        assert _is_abbrev_or_number_period("README.md", 6) is True
        assert _is_abbrev_or_number_period("file.txt", 4) is True

    def test_dot_run_not_an_abbreviation(self):
        # Regression: an empty segment list made all() vacuously true, so a run
        # of dots with no letters in it was treated as an initials sequence.
        assert _is_abbrev_or_number_period("...", 1) is False
        assert _is_abbrev_or_number_period("1...", 2) is False
        assert _is_abbrev_or_number_period("1..", 1) is False

    def test_initials_still_protected(self):
        assert _is_abbrev_or_number_period("U.S.", 1) is True
        assert _is_abbrev_or_number_period("U.S.A.", 3) is True

    def test_long_dot_run_is_fast(self):
        # Regression: the backward token scan was quadratic (each '.' rescanned
        # the whole run). 16k dots took ~20s; it must now stay near-linear.
        import time

        line = "a" + "." * 16000 + " end"
        start = time.perf_counter()
        split_line_by_punctuation(line, max_chars=10 ** 9)
        assert time.perf_counter() - start < 2.0


# ── split_line_by_punctuation ─────────────────────────────────────────────────

class TestSplitLineByPunctuation:
    def test_empty(self):
        assert split_line_by_punctuation("") == []

    def test_short_line_returned_as_is(self):
        line = "Short line."
        assert split_line_by_punctuation(line) == [line]

    def test_cn_sentence_split(self):
        line = "今天天气真好。明天也应该不错。"
        parts = split_line_by_punctuation(line, max_chars=50)
        assert len(parts) == 2
        assert parts[0].endswith("。")

    def test_abbrev_no_split(self):
        # Dr. should not cause a split
        line = "Dr. Smith went to Washington. He met Prof. Jones there."
        # with large max_chars the whole thing comes back as one piece
        parts = split_line_by_punctuation(line, max_chars=300)
        # must produce at least one part and Dr/Prof periods must not split
        assert all("Dr." not in p or p.startswith("Dr.") or "Smith" in p for p in parts)
        # more specifically: "Dr. Smith" must stay together
        joined = " ".join(parts)
        assert "Dr. Smith" in joined

    def test_decimal_no_split(self):
        line = "The value is 3.14 and 2.718."
        parts = split_line_by_punctuation(line, max_chars=300)
        joined = " ".join(parts)
        assert "3.14" in joined

    def test_force_split_long_no_punc(self):
        line = "a" * 400
        parts = split_line_by_punctuation(line, max_chars=100)
        assert len(parts) >= 2
        for p in parts:
            assert len(p) <= 120  # documented 20% slack over max_chars

    def test_ellipsis_not_split(self):
        # Chinese ellipsis (…) is not in _SENTENCE_END_CHARS
        line = "他说……然后沉默了。"
        parts = split_line_by_punctuation(line, max_chars=300)
        assert len(parts) == 1

    def test_newline_as_boundary(self):
        # newlines are hard boundaries and are dropped from the output
        parts = split_line_by_punctuation("你好\n世界")
        assert parts == ["你好", "世界"]

    def test_newline_blank_lines_collapse(self):
        # runs of blank lines never produce an empty piece
        parts = split_line_by_punctuation("第一句。\n\n\n第二句。")
        assert parts == ["第一句。", "第二句。"]

    def test_mixed_cn_en(self):
        line = "他打开README.md文件，看version 1.0.0已发布。这很令人高兴！"
        parts = split_line_by_punctuation(line, max_chars=300)
        # 1.0.0 must stay intact
        joined = "".join(parts)
        assert "1.0.0" in joined


# ── split_text_into_sentences ─────────────────────────────────────────────────

class TestSplitTextIntoSentences:
    def test_empty(self):
        assert split_text_into_sentences("") == []

    def test_whitespace_only(self):
        assert split_text_into_sentences("   \n  ") == []

    def test_single_sentence_gets_terminal_punc(self):
        result = split_text_into_sentences("Hello there")
        assert len(result) == 1
        assert result[0].endswith(".")

    def test_newline_split(self):
        text = "第一句话。\n第二句话。"
        # A newline is a hard boundary, so both lines survive as separate
        # segments even with the default (merging) min_chars.
        result = split_text_into_sentences(text)
        assert len(result) == 2

    def test_newline_is_hard_boundary(self):
        # Regression: short pieces on different lines must NEVER be merged back
        # together — the user's explicit line break is preserved in the output.
        text = "好。\n可以。"
        result = split_text_into_sentences(text, min_chars_per_sentence=10)
        assert len(result) == 2
        assert result[0] == "好。"
        assert result[1] == "可以。"

    def test_short_sentences_merged_within_line(self):
        # Merging still applies to short sentences on the SAME line.
        text = "好。可以。"
        result = split_text_into_sentences(text, min_chars_per_sentence=10)
        assert len(result) == 1

    def test_crlf_newlines(self):
        # \r\n line endings must be handled like plain \n.
        text = "第一行\r\n第二行"
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert len(result) == 2
        assert result[0] == "第一行。"
        assert result[1] == "第二行。"

    def test_blank_lines_skipped(self):
        # runs of blank lines collapse and never produce empty segments
        text = "第一行\n\n\n第二行"
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert len(result) == 2

    def test_line_without_punc_gets_terminal(self):
        # a line that does not end with punctuation gets one appended
        text = "第一行\n第二行"
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert result == ["第一行。", "第二行。"]

    def test_all_terminal_punc(self):
        text = "First sentence. Second sentence! Third sentence?"
        result = split_text_into_sentences(text)
        for s in result:
            assert s[-1] in set("。！？.!?")

    def test_consecutive_punc(self):
        # "真的吗？！" — should not produce empty segments
        text = "真的吗？！我不敢相信！"
        result = split_text_into_sentences(text)
        assert all(s.strip() for s in result)

    def test_cn_dash_and_ellipsis(self):
        # em-dash and ellipsis within a sentence should not cause extra splits
        text = "他走了——走得那么快……再也没有回来。"
        result = split_text_into_sentences(text)
        assert len(result) == 1

    def test_us_abbrev(self):
        text = "The U.S.A. is large. The U.K. too."
        result = split_text_into_sentences(text)
        joined = " ".join(result)
        assert "U.S.A." in joined or "U.S" in joined

    def test_usa_not_split_internally(self):
        # Regression: "U.S.A." must not split into "U.S." / "A."
        text = "The U.S.A. is large. The U.K. too."
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert len(result) == 2
        assert "U.S.A." in result[0]

    def test_no_empty_segments(self):
        text = "...\n\n\n..."
        result = split_text_into_sentences(text)
        assert all(s.strip() for s in result)

    def test_multi_sentence_one_line_is_split(self):
        # Regression: previously a sub-300-char multi-sentence line was NOT split.
        text = "今天天气真好。明天也应该不错。后天会下雨。"
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert len(result) == 3

    def test_english_paragraph_split(self):
        text = "The cat sat. The dog ran. Birds flew away."
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert len(result) == 3

    def test_closing_quote_attached(self):
        text = "他说：“今天天气真好。”然后就走了。"
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        # the closing ” must stay with its sentence, not orphan the next seg
        assert not any(s.startswith("”") for s in result)

    def test_invalid_input_types(self):
        assert split_text_into_sentences(None) == []
        assert split_text_into_sentences(123) == []
        assert ensure_sentence_end(None) is None

    def test_non_positive_max_chars(self):
        # must not crash / loop; falls back to default
        result = split_text_into_sentences("Hello world.", max_chars_per_sentence=0)
        assert result == ["Hello world."]

    def test_version_number_intact(self):
        text = "Upgrade to version 1.0.0 now. It is stable."
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert any("1.0.0" in s for s in result)
        # "1.0.0" must not be split across two segments
        assert all(not s.endswith("1.") for s in result)

    # ── file extensions / list markers / Japanese kana ──────────────────────

    def test_file_extension_not_split(self):
        # Regression: "README.md" / "documentation.md" must survive intact
        # (previously split into "…README." + "md文件…").
        text = "他打开了README.md文件并查看了documentation.md文件。"
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert len(result) == 1
        assert result[0] == text

    def test_cjk_text_around_dot_still_splits(self):
        # The extension rule is ASCII-only: CJK "一点.第二点" still splits.
        result = split_text_into_sentences("这是第一点.第二点。", min_chars_per_sentence=0)
        assert result == ["这是第一点.", "第二点。"]

    def test_numbered_list_markers(self):
        # Regression: "1." / "2." are list markers, not sentence boundaries
        # (previously emitted bare "1." / "2." fragments).
        text = "1. First item. 2. Second item."
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert result == ["1. First item.", "2. Second item."]

    def test_numbered_list_marker_mid_sentence_still_boundary(self):
        # A number mid-sentence followed by a period IS a boundary ("in 1990. Then").
        text = "He was born in 1990. Then he moved to Paris."
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert len(result) == 2
        assert result[0] == "He was born in 1990."

    def test_year_at_sentence_start_still_boundary(self):
        # Regression: a 4-digit year was mistaken for a list marker ("1." .. "999."
        # are markers, a year is not), so the following sentence was never split.
        result = split_text_into_sentences("1990. 2000. 2010.", min_chars_per_sentence=0)
        assert result == ["1990.", "2000.", "2010."]

        result = split_text_into_sentences("2020. The year changed.", min_chars_per_sentence=0)
        assert result == ["2020.", "The year changed."]

    def test_list_marker_cap_boundary(self):
        # With a 4-digit number the dot is a real boundary...
        assert len(split_text_into_sentences("1990. Then he left.", min_chars_per_sentence=0)) == 2
        # ...while 1-3 digit markers stay protected.
        result = split_text_into_sentences("12. Item twelve. 13. Item thirteen.", min_chars_per_sentence=0)
        assert result == ["12. Item twelve.", "13. Item thirteen."]

    def test_missing_space_between_ascii_sentences(self):
        # Regression: an ASCII sentence ending in a letter/digit followed
        # immediately by another sentence was merged into one segment.
        assert split_text_into_sentences("Sentence one.Sentence two.", min_chars_per_sentence=0) == [
            "Sentence one.",
            "Sentence two.",
        ]
        assert len(split_text_into_sentences("I am 25.He is 30.", min_chars_per_sentence=0)) == 2

    def test_force_split_does_not_tear_decimal(self):
        # Regression: force-splitting scored every '.' as a boundary, cutting
        # "1.0.0" in half and leaving a piece ending in "1.0.".
        line = "x" * 96 + "1.0.0" + " " + "y" * 200
        parts = split_line_by_punctuation(line, max_chars=100)
        assert any("1.0.0" in p for p in parts)
        assert not any(p.endswith("1.0.") or p.endswith("1.") for p in parts)

    def test_punctuation_only_line_dropped(self):
        # Regression: a line of pure punctuation was emitted as a segment ending
        # on a pause mark — a sentence the synthesiser cannot terminate.
        assert split_text_into_sentences("，，，", min_chars_per_sentence=0) == []
        assert split_text_into_sentences("；：、\n正文", min_chars_per_sentence=0) == ["正文。"]
        assert split_text_into_sentences("...\n\n\n...", min_chars_per_sentence=0) == []

    def test_punctuation_only_line_dropped_even_if_terminal(self):
        # A segment with no letters at all carries nothing to synthesise, so it
        # is dropped rather than sent to the model.
        assert split_text_into_sentences("你好。\n！？", min_chars_per_sentence=0) == ["你好。"]

    def test_non_punctuation_symbols_are_content(self):
        # Only pure punctuation is dropped — an emoji line is real content.
        result = split_text_into_sentences("你好。\n😀", min_chars_per_sentence=0)
        assert len(result) == 2
        assert result[0] == "你好。"
        assert "😀" in result[1]

    def test_numbered_list_marker_with_cn_bracket(self):
        # "（1. …）" — the marker dot is protected even inside opening brackets.
        text = "（1. 第一点。）（2. 第二点。）"
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert result == ["（1. 第一点。）", "（2. 第二点。）"]

    def test_numbered_list_marker_with_ascii_bracket(self):
        # ASCII brackets must behave like fullwidth ones (the marker dot used to
        # be treated as a boundary, emitting a bare "(1." fragment).
        text = "(1. First item. (2. Second item."
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        assert result == ["(1. First item.", "(2. Second item."]
        assert not any(s in ("(1.", "(2.") for s in result)

    def test_japanese_kana_gets_cn_period(self):
        # Regression: hiragana/katakana must get "。" like CJK, not ".".
        assert ensure_sentence_end("こんにちは") == "こんにちは。"
        assert ensure_sentence_end("元気ですか") == "元気ですか。"

    def test_korean_keeps_en_period(self):
        # Korean uses "." as the sentence terminator — unchanged.
        assert ensure_sentence_end("안녕하세요") == "안녕하세요."

    def test_japanese_short_segments_merge_without_space(self):
        # Kana joins with no separator, like CJK (no artificial space).
        result = split_text_into_sentences("こんにちは。また明日。", min_chars_per_sentence=10)
        assert len(result) == 1
        assert result[0] == "こんにちは。また明日。"

    # ── tail-segment integrity (clipped-tail-syllable fix) ───────────────────

    def test_tail_clause_no_malformed_punc(self):
        # Text ending mid-clause (trailing comma) must not yield "，。" anywhere.
        text = "第一句结束了。第二句也结束了。最后还有点零碎的话，"
        result = split_text_into_sentences(text)
        assert all("，。" not in s and "，." not in s for s in result)
        assert result[-1].endswith("。")

    def test_force_split_pieces_no_malformed_punc(self):
        # Long no-terminal text gets force-split at commas; no piece may end "，。"
        text = "这是一段很长的文字" * 40 + "，"
        result = split_text_into_sentences(text, max_chars_per_sentence=60)
        assert len(result) >= 2
        for s in result:
            assert "，。" not in s and "，." not in s
            assert s[-1] in set("。！？.!?…—")

    def test_every_segment_ends_terminal(self):
        # Stronger invariant: every emitted segment ends on terminal punctuation,
        # never a pause mark, regardless of where the source text breaks.
        text = "他说：你听好了；这件事，很重要、也很急，记住了吗"
        result = split_text_into_sentences(text, min_chars_per_sentence=0)
        for s in result:
            assert s[-1] in set("。！？.!?…—"), f"bad tail: {s!r}"


# ── merge_audio_segments tail pad (clipped-tail-syllable fix) ─────────────────

@pytest.mark.parametrize('token', ['3.1415926535', 'correctness', '2026-09-30', 'v1.2.3'])
def test_forced_boundary_preserves_ascii_words_numbers_and_versions(token):
    text = '甲' * 29 + token + '乙' * 50
    segments = split_text_into_sentences(text, max_chars_per_sentence=30, min_chars_per_sentence=0)
    assert any(token in segment for segment in segments)
    assert ''.join(segments).replace('。', '') == text


def test_quote_and_manual_newline_boundaries_keep_all_spoken_content():
    text = '他说：“Dr. Smith 的值是3.14。”\n第二行已经结束！\n尾句，'
    segments = split_text_into_sentences(text, min_chars_per_sentence=0)
    assert segments == ['他说：“Dr. Smith 的值是3.14。”', '第二行已经结束！', '尾句。']


class TestMergeAudioSegments:
    def test_empty(self):
        assert merge_audio_segments([]).size == 0

    def test_single_no_tail_unchanged(self):
        seg = np.ones(100, dtype=np.float32)
        out = merge_audio_segments([seg], sr=24000)
        assert out.size == 100

    def test_single_with_tail(self):
        seg = np.ones(100, dtype=np.float32)
        out = merge_audio_segments([seg], sr=24000, tail_silence_ms=100)
        # 100ms @ 24k = 2400 samples appended
        assert out.size == 100 + 2400
        assert np.all(out[100:] == 0.0)

    def test_multi_inter_segment_silence(self):
        a = np.ones(10, dtype=np.float32)
        b = np.ones(10, dtype=np.float32)
        out = merge_audio_segments([a, b], silence_ms=10, sr=24000, tail_silence_ms=0)
        # 10ms @ 24k = 240 samples of silence between
        assert out.size == 10 + 240 + 10

    def test_multi_with_tail(self):
        a = np.ones(10, dtype=np.float32)
        b = np.ones(10, dtype=np.float32)
        out = merge_audio_segments([a, b], silence_ms=10, sr=24000, tail_silence_ms=100)
        assert out.size == 10 + 240 + 10 + 2400
        assert np.all(out[-2400:] == 0.0)

    def test_default_tail_is_zero(self):
        # backward-compat: default tail_silence_ms=0 adds nothing
        a = np.ones(10, dtype=np.float32)
        b = np.ones(10, dtype=np.float32)
        out = merge_audio_segments([a, b], silence_ms=0, sr=24000)
        assert out.size == 20
# A forced break must not bisect a protected spoken expression.
def test_forced_break_keeps_spoken_expressions():
    from qwen_tts.text_utils import split_text_into_sentences

    for phrase in ("银行行长", "百分之十二点零五", "一亿零一元", "12.05%"):
        text = "甲" * 30 + phrase + "乙" * 31
        parts = split_text_into_sentences(text, 32, 0)
        assert any(phrase in part for part in parts), parts
        assert "".join(part.removesuffix("。") for part in parts) == text


def test_question_inside_parenthetical_is_not_a_sentence_boundary():
    from qwen_tts.text_utils import split_text_into_sentences

    text = "这个结论（可靠吗？）仍需验证。下一条已经确认。"
    assert split_text_into_sentences(text, 300, 0) == ["这个结论（可靠吗？）仍需验证。", "下一条已经确认。"]
